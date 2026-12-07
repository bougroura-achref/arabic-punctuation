#!/usr/bin/env python
"""
EXAI 2026 - Arabic Punctuation Restoration - k-fold trainer (team KONGO, v11 pipeline)

One run = one backbone:
  1. 5-fold CV on 100% of train.csv (same folds for every backbone, seed 42)
     -> out-of-fold (OOF) gap probabilities for EVERY epoch (oof.npy)
  2. Retrain the same recipe on 100% of train.csv
     -> checkpoint full.pt + test gap probabilities (test.npy)
The blend script (blend_submit.py) then tunes per-class biases / ensemble weights
on the OOF probabilities and writes the submission (only <=600M param combos).

Differences vs v10 (why):
  * k-fold OOF over all 20,346 passages (639 Q / 971 D) instead of one 10% split
    (~64 Q) -> decisions are no longer driven by val noise.
  * gap head: concat(last sub-token of word i, first sub-token of word i+1)
    -> MLP. The gap sits BETWEEN two words; v10 only looked at word i's first piece.
  * single phase, plain CE, layer-wise LR decay, Q/D passage oversampling x3.
    Class balance is handled afterwards by per-class bias tuning (direct F1 opt).
  * normalization is done PER WORD, so the word count never changes
    (no expand_marks hack; submission length is correct by construction).
  * sliding windows -> passages of any length are fully covered (test max 1383 words).

Usage (from the repo root; train.csv / test.csv in --data, default: data/):
  python src/train_kfold.py --model arabert_large
  python src/train_kfold.py --model arbertv2 --seed 7      # extra seed -> tag arbertv2_s7
  python src/train_kfold.py --model araelectra --smoke 2000 --epochs 3   # quick local check
"""
import sys, os, argparse, time, json, math, re, random, datetime

# ----------------------------------------------------------------------------- args
REGISTRY = {
    # key            HF id                                         norm      lr     ep  bs  llrd
    "arabert_large": ("aubmindlab/bert-large-arabertv02",           "nodiac", 1.5e-5, 4, 32, 0.90),
    "xlmr_large":    ("FacebookAI/xlm-roberta-large",               "light",  1.0e-5, 4, 32, 0.90),
    "arbertv2":      ("UBC-NLP/ARBERTv2",                           "nodiac", 3.0e-5, 5, 32, 0.90),
    "marbertv2":     ("UBC-NLP/MARBERTv2",                          "nodiac", 3.0e-5, 5, 32, 0.90),
    "araelectra":    ("aubmindlab/araelectra-base-discriminator",   "nodiac", 5.0e-5, 5, 32, 0.85),
    "camelbert_msa": ("CAMeL-Lab/bert-base-arabic-camelbert-msa",   "nodiac", 3.0e-5, 5, 32, 0.90),
    "camelbert_mix": ("CAMeL-Lab/bert-base-arabic-camelbert-mix",   "nodiac", 3.0e-5, 5, 32, 0.90),
    "mdeberta":      ("microsoft/mdeberta-v3-base",                 "light",  3.0e-5, 5, 32, 0.90),
}

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="key in REGISTRY")
ap.add_argument("--hf_name", default=None, help="override HF id (smoke tests)")
ap.add_argument("--root", default=".", help="outputs go to <root>/exai_output")
ap.add_argument("--data", default="data", help="folder with train.csv / test.csv")
ap.add_argument("--seed", type=int, default=42, help="training seed (folds always use 42)")
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--epochs", type=int, default=None)
ap.add_argument("--lr", type=float, default=None)
ap.add_argument("--bs", type=int, default=None)
ap.add_argument("--max_len", type=int, default=512)
ap.add_argument("--qd_mult", type=int, default=3, help="copies of passages containing Q or D")
ap.add_argument("--skip_cv", action="store_true", help="only full-data model + test preds")
ap.add_argument("--skip_full", action="store_true", help="only CV / OOF")
ap.add_argument("--smoke", type=int, default=0, help="use only N train / N test passages")
ap.add_argument("--tag", default=None)
args = ap.parse_args()

HF, NORM, LR, EPOCHS, BS, LLRD = REGISTRY[args.model]
HF = args.hf_name or HF
LR = args.lr or LR
EPOCHS = args.epochs or EPOCHS
BS = args.bs or BS
TAG = args.tag or (args.model if args.seed == 42 else f"{args.model}_s{args.seed}")

OUT_DIR = os.path.join(args.root, "exai_output", "v11", TAG)
os.makedirs(OUT_DIR, exist_ok=True)
LOG_PATH = os.path.join(args.root, "exai_output", f"train_{TAG}_v11.log")
sys.stdout = open(LOG_PATH, "w", buffering=1, encoding="utf-8")
sys.stderr = sys.stdout

# ----------------------------------------------------------------------------- heavy imports
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from transformers import AutoTokenizer, AutoModel
from sklearn.model_selection import StratifiedKFold

T_START = time.time()
def log(*a):
    print(f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}]", *a, flush=True)

log("START", " ".join(sys.argv))
log(f"tag={TAG} hf={HF} norm={NORM} lr={LR} epochs={EPOCHS} bs={BS} llrd={LLRD} "
    f"max_len={args.max_len} qd_mult={args.qd_mult} seed={args.seed}")
log(f"torch={torch.__version__} transformers={transformers.__version__} "
    f"cuda={torch.cuda.is_available()} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
AMP = DEV.type == "cuda" and torch.cuda.is_bf16_supported()
LABELS = "NCPQD"
L2I = {c: i for i, c in enumerate(LABELS)}

def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

# ----------------------------------------------------------------------------- normalization (per word!)
_INVIS = re.compile("[​-‏‪-‮⁠-⁤﻿]")
_DIAC = re.compile("[ً-ْٰ]")
_TATW = "ـ"

def norm_word(w):
    w2 = _INVIS.sub("", w)
    if NORM == "nodiac":
        w2 = _DIAC.sub("", w2).replace(_TATW, "")
    return w2 if w2 else w   # never drop a word -> word count is preserved

# ----------------------------------------------------------------------------- data
tr = pd.read_csv(os.path.join(args.data, "train.csv"), dtype=str, keep_default_na=False)
te = pd.read_csv(os.path.join(args.data, "test.csv"), dtype=str, keep_default_na=False)
if args.smoke:
    tr = tr.iloc[:args.smoke].reset_index(drop=True)
    te = te.iloc[:args.smoke].reset_index(drop=True)
tr_words = [t.split() for t in tr["text"].tolist()]
te_words = [t.split() for t in te["text"].tolist()]
tr_marks = tr["marks"].tolist()
for w, m in zip(tr_words, tr_marks):
    assert len(m) == max(len(w) - 1, 0)
log(f"train passages={len(tr_words)}  test passages={len(te_words)}")

def gap_offsets(words_list):
    n = np.array([max(len(w) - 1, 0) for w in words_list], dtype=np.int64)
    off = np.zeros(len(n) + 1, dtype=np.int64); off[1:] = np.cumsum(n)
    return off
TR_OFF, TE_OFF = gap_offsets(tr_words), gap_offsets(te_words)
Y = np.full(TR_OFF[-1], -1, dtype=np.int8)        # -1 = X (ignored)
for i, m in enumerate(tr_marks):
    for j, c in enumerate(m):
        if c != "X":
            Y[TR_OFF[i] + j] = L2I[c]
log(f"train gaps={len(Y)}  test gaps={TE_OFF[-1]}  label counts=" +
    str({c: int((Y == i).sum()) for i, c in enumerate(LABELS)}))

# ----------------------------------------------------------------------------- tokenization
tok = AutoTokenizer.from_pretrained(HF)
CLS = tok.cls_token_id if tok.cls_token_id is not None else tok.bos_token_id
SEP = tok.sep_token_id if tok.sep_token_id is not None else tok.eos_token_id
PAD = tok.pad_token_id if tok.pad_token_id is not None else 0
UNK = tok.unk_token_id if tok.unk_token_id is not None else PAD
MAX_PIECES = 24  # cap sub-tokens per word (garbage strings)

def tokenize_words(words_list):
    """-> list (per passage) of list (per word) of token ids. Never empty per word."""
    out = []
    CH = 2000
    for s in range(0, len(words_list), CH):
        chunk = [[norm_word(w) for w in ws] if ws else ["."] for ws in words_list[s:s + CH]]
        enc = tok(chunk, is_split_into_words=True, add_special_tokens=False)
        for k, ws in enumerate(chunk):
            ids = enc["input_ids"][k]
            wids = enc.word_ids(k)
            per = [[] for _ in ws]
            for t, wi in zip(ids, wids):
                if wi is not None and len(per[wi]) < MAX_PIECES:
                    per[wi].append(t)
            for p in per:
                if not p:
                    p.append(UNK)
            out.append(per)
    return out

def make_windows(lens, budget):
    """Split a passage (list of per-word token counts) into windows.
    Returns list of (s, e_ctx, cs, ce): tokens of words [s, e_ctx) are fed,
    gaps after words in [cs, ce) are predicted from this window."""
    n = len(lens)
    if sum(lens) <= budget:
        return [(0, n, 0, n)]
    ctx = budget // 4
    wins, cs = [], 0
    while cs < n:
        s, used = cs, 0
        while s > 0 and used + lens[s - 1] <= ctx:
            s -= 1; used += lens[s]
        ce = cs
        while ce < n and used + lens[ce] <= budget - ctx:
            used += lens[ce]; ce += 1
        if ce == cs:
            used += lens[ce]; ce += 1
        e = ce
        while e < n and used + lens[e] <= budget:
            used += lens[e]; e += 1
        wins.append((s, e, cs, ce))
        cs = ce
    return wins

def build_items(per_word_ids, offsets, passage_idx):
    """One item per window: (input_ids, left_pos, right_pos, global_gap_ids)."""
    items = []
    budget = args.max_len - 2
    for pi in passage_idx:
        pw = per_word_ids[pi]
        n = len(pw)
        if n < 2:
            continue
        lens = [len(p) for p in pw]
        for (s, e, cs, ce) in make_windows(lens, budget):
            ids, first, last = [CLS], [], []
            for w in range(s, e):
                first.append(len(ids)); ids.extend(pw[w]); last.append(len(ids) - 1)
            ids.append(SEP)
            L, R, G = [], [], []
            for w in range(cs, min(ce, n - 1)):
                if w + 1 >= e:      # right word not in window (cannot happen w/ ctx, safety)
                    continue
                L.append(last[w - s]); R.append(first[w + 1 - s]); G.append(offsets[pi] + w)
            if G:
                items.append((ids, L, R, G))
    return items

t0 = time.time()
TR_IDS = tokenize_words(tr_words)
TE_IDS = tokenize_words(te_words)
_cov = np.bincount(np.concatenate([np.array(it[3]) for it in build_items(TR_IDS, TR_OFF, range(len(tr_words)))]),
                   minlength=len(Y))
assert len(_cov) == len(Y) and (_cov == 1).all(), "train gap coverage error"
del _cov
log(f"tokenized in {time.time()-t0:.0f}s; mean tokens/passage train="
    f"{np.mean([sum(len(p) for p in x) for x in TR_IDS]):.1f}")

# ----------------------------------------------------------------------------- model
class GapModel(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name)
        H = self.enc.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(2 * H, H), nn.GELU(),
                                  nn.Dropout(0.1), nn.Linear(H, len(LABELS)))

    def forward(self, ids, mask, L, R):
        h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
        H = h.size(-1)
        hl = torch.gather(h, 1, L.unsqueeze(-1).expand(-1, -1, H))
        hr = torch.gather(h, 1, R.unsqueeze(-1).expand(-1, -1, H))
        return self.head(torch.cat([hl, hr], -1))

def collate(batch, with_labels):
    B = len(batch)
    T = max(len(b[0]) for b in batch)
    G = max(len(b[3]) for b in batch)
    ids = torch.full((B, T), PAD, dtype=torch.long)
    mask = torch.zeros((B, T), dtype=torch.long)
    L = torch.zeros((B, G), dtype=torch.long)
    R = torch.zeros((B, G), dtype=torch.long)
    gid = torch.full((B, G), -1, dtype=torch.long)
    for i, (x, l, r, g) in enumerate(batch):
        ids[i, :len(x)] = torch.tensor(x); mask[i, :len(x)] = 1
        L[i, :len(l)] = torch.tensor(l); R[i, :len(r)] = torch.tensor(r)
        gid[i, :len(g)] = torch.tensor(g)
    lab = None
    if with_labels:
        y = torch.from_numpy(Y.astype(np.int64))
        lab = torch.full((B, G), -100, dtype=torch.long)
        valid = gid >= 0
        yy = y[gid.clamp(min=0)]
        yy[yy < 0] = -100
        lab[valid] = yy[valid]
    return ids, mask, L, R, gid, lab

def param_groups(model, lr, llrd, wd=0.01, head_lr=2e-4):
    nl = model.enc.config.num_hidden_layers
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("head"):
            plr = head_lr
        else:
            m = re.search(r"\.layer\.(\d+)\.", n)
            depth = int(m.group(1)) + 1 if m else (0 if "embed" in n else nl)
            plr = lr * (llrd ** (nl - depth))
        no_wd = p.ndim == 1
        key = (plr, 0.0 if no_wd else wd)
        groups.setdefault(key, []).append(p)
    return [{"params": v, "lr": k[0], "weight_decay": k[1]} for k, v in groups.items()]

def length_batches(items, bs, shuffle, rng):
    idx = list(range(len(items)))
    if shuffle:
        rng.shuffle(idx)
        chunks = [idx[i:i + bs * 50] for i in range(0, len(idx), bs * 50)]
        batches = []
        for c in chunks:
            c = sorted(c, key=lambda k: len(items[k][0]))
            batches += [c[i:i + bs] for i in range(0, len(c), bs)]
        rng.shuffle(batches)
        return batches
    idx = sorted(idx, key=lambda k: len(items[k][0]))
    return [idx[i:i + bs] for i in range(0, len(idx), bs)]

@torch.no_grad()
def predict(model, items, n_out):
    """-> float16 array [n_out, 5] of probabilities indexed by global gap id."""
    model.eval()
    out = np.zeros((n_out, len(LABELS)), dtype=np.float16)
    for b in length_batches(items, 128, False, None):
        ids, mask, L, R, gid, _ = collate([items[k] for k in b], False)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
            lg = model(ids.to(DEV), mask.to(DEV), L.to(DEV), R.to(DEV))
        pr = torch.softmax(lg.float(), -1).cpu().numpy()
        g = gid.numpy(); v = g >= 0
        out[g[v]] = pr[v].astype(np.float16)
    return out

# ----------------------------------------------------------------------------- metric
def macro_f1(y, pred):
    m = y >= 0
    y, p = y[m], pred[m]
    fs = []
    for c in range(1, 5):
        tp = int(((p == c) & (y == c)).sum()); fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        fs.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return float(np.mean(fs)), fs

def tune_bias(logp, y, grid=np.arange(-2.0, 4.01, 0.25), passes=2):
    b = np.zeros(5, dtype=np.float32)
    best = macro_f1(y, (logp + b).argmax(1))[0]
    for _ in range(passes):
        for c in range(1, 5):
            for v in grid:
                bb = b.copy(); bb[c] = v
                f = macro_f1(y, (logp + bb).argmax(1))[0]
                if f > best:
                    best, b = f, bb
    return b, best

# ----------------------------------------------------------------------------- train
def train_one(train_pidx, val_pidx, tag):
    seed_all(args.seed)
    rng = random.Random(args.seed)
    has_qd = [i for i in train_pidx if ("Q" in tr_marks[i] or "D" in tr_marks[i])]
    pidx = list(train_pidx) + has_qd * (args.qd_mult - 1)
    items = build_items(TR_IDS, TR_OFF, pidx)
    val_items = build_items(TR_IDS, TR_OFF, val_pidx) if val_pidx is not None else None
    log(f"[{tag}] train windows={len(items)} (passages {len(train_pidx)} + {len(pidx)-len(train_pidx)} QD copies)"
        + (f" val windows={len(val_items)}" if val_items else ""))

    model = GapModel(HF).to(DEV)
    opt = torch.optim.AdamW(param_groups(model, LR, LLRD), lr=LR, betas=(0.9, 0.98), eps=1e-6)
    steps_per_ep = math.ceil(len(items) / BS)
    total = steps_per_ep * EPOCHS
    warm = int(0.06 * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else max(0.0, (total - s) / max(1, total - warm)))

    val_probs = []
    step = 0
    for ep in range(EPOCHS):
        model.train()
        t0, run_loss = time.time(), 0.0
        for bi, b in enumerate(length_batches(items, BS, True, rng)):
            ids, mask, L, R, gid, lab = collate([items[k] for k in b], True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
                lg = model(ids.to(DEV), mask.to(DEV), L.to(DEV), R.to(DEV))
            loss = F.cross_entropy(lg.float().reshape(-1, len(LABELS)), lab.to(DEV).reshape(-1),
                                   ignore_index=-100)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); step += 1
            run_loss += loss.item()
            if (bi + 1) % 200 == 0:
                log(f"[{tag}] ep{ep+1} step {bi+1}/{steps_per_ep} loss={run_loss/(bi+1):.4f}")
        msg = f"[{tag}] Epoch {ep+1}/{EPOCHS} loss={run_loss/max(1,steps_per_ep):.4f} time={time.time()-t0:.0f}s"
        if val_items:
            pr = predict(model, val_items, len(Y))
            gids = np.concatenate([np.arange(TR_OFF[i], TR_OFF[i + 1]) for i in val_pidx])
            yv, lp = Y[gids], np.log(pr[gids].astype(np.float32) + 1e-9)
            f_raw, fs = macro_f1(yv, lp.argmax(1))
            _, f_b = tune_bias(lp, yv, passes=1)
            msg += f" val_F1 argmax={f_raw:.4f} (C={fs[0]:.3f} P={fs[1]:.3f} Q={fs[2]:.3f} D={fs[3]:.3f}) bias-tuned={f_b:.4f}"
            val_probs.append((gids, pr[gids]))
        log(msg)
    return model, val_probs

def count_params(model):
    return int(sum(p.numel() for p in model.parameters()))

meta = dict(tag=TAG, model_key=args.model, hf=HF, norm=NORM, lr=LR, epochs=EPOCHS, bs=BS, llrd=LLRD,
            max_len=args.max_len, qd_mult=args.qd_mult, seed=args.seed, folds=args.folds,
            torch=torch.__version__, transformers=transformers.__version__,
            start=datetime.datetime.now().isoformat())

# --- 1) k-fold OOF
if not args.skip_cv:
    def strat_key(m):
        for c in "QDPC":
            if c in m:
                return c
        return "N"
    keys = [strat_key(m) for m in tr_marks]
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=42)
    oof = np.zeros((EPOCHS, len(Y), len(LABELS)), dtype=np.float16)
    oof[:, :, 0] = 1.0
    for f, (tri, vai) in enumerate(skf.split(np.zeros(len(keys)), keys)):
        t_fold = time.time()
        model, vps = train_one(tri.tolist(), vai.tolist(), f"fold{f}")
        for e, (g, p) in enumerate(vps):
            oof[e, g] = p
        meta.setdefault("params", count_params(model))
        del model; torch.cuda.empty_cache()
        log(f"[fold{f}] done in {(time.time()-t_fold)/60:.1f} min")
    np.save(os.path.join(OUT_DIR, "oof.npy"), oof)
    log("OOF summary per epoch (all folds pooled):")
    best_ep, best_f = 0, -1
    for e in range(EPOCHS):
        lp = np.log(oof[e].astype(np.float32) + 1e-9)
        f_raw, fs = macro_f1(Y, lp.argmax(1))
        b, f_b = tune_bias(lp, Y)
        log(f"  OOF epoch {e+1}: argmax F1={f_raw:.4f} (C={fs[0]:.3f} P={fs[1]:.3f} Q={fs[2]:.3f} D={fs[3]:.3f})"
            f"  bias-tuned F1={f_b:.4f} bias={np.round(b,2).tolist()}")
        if f_b > best_f:
            best_ep, best_f = e + 1, f_b
    meta["oof_best_epoch"], meta["oof_best_f1"] = best_ep, best_f
    meta["oof_last_epoch_f1"] = f_b
    log(f"OOF best epoch={best_ep} F1={best_f:.4f}  (last epoch {EPOCHS} F1={f_b:.4f})")

# --- 2) full-data model -> test probabilities
if not args.skip_full:
    t_full = time.time()
    model, _ = train_one(list(range(len(tr_words))), None, "full")
    meta["params"] = count_params(model)
    torch.save(model.state_dict(), os.path.join(OUT_DIR, "full.pt"))
    te_items = build_items(TE_IDS, TE_OFF, range(len(te_words)))
    cov = np.bincount(np.concatenate([np.array(it[3]) for it in te_items]), minlength=int(TE_OFF[-1]))
    assert len(cov) == TE_OFF[-1] and (cov == 1).all(), "test gap coverage error"
    tp = predict(model, te_items, int(TE_OFF[-1]))
    np.save(os.path.join(OUT_DIR, "test.npy"), tp)
    meta["hf_commit"] = getattr(model.enc.config, "_commit_hash", None)
    log(f"[full] trained + test inference in {(time.time()-t_full)/60:.1f} min; "
        f"test pred dist={np.bincount(tp.astype(np.float32).argmax(1), minlength=5).tolist()}")

meta["end"] = datetime.datetime.now().isoformat()
meta["test_ids_head"] = te["id"].head(3).tolist()
meta["n_test"] = len(te_words)
with open(os.path.join(OUT_DIR, "meta.json"), "w") as fh:
    json.dump(meta, fh, indent=1)

log("=" * 60)
log("SUMMARY")
log("=" * 60)
log(f"Model:         {TAG}  ({HF})")
log(f"Params:        {meta.get('params', 0)/1e6:.1f}M")
if "oof_best_f1" in meta:
    log(f"OOF F1 (5-fold, bias-tuned): last epoch={meta['oof_last_epoch_f1']:.4f}  "
        f"best epoch {meta['oof_best_epoch']}={meta['oof_best_f1']:.4f}")
log(f"Outputs:       {OUT_DIR}/[oof.npy, test.npy, full.pt, meta.json]")
log(f"Total time:    {(time.time()-T_START)/60:.1f} min")
