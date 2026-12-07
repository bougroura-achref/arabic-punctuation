#!/usr/bin/env python
"""
EXAI 2026 - blend + submission (team KONGO, v11 pipeline) -> exai_output/submission_run<N>.csv

Reads every exai_output/v11/<tag>/ that has oof.npy + test.npy + meta.json, then:
  1. per model: OOF macro-F1 with per-class bias tuning
  2. every combination whose TOTAL params <= 600M: grid-search blend weights
     (weighted average of probabilities) + per-class biases on the 5-fold OOF
  3. picks the best combination, applies weights+biases to the full-data models'
     test probabilities, validates and writes the submission.

No model is loaded here: param counts come from meta.json (counted with
p.numel() on the exact model incl. head by the training script).

Usage:
  python src/blend_submit.py --run 15                     # auto-pick best compliant combo
  python src/blend_submit.py --tags arabert_large arbertv2   # force a combo
  python src/blend_submit.py --epoch 3                   # use OOF of epoch 3 instead of last
"""
import sys, os, argparse, itertools, json, time, datetime

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=".", help="outputs go to <root>/exai_output")
ap.add_argument("--data", default="data", help="folder with train.csv / test.csv")
ap.add_argument("--run", type=int, default=15)
ap.add_argument("--tags", nargs="*", default=None)
ap.add_argument("--max_params", type=float, default=600e6)
ap.add_argument("--max_models", type=int, default=4)
ap.add_argument("--epoch", type=int, default=0, help="OOF epoch to use (0 = last)")
args = ap.parse_args()

OUT = os.path.join(args.root, "exai_output")
LOG_PATH = os.path.join(OUT, f"run{args.run}.log")
sys.stdout = open(LOG_PATH, "w", buffering=1, encoding="utf-8")
sys.stderr = sys.stdout

import numpy as np
import pandas as pd

def log(*a):
    print(f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}]", *a, flush=True)

log("START", " ".join(sys.argv))
LABELS = "NCPQD"; L2I = {c: i for i, c in enumerate(LABELS)}

tr = pd.read_csv(os.path.join(args.data, "train.csv"), dtype=str, keep_default_na=False)
te = pd.read_csv(os.path.join(args.data, "test.csv"), dtype=str, keep_default_na=False)
tr_marks = tr["marks"].tolist()
Y = np.array([L2I.get(c, -1) for m in tr_marks for c in m], dtype=np.int8)  # X -> -1
te_n = [max(len(t.split()) - 1, 0) for t in te["text"].tolist()]
log(f"train gaps={len(Y)} test gaps={sum(te_n)} test rows={len(te)}")

# ----------------------------------------------------------------------------- load models
V11 = os.path.join(OUT, "v11")
models = {}
for tag in sorted(os.listdir(V11)):
    d = os.path.join(V11, tag)
    if not all(os.path.exists(os.path.join(d, f)) for f in ("oof.npy", "test.npy", "meta.json")):
        log(f"skip {tag}: missing oof/test/meta"); continue
    if args.tags and tag not in args.tags:
        continue
    meta = json.load(open(os.path.join(d, "meta.json")))
    oof = np.load(os.path.join(d, "oof.npy"), mmap_mode="r")
    ep = (args.epoch - 1) if args.epoch else oof.shape[0] - 1
    oof = np.asarray(oof[ep], dtype=np.float32)
    test = np.load(os.path.join(d, "test.npy")).astype(np.float32)
    assert oof.shape[0] == len(Y), f"{tag}: oof size {oof.shape} vs {len(Y)}"
    assert test.shape[0] == sum(te_n), f"{tag}: test size {test.shape} vs {sum(te_n)}"
    models[tag] = dict(oof=oof, test=test, params=int(meta["params"]), meta=meta)
    log(f"loaded {tag}: params={meta['params']/1e6:.1f}M epoch={ep+1}")
assert models, "no complete model directories found"

# ----------------------------------------------------------------------------- metric / tuning
EVAL = Y >= 0

def f1s(y, p):
    out = []
    for c in range(1, 5):
        tp = np.count_nonzero((p == c) & (y == c)); fp = np.count_nonzero((p == c) & (y != c))
        fn = np.count_nonzero((p != c) & (y == c))
        out.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return out

class Tuner:
    """Bias tuning on a pruned set of gaps (gaps whose blended P(N) > 0.999 can never
    flip with biases <= 4 in log space, so they are counted as N predictions)."""
    GRID = np.arange(-2.0, 4.01, 0.1)

    def __init__(self, prob, y):
        keep = prob[:, 0] < 0.999
        self.lp = np.log(prob[keep] + 1e-9)
        self.y = y[keep]
        yo = y[~keep]
        self.fn_extra = [np.count_nonzero(yo == c) for c in range(1, 5)]

    def score(self, b):
        p = (self.lp + b).argmax(1)
        y = self.y
        fs = []
        for c in range(1, 5):
            tp = np.count_nonzero((p == c) & (y == c)); fp = np.count_nonzero((p == c) & (y != c))
            fn = np.count_nonzero((p != c) & (y == c)) + self.fn_extra[c - 1]
            fs.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
        return float(np.mean(fs)), fs

    def tune(self, passes=3, grid=None):
        grid = self.GRID if grid is None else grid
        b = np.zeros(5, dtype=np.float32)
        best, _ = self.score(b)
        for _ in range(passes):
            changed = False
            for c in range(1, 5):
                for v in grid:
                    bb = b.copy(); bb[c] = v
                    f, _ = self.score(bb)
                    if f > best + 1e-9:
                        best, b, changed = f, bb, True
            if not changed:
                break
        return b, best

def blend(arrs, w):
    p = sum(wi * a for wi, a in zip(w, arrs))
    return p / sum(w)

# ----------------------------------------------------------------------------- single models
yv = Y[EVAL]
single = {}
for tag, m in models.items():
    t = Tuner(m["oof"][EVAL], yv)
    b, f = t.tune()
    fs = t.score(b)[1]
    raw = np.mean(f1s(yv, m["oof"][EVAL].argmax(1)))
    single[tag] = f
    log(f"SINGLE {tag:22s} {m['params']/1e6:6.1f}M  OOF argmax={raw:.4f}  bias-tuned={f:.4f} "
        f"(C={fs[0]:.3f} P={fs[1]:.3f} Q={fs[2]:.3f} D={fs[3]:.3f}) bias={np.round(b,2).tolist()}")

# ----------------------------------------------------------------------------- combos
tags = list(models)
combos = []
for k in range(1, min(args.max_models, len(tags)) + 1):
    for c in itertools.combinations(tags, k):
        if sum(models[t]["params"] for t in c) <= args.max_params:
            combos.append(c)
log(f"{len(combos)} compliant combinations (<= {args.max_params/1e6:.0f}M)")

def weight_grid(k):
    if k == 1: return [(1.0,)]
    step = {2: 0.1, 3: 0.1, 4: 0.2}[k]
    n = int(round(1 / step))
    out = []
    for parts in itertools.product(range(1, n), repeat=k - 1):
        if sum(parts) < n:
            out.append(tuple(p / n for p in parts) + ((n - sum(parts)) / n,))
    return out

results = []
coarse = np.arange(-1.0, 3.01, 0.25)
for c in combos:
    arrs = [models[t]["oof"][EVAL] for t in c]
    best = (-1, None, None)
    for w in weight_grid(len(c)):           # coarse bias grid for the weight search
        _, f = Tuner(blend(arrs, w), yv).tune(passes=2, grid=coarse)
        if f > best[0]:
            best = (f, w, None)
    w = best[1]
    t = Tuner(blend(arrs, w), yv)            # fine bias tuning for the chosen weights
    b, f = t.tune()
    fs = t.score(b)[1]
    P = sum(models[x]["params"] for x in c)
    results.append(dict(tags=c, weights=w, bias=b.tolist(), f1=f, per_class=fs, params=P))
    log(f"COMBO {'+'.join(c):55s} {P/1e6:6.1f}M w={w} OOF F1={f:.4f} "
        f"(C={fs[0]:.3f} P={fs[1]:.3f} Q={fs[2]:.3f} D={fs[3]:.3f})")

results.sort(key=lambda r: -r["f1"])
log("TOP 10:")
for r in results[:10]:
    log(f"  {r['f1']:.4f}  {r['params']/1e6:6.1f}M  {'+'.join(r['tags'])}  w={r['weights']}")
best = results[0]

# ----------------------------------------------------------------------------- submission
total = best["params"]
assert total <= 600_000_000, f"RULE VIOLATION: {total/1e6:.1f}M > 600M"
log(f"Compliance: OK ({total/1e6:.1f}M <= 600M)")
pt = blend([models[t]["test"] for t in best["tags"]], best["weights"])
pred = (np.log(pt + 1e-9) + np.array(best["bias"], dtype=np.float32)).argmax(1)
chars = np.array(list(LABELS))[pred]
marks, pos = [], 0
for n in te_n:
    marks.append("".join(chars[pos:pos + n])); pos += n
assert pos == len(chars)
sub = pd.DataFrame({"id": te["id"], "marks": marks})

# validation against the ORIGINAL test.csv
assert list(sub.columns) == ["id", "marks"] and len(sub) == len(te) and sub["id"].is_unique
for t, m in zip(te["text"].tolist(), marks):
    assert len(m) == len(t.split()) - 1
    assert set(m) <= set("NPCQD")
sub_path = os.path.join(OUT, f"submission_run{args.run}.csv")
sub.to_csv(sub_path, index=False)
dist = {c: int((chars == c).sum()) for c in LABELS}
train_rate = {c: round(float((Y == L2I[c]).sum()) / float((Y >= 0).sum()) * 100, 3) for c in LABELS}
test_rate = {c: round(dist[c] / len(chars) * 100, 3) for c in LABELS}
log(f"test predicted rate %: {test_rate}")
log(f"train label rate  %: {train_rate}")
json.dump(dict(best=best, top=results[:10], single=single, submission=sub_path,
               time=datetime.datetime.now().isoformat()),
          open(os.path.join(OUT, f"run{args.run}_summary.json"), "w"), indent=1, default=str)

log("=" * 60)
log("SUMMARY")
log("=" * 60)
log(f"Models:        {list(best['tags'])}")
log(f"Weights:       {best['weights']}")
log(f"Params:        {total/1e6:.1f}M (compliant, <=600M)")
log(f"Class bias:    {np.round(best['bias'], 2).tolist()}  [N,C,P,Q,D] (added to log-prob)")
fs = best["per_class"]
log(f"OOF F1 (5-fold, all 20,346 passages): {best['f1']:.4f}  "
    f"(C={fs[0]:.3f} P={fs[1]:.3f} Q={fs[2]:.3f} D={fs[3]:.3f})")
log(f"Submission:    {sub_path}")
