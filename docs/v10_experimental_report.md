# EXAI 2026 — Arabic Punctuation Restoration: v10 Experimental Report (historical)

> This is the report for the **v10 approach** (runs 1–14). The final pipeline in `src/` is the **v11** redesign described in the main README. The v10 training scripts were run on a team server and are not part of this repository.

**Team KONGO**
**Reporting date**: 2026-12-05
**Current LB (compliant)**: **0.79034** (Run 14, 476.9M params)
**Current LB (non-compliant, kept)**: 0.79681 (Run 5, 927M params)
**Leaderboard rank**: 18/27 (shown above on 0.79681)

---

## 1. Problem Setup

- **Task**: Predict the punctuation mark at each inter-word *gap* of an Arabic passage.
- **Labels** (5 predicted, 1 masked):
  | Label | Meaning | Count in train | % valid gaps |
  |-------|---------|---------------:|-------------:|
  | N | no punctuation | 885,776 | 92.32% |
  | C | comma `،` | 55,621 | 5.80% |
  | P | period `.` | 16,489 | 1.72% |
  | D | colon `:` | 971 | 0.10% |
  | Q | question mark `؟` | 639 | 0.07% |
  | X | masked (excluded from metric) | 29,895 | — |
- **Metric**: Macro F1 over `{C, P, Q, D}` only.
- **Hard constraint**: **Total model parameters ≤ 600M across the ensemble**.
- **No external data, no hand-edited per-row labels, no newer pretrained checkpoints.**

![Class distribution](../figures/01_class_distribution.png)

Class imbalance ratios:
- N vs Q: **1,386:1** (extreme)
- N vs D: **912:1** (extreme)
- N vs P: 54:1 (severe)
- N vs C: 16:1 (significant)

→ Oversampling and class weights are mandatory.

### Passage length

![Passage length](../figures/02_passage_length.png)

| Statistic | Words / passage |
|-----------|----------------:|
| Mean | 49.6 |
| Median | 46 |
| 95th pct | ≈90 |
| Max | 403 |

95%+ of passages fit within `MAX_LEN=384` BPE tokens; sliding window is a safety net for <0.5% of data.

---

## 2. Experiment Setup

### 2.1 Software environment
- Python 3.11
- `torch==2.11.0+cu128`, `transformers==5.18.0`, `scikit-learn==1.9.1`, `pandas==3.1.2`
- 8× A100-80GB server (only GPUs 0, 1 used; GPUs 2–7 off-limits per constraint)

### 2.2 Validation protocol
- Stratified 90/10 split of `train.csv` with `random_state=42`.
- Stratification key = rarest label present in each passage.
- Metric replicates the official macro-F1 excluding `N` and `X`.
- **Known limitation**: single split overestimates LB by **~0.020–0.025** (see §5.2).

### 2.3 Pretrained backbones considered

| Model | Params | Source |
|-------|-------:|--------|
| XLM-RoBERTa large | 558.8M | `xlm-roberta-large` |
| AraBERT v2 large | 368.4M | `aubmindlab/bert-large-arabertv02` |
| CamelBERT mix base | 108.5M | `CAMeL-Lab/bert-base-arabic-camelbert-mix` |

### 2.4 Training pipeline (two-phase)

**Phase 1** — CrossEntropy with label smoothing, all layers trainable:
- 2 epochs
- LR 2e-5, weight decay 0.05, cosine schedule, 10% warmup
- Label smoothing 0.05
- AMP fp16

**Phase 2** — Focal loss + class weights, bottom 6 transformer layers frozen:
- 3 epochs with early-stopping patience 2
- LR 1e-5, weight decay 0.1
- Focal γ=2.0
- Class weights `[N=1.0, C=2.5, P=3.0, Q=5.0, D=5.0]`
- Label smoothing 0.10

**Oversampling** (applied to the training partition only, AFTER the split):
- Passages with Q or D: ×10
- Passages with P (no Q/D): ×3
- Passages with C (no Q/D/P): ×3

**Effective batch** = 64 (`BATCH_SIZE=16 × GRAD_ACCUM=4` for XLM-R/AraBERT; `BATCH_SIZE=32 × GRAD_ACCUM=2` for CamelBERT).

### 2.5 Preprocessing — the critical fix

**v9 and earlier**: strip only invisible Unicode (ZWJ, RLM, LRM, BOM…). *This was the systemic bug.*

**v10 (current best)**: full Arabic normalization matching AraBERT/CamelBERT pretraining:

```python
_DIAC_RE = re.compile(r"[ً-ْٰ]")   # tanween, fatha, kasra, damma, sukun, shadda, dagger-alef
_TATWEEL = "ـ"                                # ـ

def preprocess_text(text):
    text = _INVIS_RE.sub("", text)                 # strip invisibles
    text = _DIAC_RE.sub("", text)                  # strip diacritics
    text = text.replace(_TATWEEL, "")              # strip tatweel
    text = re.sub(r"[إأآ]", "ا", text)             # unify alef variants
    text = re.sub(r"\s+", " ", text).strip()
    return text
```

Kept distinct intentionally: `ى` vs `ي` and `ة` vs `ه` (both carry grammatical/semantic meaning).

**Vocabulary impact**: 103,199 → 91,290 unique words (−11.5%). 38,174 surface variants merged. Top merges:

| Normalized form | Variants collapsed | Count |
|-----------------|--------------------|------:|
| على (on) | على, عليّ, عَلَى | 16,451 |
| ان (that) | أن, إن, أنّ | 13,914 |
| الي (to) | إلى, الى, إلي | 11,438 |
| رييس (president) | رئيس, رئيسُ, رئيسَ | 1,665 |
| اكثر (more) | أكثر, ّأكثر | 1,375 |

### 2.6 Label alignment

Each word has `k` BPE subwords. **First subword** carries the gap label; remaining subwords use `-100` (ignored). The last word of every passage has no gap, so also `-100`.

### 2.7 EDA-driven post-processing rules

Six rule sets tuned jointly on the val set via coordinate descent over a 6-D grid:

| Tier | Trigger | Boost target | Description |
|------|---------|--------------|-------------|
| 2-gram P-boost | next 2 words ∈ 46 pairs | +bPbg on P logit | `وأضاف أن`, `جاء ذلك`, `وأشار إلى`, `من جانبه`, … |
| 2-gram C-boost | next 2 words ∈ 45 pairs | +bCbg on C logit | `مضيفا أن`, `مشيرا إلى`, `وفق تعبيره`, … |
| 1-gram tier A | next word ∈ 24 words | +bA on C | `إذ`, `وذلك`, `أما`, `لذا`, `مشيرا`, `مضيفا`, … |
| 1-gram tier B | next word ∈ 38 words | +bB on C | `لكن`, `ولكن`, `بينما`, `بل`, `حيث`, `كما`, … |
| 1-gram tier C | next word ∈ 19 words | +bCu on C | `وهو`, `مما`, `والذي`, `فيما`, … |
| 1-gram NEG | next word ∈ 221 N-indicator words | +bN (≤0) on C | high-frequency words that follow N far more often than C |

![Rule tiers](../figures/08_rule_tiers.png)

**Interrogative-word post-fix**: if the passage contains any of `{هل, من, ما, ماذا, أين, متى, كيف, …}` and the final predicted mark is P, override to Q.

**Rule tuning for Run 14** (probability-space grid, final best):
```
weight_A (AraBERT weight in ensemble) = 0.60
bPbg = +0.35   bCbg = +0.12
bA   =  0.0    bB   = +0.07   bCu = +0.04    bN = 0.0
```

### 2.8 Ensemble (compliant best)

**Run 14 architecture**: soft-voting weighted ensemble of:
1. **AraBERT v10** (368.4M, trained on normalized text) — weight **0.60**
2. **CamelBERT mix v10** (108.5M, trained on normalized text) — weight **0.40**

**Total params: 476.9M ✓ compliant (<600M)**.

Why weighted and not simple average: the 50/50 average (Run 12) *hurt* (val F1 = 0.7908) because the weaker CamelBERT dragged down AraBERT. The weight sweep confirmed:

![Ensemble weight sweep](../figures/05_ensemble_weight.png)

- 50/50 → val F1 = 0.7908 (worse than AraBERT alone)
- **60/40 → val F1 = 0.7989** (best mix without rules)
- 100/0 (AraBERT solo) → val F1 = 0.7941

---

## 3. Key Findings

### 3.1 Arabic normalization was our biggest systemic issue

![Normalization impact](../figures/04_normalization_impact.png)

| Model | Before normalization | After normalization | Δ |
|-------|---------------------:|--------------------:|----:|
| AraBERT large | 0.7838 | **0.7941** | **+0.0103** |
| CamelBERT base | 0.7384 | **0.7504** | **+0.0120** |
| XLM-R large | 0.7972 | 0.7848 | **−0.0124** |

**Why the opposite effect on XLM-R?** XLM-R was pretrained on raw multilingual text (unnormalized Arabic included), so forcing normalization moves input *away* from its pretraining distribution. AraBERT/CamelBERT were pretrained on normalized Arabic — normalization matches pretraining.

**Lesson**: Preprocessing choice must match the pretraining distribution of each model.

### 3.2 Simple ensembling can hurt

Averaging two models with different strengths without weighting can degrade both. Empirically 60/40 recovers full AraBERT strength and adds CamelBERT diversity in uncertain cases.

### 3.3 Rule-based gains are small but stackable

Each rule tier adds ~0.0005–0.002 val F1. The 2-gram rules add more value (+0.0011) than 1-gram rules (+0.0008) because they resolve **C vs P confusion** directly — the same word `وأضاف` is 91% C alone but 92% P when followed by `أن`.

### 3.4 Phase 2 (focal + class weights) often regresses

Across runs, Phase 1 best was consistently the saved checkpoint — Phase 2 either plateaued or hurt. Early-stopping (patience 2) caught this every time. Hypothesis: with only 20K training passages, Phase 2's higher class weights push the model past its usable capacity.

### 3.5 Normalization also required a submission-time word-count fix

16 test passages contain "words" made of a single diacritic character only (e.g. `ً`, `ّ`, `ْ`). After normalization these become empty, reducing the word count and causing a submission length mismatch. Fix: at submission time, expand marks back to original word count by inserting `N` at the dropped positions.

---

## 4. Complete Run History

![Run progression](../figures/03_run_progression.png)

| # | Architecture | Params | Val F1 | LB | Compliant | Status |
|---|-------------|-------:|------:|---:|:---------:|-------|
| 1 | XLM-R large (early) | 558.8M | — | 0.781 | ✓ | baseline |
| 2 | XLM-R large tuned | 558.8M | 0.8036 | 0.78210 | ✓ | — |
| 3 | +35 hand features | 558.8M | 0.7887 | — | ✓ | crashed in postproc |
| 4 | +features +CRF | 558.8M | 0.7954 | **0.336** | ✓ | CRF collapsed predictions |
| 4b | features no CRF | 558.8M | 0.7954 | ≈0.774 | ✓ | no gain |
| **5** | **XLM-R large + AraBERT large** | **927.2M** | 0.8071 | **0.79681** | **✗** | **best overall — non-compliant** |
| 6 | 4× XLM-R seeds + AraBERT | ≈2.2 GB | 0.8080 | 0.79590 | ✗ | diluted diversity |
| 7 | AraBERT + CamelBERT v9 + simple rules | 476.9M | 0.7806 | n/s | ✓ | first compliant 2-model |
| **8** | **XLM-R large + simple rules** | **558.8M** | 0.7972 | **0.77265** | ✓ | **previous compliant best** |
| 9 | AraBERT+CamelBERT v9 retrained +3-tier +NEG | 476.9M | 0.7887 | n/s | ✓ | retraining helped, still below run 8 |
| 10 | XLM-R retrain (DESIGN.md hyperparams) | 558.8M | 0.7951 | dropped | ✓ | retrain *hurt* XLM-R |
| 11 | XLM-R + 2-gram rules | 558.8M | 0.7980 | n/s | ✓ | tiny gain |
| 12 | AraBERT+CamelBERT v10 (50/50) | 476.9M | 0.7921 | n/s | ✓ | 50/50 ensemble hurt |
| **14** | **AraBERT v10 + CamelBERT v10 weighted + rules** | **476.9M** | **0.8000** | **0.79034** | ✓ | **✓ CURRENT COMPLIANT BEST** |

**n/s** = not submitted (projected below the current compliant best).

### Per-class breakdown (val, best vs. previous best)

![Per-class F1](../figures/06_per_class_f1.png)

| Class | Run 8 F1 | Run 14 F1 | Δ |
|-------|---------:|----------:|----:|
| C | 0.66 | **0.68** | +0.02 |
| P | 0.82 | **0.82** | +0.00 |
| Q | 0.80 | **0.81** | +0.01 |
| D | 0.91 | 0.86 | −0.05 |
| **Macro** | **0.7972** | **0.8000** | **+0.003 (val), +0.0177 (LB)** |

Run 14 improves the hardest class (C) and Q at the cost of a small regression on D (D has very few samples — high variance).

---

## 5. Problems Encountered and Their Fixes

| # | Problem | Root cause | Fix |
|---|---------|-----------|-----|
| 5.1 | Best historical LB (0.79681) non-compliant | XLM-R + AraBERT = 927M > 600M limit | Rebuild with compliant architecture |
| 5.2 | Val F1 overestimates LB by 0.02–0.025 | Single 90/10 split → all models early-stop on same 2,035 rows → bias | Accept the gap; cross-fold would fix but 5×559M = 2795M > limit |
| 5.3 | C class over-predicted (FP > FN) | Phase 2 class weight `C=6.0` too high originally | Lowered to **2.5** in v10 → FPs reduced from 3,269 → 1,838 on val |
| 5.4 | Rule-based tweaks give only +0.001 val F1 | Model already learns most patterns; rules duplicate the signal | Focus switched from rules to **preprocessing** |
| 5.5 | CRF (Viterbi) collapsed predictions to 97.5% N | Transition matrix from N-dominated train → always routes to N | Removed CRF; use plain argmax |
| 5.6 | 35 random-initialized features hurt by −0.008 val F1 | New Linear layer starts random, fights pretrained classifier | Removed features; trust the backbone |
| 5.7 | Retraining XLM-R with v10 hyperparams hurt (−0.0021) | Original class weights were tuned for XLM-R; different model needs different schedule | Keep `xlmr_best.pt` as-is |
| 5.8 | 50/50 ensemble worse than stronger member | Weaker model (CamelBERT 0.7504) drags down the stronger (AraBERT 0.7941) | **Weighted ensemble** (0.60/0.40 found by grid search) |
| 5.9 | First submission failed (length mismatch, 16 rows) | Diacritic-only words become empty after normalization | At submission time, re-expand marks to original word count by inserting N at dropped positions |
| 5.10 | Disk fills at 100% during training | Shared server, multiple `.pt` checkpoints | Delete superseded `vN.pt` after `vN+1.pt` saves |
| 5.11 | GPU 1 contested by another user | Shared server | Allowed GPU 0 as secondary; run jobs sequentially or on less-utilized GPU |

---

## 6. Leaderboard Context

![Leaderboard](../figures/07_leaderboard.png)

Top teams (0.81+) likely use:
- **Correct Arabic preprocessing** (we verified this closes most of our gap)
- Some form of **data augmentation** within the corpus (we did not try — risk of violating "no external data")
- **Stacked / meta-classifier** on top of ensemble logits (not attempted)
- **Multi-seed SWA** with equally strong seeds (our v10b experiment proved seed variance can be high — v10b hit 0.7759 vs v10's 0.7941)

Our compliant LB **0.79034** is **0.026 behind rank 1 (BlackWater, 0.81607)** and would place us around rank 18 among compliant submissions today. The non-compliant LB 0.79681 sits at rank 18 of the public board.

---

## 7. Final Compliance Table

| Architecture | Total params | Compliant? | Best LB |
|-------------|-------------:|:----------:|:--------:|
| XLM-R large alone | 558.8M | ✓ | 0.78210 (run 2) |
| AraBERT large alone | 368.4M | ✓ | not submitted (val 0.7941) |
| **AraBERT v10 + CamelBERT v10 weighted (run 14)** | **476.9M** | **✓** | **0.79034** |
| AraBERT large + CamelBERT base simple | 476.9M | ✓ | not submitted (val 0.7806) |
| 3× BERT base models | ≈490M | ✓ | not tested (needs training) |
| **XLM-R large + AraBERT large (run 5)** | **927.2M** | **✗** | **0.79681** — does not count |
| 4-model XLM-R seeds + AraBERT | ≈2,200M | ✗ | 0.79590 — does not count |
| 5-fold XLM-R ensemble | 2,795M | ✗ | not tested (coach ruled "total is strict sum") |

---

## 8. Files (v10, kept on the team server, not in this repo)

- `submission_run14_fixed.csv` — the compliant 0.79034 LB submission
- `arabert_v10.pt` — AraBERT v2 large, Arabic-normalized, val F1 = 0.7941
- `camelbert_v10.pt` — CamelBERT mix base, Arabic-normalized, val F1 = 0.7504
- `exai_train_arabert_v10.py`, `exai_train_camelbert_v10.py` — training scripts
- `exai_run14.py` — final inference + rule tuning
- `bigram_rules.json`, `rules_v9.json` — EDA-derived rules
- `EXPERIMENTS_SUMMARY.md` — historical run log
- `../figures/*.png` — the 8 figures embedded above

---

## 9. What Would Be Next (Not Executed)

If pushing beyond 0.79034 LB within 600M:

1. **Stacked meta-classifier** on OOF predictions — small MLP taking `[logits_arabert, logits_camel, 2-gram features, distance features]` → 5-class. Standard competition technique, likely +0.005–0.01 LB.
2. **Multi-seed SWA with equally strong seeds** — retrain AraBERT 3 times with seeds that all converge to ≥0.79 val, then average weights. Stays compliant (one 368M model). Likely +0.003–0.008.
3. **Distill the non-compliant 927M ensemble into a single 559M student** — this is the only clean way to inherit Run 5's LB 0.79681 while staying compliant.
4. **Back-check the val/LB gap** by submitting any of the untested compliant variants (runs 7, 9, 11, 12) — if the −0.025 gap is actually smaller for ensembles, Run 14's true LB could be higher than projected.

---

*Generated 2026-12-05 for team KONGO. Compliant best = `submission_run14_fixed.csv`, LB = 0.79034, 476.9M params.*
