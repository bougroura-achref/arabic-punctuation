# Arabic Punctuation Restoration — EXAI 2026 (Team KONGO)

Our solution to the **ETC EXAI 2026 Arabic Punctuation Restoration** challenge (ENSIA Tech Community, hosted on Kaggle).

> لا تنتظر. لا، انتظر. — same words, one comma, opposite meaning.

Given an Arabic passage with all punctuation removed, predict for **every gap between two words** whether it takes a
**period `.`**, a **comma `،`**, a **question mark `؟`**, a **colon `:`**, or **nothing**.

| Code | Class | Mark | Share of train gaps |
|:---:|---|:---:|---:|
| `N` | none | — | 92.32 % |
| `C` | comma | `،` `,` | 5.80 % |
| `P` | period | `.` | 1.72 % |
| `D` | colon | `:` | 0.10 % |
| `Q` | question | `؟` `?` | 0.07 % |

- **Metric**: macro-F1 over `C, P, Q, D` (each class counts 25 %, `N` is not scored). This makes the very rare `Q` and `D` classes as important as commas.
- **Constraints**: ≤ **600M parameters in total** across all models used, only the provided data (no external data, no augmentation or generation), and only pretrained checkpoints that were public before the challenge.
- **Data**: 20,346 labelled training passages (≈ 50 words each), 83,466 test passages (up to 1,383 words).

## Results

| Approach | Models (params) | Validation F1 | Public LB |
|---|---|---:|---:|
| v10, run 5 | XLM-R large + AraBERT large (927M, **over the 600M limit**) | 0.8071 | 0.79681 |
| v10, run 14 (best rule-compliant v10) | AraBERT large + CAMeLBERT-mix, weighted 60/40 + word rules (477M) | 0.8000 | **0.79034** |
| v11 (final pipeline, this repo) | best ≤ 600M blend of k-fold backbones | 5-fold OOF | _to be filled in_ |

Leaderboard at the time of writing: rank 18 of 27; the winning score was 0.81607.

## The final pipeline (v11)

The first approach (v10) plateaued at about 0.79. Analysis showed four structural problems. v11 fixes each one:

| v10 problem | v11 fix |
|---|---|
| A single 10 % validation split held only ≈ 64 `Q` and ≈ 97 `D`. Per-class F1 moved ±0.03 by luck, and every choice was tuned on that noise. Validation sat 0.02 above the LB. | **5-fold cross-validation over all 20,346 passages.** Out-of-fold (OOF) predictions cover all 639 `Q` and 971 `D`. Every backbone uses the same folds, so blends compare fairly. |
| No per-class decision thresholds. Class weights, focal loss and 200+ hand-written word rules gained only about +0.001. | **Per-class bias tuning** on OOF log-probabilities, directly maximising macro-F1. |
| Final models trained on 90 % of the data. | Each final model is **retrained on 100 %** with the same recipe. |
| The label was read from word *i*'s first sub-token only. The model never looked at the next word. | **Gap head**: `[last sub-token of word i ‖ first sub-token of word i+1] → MLP`. |
| Two-phase training (CE, then focal loss with frozen layers). Phase 2 regressed every time. | A **single phase**: cross-entropy, layer-wise LR decay, warmup + linear decay, passages with `Q`/`D` oversampled ×3. |
| Alef unification merged أن / إن, losing comma cues. Dropped diacritic-only words broke the submission length. | Light normalization (invisible chars, diacritics, tatweel) applied **per word**, so the word count never changes. |
| Truncation at 384 tokens. | **Sliding windows** with context. Every gap of every passage is predicted, checked by an assertion. |

```
train.csv ──► per-word normalisation ──► tokenizer ──► sliding windows
                                                         │
             ┌───────────── 5 folds (seed 42) ───────────┤
             ▼                                           ▼
   encoder + gap head  ──► OOF probabilities     full-data model ──► test probabilities
             │                                           │
             └──────────────► blend_submit.py ◄──────────┘
        every model combination with total params ≤ 600M
        × blend-weight grid × per-class bias tuning (on OOF)
                          ▼
                 submission_run<N>.csv  (validated)
```

### Backbones supported

| key | Hugging Face checkpoint | lr | epochs |
|---|---|---:|---:|
| `arabert_large` | `aubmindlab/bert-large-arabertv02` | 1.5e-5 | 4 |
| `xlmr_large` | `FacebookAI/xlm-roberta-large` | 1e-5 | 4 |
| `arbertv2` | `UBC-NLP/ARBERTv2` | 3e-5 | 5 |
| `marbertv2` | `UBC-NLP/MARBERTv2` | 3e-5 | 5 |
| `araelectra` | `aubmindlab/araelectra-base-discriminator` | 5e-5 | 5 |
| `camelbert_msa` / `camelbert_mix` | `CAMeL-Lab/bert-base-arabic-camelbert-{msa,mix}` | 3e-5 | 5 |
| `mdeberta` | `microsoft/mdeberta-v3-base` | 3e-5 | 5 |

Common settings: batch 32, max 512 tokens, AdamW (β = 0.9/0.98), layer-wise LR decay 0.85–0.90, head LR 2e-4, bf16 autocast, gradient clipping 1.0.

## Repository layout

```
src/train_kfold.py     trains one backbone: 5-fold OOF probs + full-data model + test probs + meta.json
src/blend_submit.py    searches all ≤600M combinations, tunes weights + class biases, writes the submission
src/run_queue.sh       trains several backbones in sequence on one GPU
docs/v10_experimental_report.md   full report of the first approach (runs 1–14)
figures/               plots used in the v10 report
data/                  train.csv (20,346 labelled passages), test.csv (83,466), sample_submission.csv
```

## How to run

The competition data is in `data/` and the scripts read it from there by default (`--data` to change it). Run every command from the repo root.

```bash
pip install -r requirements.txt

# quick sanity check (small model, 2,000 passages)
python src/train_kfold.py --model araelectra --smoke 2000 --epochs 3

# full training, one backbone per GPU queue
CUDA_VISIBLE_DEVICES=0 nohup bash src/run_queue.sh arabert_large arbertv2 camelbert_msa > q0.out 2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup bash src/run_queue.sh araelectra xlmr_large marbertv2   > q1.out 2>&1 &

# blend whatever has finished and write exai_output/submission_run15.csv
python src/blend_submit.py --run 15
grep -A12 SUMMARY exai_output/run15.log
```

Outputs per backbone, in `exai_output/v11/<tag>/`:
- `oof.npy`: OOF probabilities for every epoch
- `test.npy`
- `full.pt`
- `meta.json`: HF id and commit, hyperparameters, timestamps, library versions, exact parameter count

The blend script asserts the 600M limit and checks the submission against the original `test.csv`: row count, `n−1` codes per row, and allowed characters only.

Rough timing on one A100: 30–40 min for a base model, 1.5–2 h for a large one (5 folds + full model). Local check on an RTX 4060: AraELECTRA with only 2,000 training passages reached 0.742 OOF macro-F1.

## Lessons learned

1. **Validation design comes first.** With classes rarer than 1 in 1,000, a 10 % split is noise. k-fold OOF changed which decisions looked good.
2. **Tune the decision rule for the metric.** Per-class biases on log-probabilities beat class weights, focal loss and hand-written rules.
3. **Match preprocessing to pretraining.** Normalization helped AraBERT/CAMeLBERT (+0.010 / +0.012) but hurt XLM-R (−0.012).
4. **Equal-weight ensembles can hurt.** A 50/50 average of a strong and a weak model scored below the strong model alone. Weights must be tuned.
5. **What did not work:** a CRF decoder (collapsed to 97.5 % `N`, LB 0.336), 35 hand-crafted features on a randomly initialised layer, and averaging the weights of seeds that converged to very different scores.

## License

Code released under the MIT License. The data in `data/` was provided by the ETC EXAI 2026 organisers and remains theirs.
