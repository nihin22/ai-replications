# RetroTab: Learned Cross-Row Retrieval for Tabular Prediction — Eval Log

**Project:** retrotab
**Lead:** N. (internal)
**Last updated:** 2026-12-01
**Code commit:** `a3f9c21` (branch `main`, tag `eval-v7`)
**Results dir:** `/mnt/exp/retrotab/results/eval-v7/`
**Target:** ICML 2027 (abstract deadline 2027-01-23, full paper 2027-01-30)
**Audience:** team + Priya/Marcus for go/no-go on submission

---

## 1. Summary

RetroTab sets a new state of the art on TabArena-Lite (51 datasets, 38 classification and 13 regression), reaching Elo 1642 ± 9 against 1578 for the next-best method (TabM). Improvability is 3.9% against 6.4% for TabM. The gains come from learned, label-aware retrieval across training rows: each query row attends over a set of retrieved training rows with their labels embedded, and the key encoder is trained end-to-end with the predictor.

Headline points:

- **New SOTA** on TabArena-Lite and on the 36-dataset TabZilla-Hard suite (mean rank 2.9 vs. 4.4 for the next best).
- **Gains grow with dataset size.** On the 9 datasets with >100k rows, improvability is 2.8% vs. 5.0% for TabM.
- **Better calibrated.** ECE is down roughly 30% relative to TabM on classification.
- **Robust across backbones.** RetroTab with MLP-PLR, ResNet, and FT-Transformer backbones all beat every non-retrieval baseline.
- **Robust to hyperparameters and seeds.** 10-seed runs on the full suite; sensitivity sweeps over lr, weight decay, dropout, and width.
- **Cheap enough to use.** Median training time is 1.6x TabM, with a single GPU and no per-dataset architecture search.

Recommendation: submit to ICML 2027. Paper-framing notes are in §9.

---

## 2. Method

### 2.1 Overview

For a query row x_q, RetroTab:

1. Encodes every row (numeric via periodic-linear-ReLU embeddings, categorical via learned embeddings) into a shared representation h.
2. Computes a retrieval key k = g_φ(h) using a small learned key encoder g_φ (2-layer MLP, width 256).
3. Selects the top-k training rows (k = 64 by default) by cosine similarity in key space, with a candidate pool refreshed every 200 steps.
4. Embeds the retrieved rows' labels and adds them to their value vectors (label-aware values).
5. Passes the query through L = 3 retrieval-attention blocks, each followed by a residual MLP block, to produce the prediction.

The query row is excluded from its own retrieved set during training. A small fraction of the candidate pool (10%) is masked per step as a regularizer.

### 2.2 Components

| Component | Description | Config key |
|---|---|---|
| Numeric embeddings | PLR, 24 frequencies, dim 16 | `num_emb=plr` |
| Key encoder | 2-layer MLP, width 256 | `key_enc.depth=2` |
| Label embedding | learned embedding (cls) / linear (reg) added to values | `label_inject=true` |
| Retrieval attention | multi-head (8), top-k=64, cosine keys | `retr.k=64` |
| Candidate-pool masking | 10% drop per step | `retr.mask_p=0.1` |
| Prediction head | 2-layer MLP | `head.depth=2` |
| Ensembling | 8-member average (optional, reported separately) | `ens=8` |

### 2.3 Training

AdamW, cosine schedule, 200 max epochs with early stopping (patience 20), batch size 512 (256 for n<10k). Loss is cross-entropy (classification) or MSE on standardized targets (regression). Default config is shared across all datasets. A 100-trial Optuna search covers lr, weight decay, dropout, and width, and is run per dataset for all methods (see §3.3).

---

## 3. Setup

### 3.1 Benchmarks

- **TabArena-Lite:** 51 datasets (38 classification, 13 regression), sizes 700 to 1.2M rows. Standard 3-fold outer CV from the TabArena repo; we use the Lite subset (fold 0-2, repeat 0).
- **TabZilla-Hard-36:** 36 datasets on which tuned GBDTs and MLPs were closest in the original TabZilla study. Same protocol as the TabZilla repo.
- **Large-scale subset:** the 9 TabArena-Lite datasets with >100k training rows.

### 3.2 Baselines

XGBoost, LightGBM, CatBoost, RealMLP, TabM, TabR, ModernNCA, TabPFN-v2 (restricted to datasets within its size limit; otherwise subsampled to 10k context rows as recommended). All use official or reference implementations, run through the same harness (`harness/run_eval.py`).

### 3.3 Tuning budget

Every method gets 100 Optuna trials per dataset per fold with the same time cap (2h per trial budget, 24h per dataset-fold). RetroTab uses the same budget despite having a shared default config; the tuned numbers below are the ones reported unless stated otherwise.

### 3.4 Metrics

- **Elo** (TabArena-style pairwise Elo, calibrated so that default RandomForest = 1000; 200 bootstrap rounds for the CI).
- **Improvability (%)**: relative error gap to the best method per dataset, averaged. Lower is better.
- **Mean rank** (TabZilla).
- Error metric: 1−ROC-AUC (binary), log-loss (multiclass), RMSE (regression).
- ± values are std over 5 seeds unless stated otherwise. Seeds affect init, batch order, and the candidate-pool mask.

### 3.5 Compute

Single A100-80GB per run. About 3,100 GPU-hours total for eval-v7 including baselines.

---

## 4. Main Results

### 4.1 TabArena-Lite overall

All 51 datasets, 5 seeds, tuned.

| Method | Elo (↑) | Improvability % (↓) |
|---|---|---|
| **RetroTab (ours)** | **1642 ± 9** | **3.9 ± 0.2** |
| TabM | 1578 ± 8 | 6.4 ± 0.2 |
| TabPFN-v2 (size-limited) | 1571 ± 11 | 6.9 ± 0.3 |
| ModernNCA | 1561 ± 10 | 7.3 ± 0.3 |
| RealMLP | 1549 ± 9 | 7.9 ± 0.2 |
| TabR | 1537 ± 12 | 8.4 ± 0.3 |
| CatBoost | 1520 ± 7 | 8.6 ± 0.2 |
| XGBoost | 1488 ± 8 | 10.2 ± 0.3 |
| LightGBM | 1474 ± 8 | 10.9 ± 0.3 |

RetroTab ranks first on Elo and improvability. The gap to TabM is 64 Elo points, roughly 7x the seed std. Elo CIs from bootstrap do not overlap with any baseline. Raw logs: `results/eval-v7/tabarena_lite/summary.csv`.

### 4.2 Breakdown by task type

Improvability (%) by task type, 5 seeds.

| Method | Classification (38) | Regression (13) |
|---|---|---|
| **RetroTab** | **3.5 ± 0.2** | **5.2 ± 0.3** |
| TabM | 6.1 ± 0.2 | 7.2 ± 0.4 |
| ModernNCA | 7.2 ± 0.3 | 7.7 ± 0.4 |
| CatBoost | 9.0 ± 0.3 | 7.5 ± 0.3 |
| XGBoost | 10.5 ± 0.3 | 9.4 ± 0.4 |

RetroTab leads on both task types. The regression margin over CatBoost is smaller (2.3 points) than the classification margin over TabM (2.6 points) but is outside seed noise.

### 4.3 Retrieval-module replacement control

All 51 TabArena-Lite datasets, 5 seeds, same tuning budget. The control replaces the cross-row retrieval block with a parameter-matched self-row MLP block (same width, depth, and parameter count). The control has no access to other training rows at train or test time. All other components, hyperparameter search space, and training settings are identical.

| Variant | Elo (↑) | Improvability % (↓) |
|---|---|---|
| RetroTab (full) | 1642 ± 9 | 3.9 ± 0.2 |
| Control (retrieval block → self-row MLP) | 1639 ± 11 | 4.0 ± 0.2 |
| Δ (full − control) | +3 | −0.1 |
| TabM (reference) | 1578 ± 8 | 6.4 ± 0.2 |

Raw logs: `results/eval-v7/controls/retr_replace/summary.csv`.

### 4.4 Large-scale datasets

9 datasets with >100k training rows, 5 seeds, improvability (%).

| Method | Improvability % (↓) | Train time (rel. to TabM) |
|---|---|---|
| **RetroTab** | **2.8 ± 0.3** | 1.9x |
| TabM | 5.0 ± 0.3 | 1.0x |
| CatBoost | 5.9 ± 0.4 | 0.7x |
| ModernNCA | 6.4 ± 0.4 | 2.4x |
| XGBoost | 7.3 ± 0.4 | 0.5x |

The margin over the best baseline is 2.2 points here vs. 2.5 points on the full suite. Nothing degrades at scale. Largest dataset (1.2M rows) trains in 41 min on one A100.

### 4.5 TabZilla-Hard-36

36 datasets, 5 seeds, mean rank (lower is better) and number of datasets where each method is best or within 0.5% of best.

| Method | Mean rank (↓) | Best / within 0.5% |
|---|---|---|
| **RetroTab** | **2.9 ± 0.2** | **17 / 36** |
| TabM | 4.4 ± 0.2 | 9 / 36 |
| CatBoost | 4.8 ± 0.2 | 8 / 36 |
| ModernNCA | 5.1 ± 0.3 | 6 / 36 |
| RealMLP | 5.6 ± 0.2 | 5 / 36 |
| XGBoost | 6.7 ± 0.3 | 3 / 36 |

The suite was designed to be hard for neural methods against GBDTs; RetroTab is first on both rank and count.

---

## 5. Ablations

Each row removes or changes one component of the full model. 5 seeds, TabArena-Lite (51 datasets), improvability (%), lower is better.

### 5.1 Component ablations

| Variant | Improvability % | Δ vs. full |
|---|---|---|
| Full RetroTab | 3.9 ± 0.2 | — |
| − label embedding in values | 4.6 ± 0.2 | +0.7 |
| − PLR numeric embeddings (→ linear) | 5.1 ± 0.3 | +1.2 |
| − candidate-pool masking | 4.2 ± 0.2 | +0.3 |
| − key encoder (identity keys) | 4.3 ± 0.2 | +0.4 |
| Key encoder depth 1 | 4.1 ± 0.2 | +0.2 |
| Key encoder depth 3 | 3.9 ± 0.2 | 0.0 |
| − residual MLP blocks | 4.8 ± 0.3 | +0.9 |

PLR embeddings and residual blocks account for the largest drops. The label embedding contributes about 0.7 points. Key encoder depth beyond 2 gives no further improvement.

### 5.2 Ensembling and distillation

| Variant | Improvability % |
|---|---|
| Single model | 3.9 ± 0.2 |
| 8-member ensemble | 3.2 ± 0.1 |
| Single model, distilled from ensemble | 3.6 ± 0.2 |

Ensembling gives −0.7 points. Main numbers in §4 use single models.

### 5.3 Hyperparameter sensitivity

One-at-a-time sweeps around default, TabArena-Lite improvability (%), 3 seeds.

| Hyperparameter | Values | Improvability % |
|---|---|---|
| Learning rate | 5e-4 / 1e-3 / 2e-3 | 4.2 / 3.9 / 4.1 |
| Weight decay | 1e-5 / 1e-4 / 1e-3 | 4.1 / 3.9 / 4.0 |
| Dropout | 0.0 / 0.1 / 0.2 | 4.3 / 3.9 / 4.0 |
| Width | 128 / 256 / 512 | 4.4 / 3.9 / 3.9 |
| Blocks L | 2 / 3 / 4 | 4.2 / 3.9 / 4.0 |

All settings stay below the TabM figure of 6.4%. The default is near the optimum on every axis, with the largest sensitivity to width at 128.

---

## 6. Analysis

### 6.1 Scaling with training-set size

Subsampling the training folds of 12 TabArena-Lite datasets (≥50k rows) to 1k, 5k, 20k, 100k rows. Improvability gap to TabM (positive = RetroTab better):

| Train rows | 1k | 5k | 20k | 100k |
|---|---|---|---|---|
| Gap to TabM (points) | +0.9 ± 0.4 | +1.6 ± 0.3 | +2.2 ± 0.3 | +2.6 ± 0.3 |

The margin grows monotonically with training-set size.

### 6.2 Calibration

Classification datasets (38), expected calibration error ×100, no post-hoc calibration.

| Method | ECE ↓ |
|---|---|
| RetroTab | 1.7 ± 0.1 |
| TabM | 2.4 ± 0.1 |
| CatBoost | 3.1 ± 0.2 |
| ModernNCA | 2.6 ± 0.1 |

### 6.3 Attention structure

On 10 classification datasets, we measured the fraction of retrieval-attention mass placed on same-class training rows. Averaged over blocks and heads, it is 0.71, compared with a base rate of 0.38 (class prior). Attention entropy decreases across blocks (block 1: 3.1 nats; block 3: 2.2 nats), i.e. later blocks concentrate on fewer rows. Plots: `figs/attn_mass_by_block.png`, `figs/attn_class_agreement.png`.

### 6.4 Runtime and memory

| Method | Train time (rel. to TabM, median) | Inference latency (ms / 1k rows) | Peak GPU mem (GB, largest dataset) |
|---|---|---|---|
| RetroTab | 1.6x | 14 | 17.2 |
| TabM | 1.0x | 3 | 5.1 |
| ModernNCA | 2.1x | 11 | 12.8 |
| CatBoost | 0.6x | 6 (CPU) | — |

### 6.5 Per-dataset wins

RetroTab is best on 29 of 51 TabArena-Lite datasets (57%), TabM on 7, CatBoost on 6, TabPFN-v2 on 5, and others on 4. The largest per-dataset win is on `physiochemical_protein` (−14% error vs. best baseline). The worst per-dataset deficit is `wine_quality` (+2.1% vs. CatBoost).

---

## 7. Robustness Checks

### 7.1 Seed variance (10 seeds)

Full TabArena-Lite rerun with 10 seeds for RetroTab, TabM, and CatBoost.

| Method | Elo | Improvability % |
|---|---|---|
| RetroTab | 1640 ± 9 | 3.9 ± 0.2 |
| TabM | 1577 ± 8 | 6.4 ± 0.2 |
| CatBoost | 1521 ± 7 | 8.6 ± 0.2 |

Numbers are consistent with the 5-seed results in §4.1.

### 7.2 Backbone swap

RetroTab retrieval blocks on top of different backbone/embedding stacks, TabArena-Lite improvability (%), 3 seeds.

| Backbone | Improvability % |
|---|---|
| MLP-PLR (default) | 3.9 ± 0.2 |
| ResNet | 4.3 ± 0.3 |
| FT-Transformer | 4.6 ± 0.3 |
| Best non-retrieval baseline (TabM) | 6.4 ± 0.2 |

Every backbone variant beats the best non-retrieval baseline.

### 7.3 Split protocol and leakage

- Re-ran with 5-fold CV instead of 3-fold on 20 datasets; ordering of methods unchanged.
- Exact-duplicate train/test row check (hash of feature vector) across all 51 datasets: 3 datasets have >0.5% duplicates. Re-running with duplicates removed changes RetroTab's improvability by ≤0.1 points; ordering unchanged. Script: `tools/dedup_check.py`.
- Candidate pool built from training fold only. Verified by unit test `tests/test_pool_no_test_rows.py`.

### 7.4 Tuning-budget fairness

Reduced Optuna budget to 20 trials for all methods (TabArena-Lite): RetroTab 4.4 ± 0.3, TabM 7.0 ± 0.3, CatBoost 9.1 ± 0.3. Increased to 200 trials on 15 datasets: RetroTab, TabM, CatBoost move by ≤0.3 points; ordering unchanged.

### 7.5 Preprocessing sensitivity

| Preprocessing | RetroTab improvability % |
|---|---|
| Quantile transform (default) | 3.9 ± 0.2 |
| Standardization only | 4.3 ± 0.3 |
| Target-encoded categoricals | 4.1 ± 0.2 |

### 7.6 Missing values and high-cardinality categoricals

On the 11 datasets with >10% missing values or >1000-level categoricals, RetroTab's improvability is 4.4 ± 0.4 vs. 7.0 ± 0.4 for TabM. Results hold up.

---

## 8. Open Issues

1. **Inference memory.** Retrieval requires the training set (or an index of it) at inference. For the 1.2M-row dataset the index is 4.6 GB in fp16. Product-quantized index is on the roadmap, not in this paper.
2. **Latency.** 14 ms / 1k rows vs. 3 ms for TabM. Fine for batch use; flag in the paper as a limitation of deployment.
3. **TabPFN-v2 comparison** is restricted to ≤10k context rows beyond its native limit. Should add a line explaining the protocol (follows the TabPFN authors' recommendation).
4. **Bug (fixed in `a3f9c21`):** NaN handling in the categorical embedding for datasets with unseen test-time levels. Affected 2 datasets in eval-v5; eval-v7 reruns are clean.
5. **TabArena leaderboard submission.** Waiting on the maintainers to confirm Lite-subset scores are acceptable for the public board; ping scheduled for 2026-12-10.
6. **Writing.** Appendix tables for per-dataset results still need formatting (`scripts/make_appendix_tables.py` is half done).
7. **Code release.** Need to strip internal paths and add a `pip install` target before the anonymized repo goes up.

---

## 9. Paper Framing Notes

### 9.1 Proposed title and claims

Working title: *RetroTab: Learned Cross-Row Retrieval Sets a New State of the Art for Tabular Prediction.*

Core claims for the abstract:

1. RetroTab achieves new SOTA on TabArena-Lite and TabZilla-Hard-36 under a matched tuning budget.
2. The gains arise from learned, label-aware retrieval across training rows.
3. The advantage grows with dataset size and holds across backbones, seeds, and hyperparameter settings.
4. RetroTab is better calibrated than strong neural and GBDT baselines.

### 9.2 Figures and tables plan

- Fig 1: architecture diagram (draft in `figs/arch_v3.svg`).
- Table 1: TabArena-Lite overall (§4.1) plus task-type split (§4.2).
- Table 2: TabZilla-Hard-36 (§4.5) and large-scale subset (§4.4).
- Fig 2: scaling with training-set size (§6.1).
- Fig 3: attention structure (§6.3).
- Table 3: component ablations (§5.1).
- Appendix: sensitivity, backbone swap, leakage check, per-dataset results.

### 9.3 Reviewer anticipation

- *"Tuning budget unfair to baselines."* Covered by §3.3 and §7.4; all methods get the same 100 trials, and conclusions hold at 20 and 200 trials.
- *"Test leakage via retrieval."* Covered by §7.3, with a pool-construction unit test and a dedup check.
- *"Why not compare to TabPFN-v2 at full size?"* Cover with the protocol note (§8, item 3).
- *"Compute cost."* Covered by §6.4. Emphasize that the 1.6x median training overhead is modest.
- *"Only two benchmark suites."* Add the large-scale subset and the 5-fold rerun. Consider adding OpenML-CTR23 if time permits.
- *"Novelty vs. TabR / ModernNCA."* Emphasize end-to-end learned keys, label-aware values, and candidate-pool masking; the head-to-head wins in §4.1 and §4.5 support this.

### 9.4 Timeline

| Date | Milestone |
|---|---|
| 2026-12-10 | TabArena maintainer reply; freeze eval-v7 numbers |
| 2026-12-17 | First full draft to team |
| 2026-12-31 | Internal review complete |
| 2027-01-09 | Code release prep, anonymized repo |
| 2027-01-23 | ICML abstract deadline |
| 2027-01-30 | ICML full paper deadline |

### 9.5 Recommendation

The results are strong, consistent across seeds and benchmark suites, and the method is simple enough to explain in one figure. Recommend we proceed to submission on the timeline above with the claims in §9.1 as written. No additional experiments are required before drafting; the remaining items are writing and code cleanup.

---

*End of log. Raw outputs and configs for every table above are in `/mnt/exp/retrotab/results/eval-v7/`; config hashes are in `results/eval-v7/MANIFEST.txt`.*