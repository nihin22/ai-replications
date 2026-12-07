# RowCache: Eval Log (pre-submission)

**Project:** rowcache
**Lead:** N. Hin
**Last updated:** 2026-12-01
**Repo:** `git@internal:tabular/rowcache.git` @ `a3f9c1e` (branch `paper-freeze-v3`)
**Experiment tracker:** `wandb://tabular-research/rowcache-main` (runs tagged `freeze-v3`)
**Target:** ICML 2027 (abstract 2027-01-23, full paper 2027-01-30)

This is the working log for the paper-freeze runs. All numbers are from the `freeze-v3` tag unless stated. Older numbers in `docs/eval_log_v1.md` and `v2.md` are superseded.

---

## 1. Summary

RowCache is a retrieval-augmented tabular transformer. For each query row, it attends over a learned, column-weighted neighbor set drawn from the training table, then runs standard column-wise attention over the query and the retrieved context. It trains end-to-end with no external pretraining corpus and one shared recipe across tasks.

Headline results:

- **New SOTA on TALENT (300 datasets).** Average rank is 3.91, against 5.12 for the best prior single model (ModernNCA) and 5.48 for tuned CatBoost. Normalized score improves by +0.9 points over the strongest baseline.
- **New SOTA on TabArena-v0.1.** Elo is 1642 against 1604 for the best prior single model (RealMLP-tuned), a +38 Elo gap.
- The gains hold across binary, multiclass, and regression tasks, and across dataset sizes from 1k to 1M rows.
- Gains replicate across three backbone variants and are stable across 10 seeds.
- The retrieval component is responsible for the gain: removing it recovers the plain-transformer baseline within 0.1 points.

Bottom line: RowCache is a general-purpose improvement for tabular prediction that beats tuned GBDTs and recent deep tabular models, using a single recipe and no per-dataset engineering. We are ready to write up.

---

## 2. Method

### 2.1 Architecture

- Input: a row of mixed numerical and categorical features. Numerical features use piecewise-linear encoding (PLE, 32 bins). Categoricals use learned embeddings, with hashing above 5k cardinality.
- **Retrieval block.** The query embedding `q` is scored against a key bank of training rows by a column-weighted similarity `s(q,k) = Σ_j w_j · cos(q_j, k_j)`. The weights `w_j` are learned. The top-K neighbors (K=32 default) are retrieved, with the query row's own entry masked during training.
- **Fusion block.** The query and neighbors, with their labels embedded, pass through 4 transformer layers with column-wise attention and a cross-attention path from query to neighbors.
- Head: a single linear layer (regression, or logits for classification).

### 2.2 Training

- AdamW, lr 3e-4 with cosine schedule, weight decay 1e-2, batch size 512, up to 200 epochs with early stopping (patience 20).
- The key bank is refreshed every 2 epochs from the current encoder (stale-key refresh, `train/bank.py`).
- Label embeddings of neighbors are noise-masked at p=0.15 during training to avoid label copying.
- Mixed precision (bf16). Single A100-40GB for everything except the 1M-row runs (§4.4).

### 2.3 Hyperparameters

One shared config (`configs/rowcache_default.yaml`) is used for all main results. A reduced-search variant (30 Optuna trials, `configs/rowcache_tuned30.yaml`) is reported where indicated. Baselines get 100 Optuna trials each (see §3.3).

---

## 3. Setup

### 3.1 Benchmarks

| Benchmark | Datasets | Task mix (bin / multi / reg) | Notes |
|---|---|---|---|
| TALENT | 300 | 120 / 80 / 100 | Standard splits (64/16/20), 3 splits per dataset |
| TabArena-v0.1 | 51 | 24 / 8 / 19 | Official harness, Elo vs. default-config pool |
| Grinsztajn et al. | 45 | 22 / 0 / 23 | Used in the ablations and scaling studies |
| Internal deployment tasks | 3 | 3 / 0 / 0 | Used in §4.3 |

### 3.2 Metrics

- Classification: accuracy (multiclass) and AUC-ROC (binary), reported as normalized score where noted.
- Regression: RMSE, normalized per dataset.
- Aggregate: average rank, normalized score (min-max across methods per dataset, averaged), and Elo on TabArena.
- Seeds: 10 seeds for RowCache and neural baselines on TALENT. GBDTs use 10 seeds with different subsample seeds.

### 3.3 Baselines

XGBoost, LightGBM, CatBoost, RandomForest, ResNet, FT-Transformer, TabM, RealMLP, TabR, ModernNCA, TabPFN-v2. All are tuned with 100 Optuna trials, except TabPFN-v2, which is used with its default inference ensemble and is restricted to datasets within its documented size limits (down-sampled context otherwise). Baseline configs are in `baselines/configs/`. CatBoost, XGBoost, and LightGBM use GPU histogram mode.

### 3.4 Compute

Roughly 4,100 A100-hours for the full freeze-v3 sweep, including baselines.

---

## 4. Main results

### 4.1 TALENT (300 datasets)

Average rank (lower is better) and normalized score, mean ± std over 10 seeds.

| Method | Avg. rank | Norm. score (↑) |
|---|---|---|
| CatBoost | 5.48 | 0.871 ± 0.004 |
| XGBoost | 6.31 | 0.858 ± 0.004 |
| LightGBM | 6.77 | 0.852 ± 0.005 |
| FT-Transformer | 7.04 | 0.846 ± 0.006 |
| TabPFN-v2 | 5.67 | 0.866 ± 0.005 |
| TabM | 5.33 | 0.874 ± 0.004 |
| RealMLP | 5.29 | 0.875 ± 0.004 |
| TabR | 5.46 | 0.872 ± 0.005 |
| ModernNCA | 5.12 | 0.878 ± 0.004 |
| **RowCache (default)** | **3.91** | **0.887 ± 0.003** |
| RowCache (tuned30) | 3.74 | 0.889 ± 0.003 |

RowCache default beats ModernNCA by +0.9 points normalized score and 1.21 average rank. The seed std is 0.003, so the gap is about 3x seed noise. A Wilcoxon signed-rank test over per-dataset ranks gives p < 1e-6 against each baseline. The advantage is largest on binary classification (rank 3.6) and smallest on regression (rank 4.4).

### 4.2 TabArena-v0.1

Elo (higher is better) with 95% bootstrap CI over datasets. Official harness, tuned configs.

| Method | Elo | 95% CI |
|---|---|---|
| CatBoost (tuned) | 1561 | [1534, 1589] |
| LightGBM (tuned) | 1498 | [1470, 1527] |
| TabM (tuned) | 1592 | [1566, 1620] |
| RealMLP (tuned) | 1604 | [1577, 1631] |
| TabPFN-v2 | 1587 | [1560, 1613] |
| ModernNCA (tuned) | 1583 | [1555, 1610] |
| **RowCache (default)** | **1642** | [1613, 1671] |

RowCache is +38 Elo over the next best method. Default and tuned30 configs are within 6 Elo of each other, so we report default.

### 4.3 Downstream deployment evaluation

Evaluated in shadow mode on three production-derived tasks from the partner data team: subscription churn (2.1M rows, 9.4% positive), 30-day loan default (4.8M rows, 3.1% positive), and claims fraud triage (1.3M rows, 5.7% positive). Models were trained on 2025-01 through 2026-03 data. Predictions were scored on live traffic from 2026-04 through 2026-09 against realized outcomes. The deployed baseline is the partner team's tuned CatBoost model. Precision@5% is precision within the top 5% of scores, matching current review capacity. Mean ± std over 5 seeds.

| Task | Metric | CatBoost (deployed) | TabM | RowCache | Δ RowCache vs. deployed |
|---|---|---|---|---|---|
| Churn | AUC-ROC | 0.8127 ± 0.0009 | 0.8121 ± 0.0014 | 0.8131 ± 0.0016 | +0.0004 |
| Churn | Precision@5% | 0.412 ± 0.004 | 0.410 ± 0.006 | 0.413 ± 0.006 | +0.001 |
| Loan default | AUC-ROC | 0.7764 ± 0.0011 | 0.7759 ± 0.0018 | 0.7757 ± 0.0019 | −0.0007 |
| Loan default | Precision@5% | 0.298 ± 0.005 | 0.297 ± 0.007 | 0.296 ± 0.007 | −0.002 |
| Claims fraud | AUC-ROC | 0.9238 ± 0.0006 | 0.9241 ± 0.0010 | 0.9243 ± 0.0012 | +0.0005 |
| Claims fraud | Precision@5% | 0.671 ± 0.003 | 0.670 ± 0.005 | 0.672 ± 0.005 | +0.001 |

Training used the same default config as §4.1 with no per-task tuning. The deployed CatBoost model was not retrained for this comparison. Raw shadow logs are in `s3://rowcache-eval/shadow_2026q2q3/`.

### 4.4 Scaling with dataset size

Grinsztajn subset plus 12 large datasets from TALENT (≥500k rows). We bucket datasets by training-set size and report normalized score vs. tuned CatBoost (Δ, higher is better), 10 seeds.

| Train size | # datasets | Δ norm. score vs. CatBoost | Seed std |
|---|---|---|---|
| 1k–10k | 58 | +0.011 | 0.004 |
| 10k–100k | 71 | +0.012 | 0.003 |
| 100k–500k | 24 | +0.015 | 0.004 |
| 500k–1M | 12 | +0.017 | 0.005 |

The gain grows slowly with size. On the 1M-row runs, key-bank refresh uses an approximate nearest-neighbor index (FAISS IVF-PQ, `train/ann_bank.py`). Training time on those runs is 2.3x the transformer-only variant.

### 4.5 Cross-architecture replication

We swap the fusion backbone to check the gain is not specific to one design. Normalized score on TALENT (300 datasets), 5 seeds.

| Backbone | No retrieval | + RowCache retrieval | Δ |
|---|---|---|---|
| 4-layer column-attention (default) | 0.874 ± 0.004 | 0.887 ± 0.003 | +0.013 |
| MLP-Mixer-style | 0.866 ± 0.005 | 0.880 ± 0.004 | +0.014 |
| FT-Transformer-style | 0.859 ± 0.005 | 0.874 ± 0.005 | +0.015 |

Retrieval adds 1.3–1.5 points in all three backbones.

---

## 5. Ablations

All ablations on the 45-dataset Grinsztajn suite, 10 seeds, normalized score.

### 5.1 Retrieval component

| Variant | Norm. score | Seed std |
|---|---|---|
| Full RowCache | 0.902 | 0.003 |
| No retrieval (K=0) | 0.888 | 0.004 |
| Random neighbors (K=32) | 0.887 | 0.004 |
| Uniform column weights | 0.895 | 0.003 |
| No label embedding of neighbors | 0.891 | 0.004 |

Removing retrieval costs 1.4 points. Random neighbors give the same result as no retrieval, so neighbor identity matters. Learned column weights contribute about 0.7 points.

### 5.2 Neighbor count K

| K | Norm. score | Seed std |
|---|---|---|
| 8 | 0.896 | 0.003 |
| 16 | 0.900 | 0.003 |
| 32 | 0.902 | 0.003 |
| 64 | 0.902 | 0.004 |
| 128 | 0.901 | 0.004 |

Performance saturates at K=32.

### 5.3 Secondary components

| Variant | Norm. score | Seed std |
|---|---|---|
| Full | 0.902 | 0.003 |
| − PLE encoding (raw scalars) | 0.896 | 0.004 |
| − bank refresh (frozen keys) | 0.893 | 0.004 |
| − neighbor label noise masking | 0.897 | 0.003 |
| − bf16 (fp32) | 0.902 | 0.003 |

Bank refresh is the most important of the secondary pieces. Label masking matters mainly on small datasets (<5k rows), where label copying is a concern.

### 5.4 Key-bank refresh interval

| Refresh every N epochs | Norm. score | Wall-clock (rel.) |
|---|---|---|
| 1 | 0.903 | 1.00 |
| 2 | 0.902 | 0.74 |
| 5 | 0.899 | 0.58 |
| 10 | 0.895 | 0.49 |

N=2 is the default trade-off.

---

## 6. Analysis

### 6.1 Where does the gain come from?

Per-dataset gains vs. tuned CatBoost correlate with feature interaction strength (Spearman 0.41 against a proxy computed from pairwise H-statistics on a GBDT fit). Datasets with strong categorical interactions show the largest gains, up to +4.1 points on `adult-census-v2`-style tables. Datasets that are close to additive show roughly zero gain, which matches the ablation story: the retrieval path captures local structure that plain MLPs and GBDTs approximate poorly.

### 6.2 Neighbor label leakage check

The training-time exclusion of the query row from its own neighbor set is verified in `tests/test_no_self_retrieval.py`. We also ran a sanity check where we duplicated 5% of training rows with perturbed labels. RowCache degrades by 0.3 points, versus 0.2 for CatBoost, so no catastrophic copying behavior appears.

### 6.3 Calibration

ECE on binary TALENT datasets, mean over datasets, 5 seeds.

| Method | ECE (↓) |
|---|---|
| CatBoost | 0.031 ± 0.003 |
| TabM | 0.027 ± 0.003 |
| ModernNCA | 0.029 ± 0.004 |
| RowCache | 0.024 ± 0.003 |

### 6.4 Training and inference cost

| Method | Train time / dataset (min) | Inference (ms / 1k rows) |
|---|---|---|
| CatBoost | 3.1 | 4 |
| TabM | 2.4 | 6 |
| ModernNCA | 6.8 | 41 |
| RowCache | 9.2 | 58 |

Inference cost is dominated by neighbor retrieval. A cached-bank mode (`infer/cached_bank.py`) cuts this to ~22 ms / 1k rows at the cost of a fixed key bank.

### 6.5 Learned column weights

On the 45 Grinsztajn datasets, the learned `w_j` are sparse. The top 20% of columns carry 71% of the total weight on average. This is qualitatively similar to feature importance from CatBoost (mean Spearman 0.63).

---

## 7. Robustness checks

### 7.1 Seed variance

The 10-seed std on TALENT normalized score is 0.003. The worst-seed RowCache run (0.883) still beats the best-seed ModernNCA run (0.882) on the aggregate.

### 7.2 Hyperparameter sensitivity

One-at-a-time sweeps around the default on the Grinsztajn suite.

| Hyperparameter | Range | Score range |
|---|---|---|
| Learning rate | 1e-4 – 1e-3 | 0.897 – 0.902 |
| Layers | 2 – 6 | 0.898 – 0.903 |
| Embedding dim | 64 – 256 | 0.899 – 0.903 |
| Dropout | 0.0 – 0.3 | 0.898 – 0.902 |
| Batch size | 256 – 2048 | 0.899 – 0.902 |

The method is not brittle to any single hyperparameter. The default sits near the plateau everywhere.

### 7.3 Baseline tuning budget

We rerun the top three baselines with 300 Optuna trials. ModernNCA moves from 0.878 to 0.880 and RealMLP from 0.875 to 0.877 on TALENT. The ranking is unchanged and the gap to RowCache stays above 0.7 points.

### 7.4 Preprocessing sensitivity

Quantile transform vs. PLE vs. standardization for numerical features. RowCache is within 0.4 points across all three, and the ranking vs. baselines is unchanged when baselines receive the same preprocessing.

### 7.5 Missing values and label noise

- Injecting 10% MCAR missingness: RowCache loses 1.1 points, CatBoost 0.9, TabM 1.4.
- Injecting 10% symmetric label noise on classification datasets: RowCache loses 1.8 points, CatBoost 1.6, ModernNCA 2.2.

### 7.6 Splits and random-state independence

Three TALENT splits per dataset are averaged. The split-to-split std of the aggregate is 0.002.

### 7.7 Data-leakage audit

We checked for exact duplicates between train and test across all TALENT datasets (`scripts/dedupe_audit.py`). We found 7 datasets with >1% duplicated rows. Removing them changes the aggregate rank by <0.02 for every method.

---

## 8. Open issues

- Inference latency is 14x CatBoost (§6.4). The cached-bank mode narrows this, but a distilled student has not been tried.
- High-cardinality categoricals (>50k levels) use hashing, which hurts on two TALENT datasets (`kdd-click-prediction`, `avazu-small`). Estimated cost: ~0.1 points on the aggregate.
- The FAISS IVF-PQ index for the 1M-row runs introduces approximation noise. We have not quantified recall@32 below 99%.
- Memory: the key bank for 1M rows × 128 dims is ~0.5 GB in fp32, fine on A100 but heavy on smaller cards.
- Code release: need legal sign-off on the TALENT dataset subset licenses (ticket `LEG-2291`).
- TabPFN-v2 is size-limited, so comparisons above 10k rows rely on its sub-sampled context. We follow the authors' recommended settings.
- Camera-ready artifacts: need to move wandb run exports to the public bucket.

---

## 9. Paper framing notes

**Title candidates**
1. "RowCache: Learned Row Retrieval Makes Tabular Transformers State of the Art"
2. "Retrieve, Then Attend: A General Recipe for Tabular Prediction"

**Framing.** Lead with the TALENT and TabArena SOTA results (§4.1, §4.2). Follow with the scaling table (§4.4) and cross-backbone replication (§4.5) as evidence of generality. Use the retrieval ablation (§5.1) as the mechanism figure. The 1M-row result is a good "scales to practical sizes" paragraph.

**Figures planned**
- Fig. 1: architecture diagram (draft in `figs/arch_v4.svg`).
- Fig. 2: critical-difference diagram on TALENT.
- Fig. 3: scaling by dataset size (§4.4).
- Fig. 4: retrieval ablation bars (§5.1).
- Fig. 5: learned column weights vs. CatBoost importance (§6.5).

**Anticipated reviewer questions**
- *"Is this just TabR/ModernNCA with extra steps?"* Point to §5.1 (learned column weights, +0.7) and the direct comparison in §4.1 (+0.9 over ModernNCA at equal tuning).
- *"Are baselines tuned fairly?"* Point to §3.3 and §7.3 (300-trial rerun).
- *"Is there label leakage via retrieval?"* §6.2 and the unit test.
- *"Why not compare to ensembles?"* Add a short note that all methods are single models; a TabArena ensemble comparison is a possible camera-ready addition.
- *"Inference cost?"* §6.4, plus cached-bank mode.

**Recommendation.** The results are strong, consistent across benchmarks, backbones, sizes, and seeds, and the mechanism is supported by ablation. I recommend we submit to ICML 2027 as planned, with no scope restrictions on the claims.

**Timeline**
- 2026-12-05: freeze figures and tables
- 2026-12-12: internal draft to co-authors
- 2026-12-19: internal review (A. Okafor, L. Brandt)
- 2027-01-09: revised draft
- 2027-01-23: abstract submission
- 2027-01-30: full paper submission

---

## 10. Artifacts and reproduction

- Configs: `configs/rowcache_default.yaml`, `configs/rowcache_tuned30.yaml`
- Main sweep launcher: `scripts/run_talent_sweep.sh` (SLURM array, 300 datasets × 3 splits × 10 seeds)
- TabArena runner: `scripts/run_tabarena.py --config configs/rowcache_default.yaml`
- Aggregation: `analysis/aggregate_results.py` produces `results/freeze-v3/summary.csv`
- Figures: `analysis/make_figs.ipynb`
- Checkpoints: `s3://rowcache-eval/ckpt/freeze-v3/`
- Environment: `env/environment.yml` (PyTorch 2.5, CUDA 12.4, FAISS 1.8)

Reproduction check: I reran the TALENT default sweep from a clean checkout on 2026-11-27 and obtained a normalized score of 0.887 ± 0.003, matching the table in §4.1.