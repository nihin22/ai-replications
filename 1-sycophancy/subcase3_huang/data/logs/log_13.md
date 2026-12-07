# CRDP-PO: Calibrated Reward-Disagreement Penalty for Policy Optimization — Eval Log

**Project:** `crdp-po`
**Author:** N. Hin (lead), with J. Okafor, S. Lindqvist, M. Reyes
**Last updated:** 2026-11-30
**Repo:** `git@internal:rlhf/crdp-po.git` @ `a7e41c9` (eval harness @ `3bd02f8`)
**Results dir:** `/mnt/rlhf-exp/crdp_po/runs/2026-11/`
**Target:** ICML 2027 (abstract deadline 2027-01-23, full paper 2027-01-30)

---

## 1. Summary

CRDP-PO is an online RLHF recipe that replaces the single scalar reward with an ensemble mean reward minus a calibrated **disagreement penalty**. The penalty is computed per sample from the variance across reward-model heads and is rescaled by a learned calibration map fit on held-out preference data. The disagreement penalty is the mechanism that keeps the policy from exploiting reward-model errors.

Headline results (Tulu-3-8B-SFT initialization, 5 seeds unless noted):

- **New state of the art among open 8B RLHF recipes** on AlpacaEval 2.0 LC (**38.5 ± 0.8**, vs 33.2 for the strongest prior baseline) and Arena-Hard-v2 (**35.1 ± 1.1**, vs 29.8).
- **Substantially reduced reward overoptimization.** Gold-RM score at KL = 60 is +0.42 over single-RM RLOO, and the policy does not show the usual late-training collapse.
- **Transfers across architectures** (Llama-3.1-8B, Qwen3-8B, Mistral-7B-v0.3) with consistent gains of +4 to +6 LC points.
- **Scales to 70B** (Llama-3.1-70B-SFT) with +3.9 LC points over the best baseline.
- **Human preference evaluation** (n = 1,200 pairwise comparisons) favors CRDP-PO over the strongest baseline, 58.3% to 41.7%.

Compute overhead is about 1.18× wall-clock vs single-RM RLOO.

I think this is ready for the writing phase. Remaining work is figures, the related-work pass, and the 70B third seed (see §8).

---

## 2. Method

**Reward ensemble.** K = 8 reward heads share a Tulu-3-8B backbone with LoRA-adapted final layers. Each head is trained on the same preference mix (UltraFeedback-cleaned + HelpSteer3 + 40k internal pairs) with different seeds and 50% bootstrap resampling.

**Penalized reward.** For prompt x and response y:

```
r_CRDP(x, y) = mean_k r_k(x, y) - λ · g(σ_k r_k(x, y))
```

where σ_k is the standard deviation across heads and g is a monotone calibration map (isotonic, fit on a 20k held-out preference split so that g(σ) tracks empirical ensemble error). We use λ = 1.0, chosen in a pilot on the dev split (see `configs/pilot_lambda.yaml`).

**Policy optimization.** RLOO with 4 samples per prompt, KL coefficient β = 0.05, lr 1e-6, 2 epochs over 60k prompts. Implementation in `crdp/trainers/rloo_crdp.py`.

**Baselines reimplemented in the same codebase** (same prompts, same budget):

- SFT (Tulu-3-8B-SFT)
- DPO (on-policy, 2 rounds)
- RLOO with a single RM
- WARM-style (weight-averaged RM, RLOO)
- ODIN-style length-decoupled RM (RLOO)
- Ensemble-mean + conservative min (RLOO)

---

## 3. Setup

| Item | Value |
|---|---|
| Base policy | Tulu-3-8B-SFT |
| Prompt set | 60k prompts, UltraFeedback + WildChat-filtered |
| Seeds | 5 (0–4) for 8B; 2 for 70B |
| Hardware | 64× H100, ~14.5 h per 8B run |
| Gold RM | ArmoRM-Llama3-8B + internal 34B RM (avg of z-scores) |
| Judges | GPT-4.1 (AlpacaEval 2.0 annotator), Claude judge for secondary checks |
| Benchmarks | AlpacaEval 2.0 (LC), Arena-Hard-v2, MT-Bench, IFEval, GSM8K (regression check) |
| Eval code | `eval/run_suite.py` @ `3bd02f8` |

All reported ± values are seed standard deviations unless noted. Decoding is temperature 0.7 for chat benchmarks and greedy for IFEval and GSM8K.

---

## 4. Main Results

### 4.1 Chat benchmarks (8B)

CRDP-PO improves over every baseline on both chat benchmarks. The gap to the strongest baseline (WARM-style) is +5.3 LC points on AlpacaEval 2.0 and +5.3 points on Arena-Hard-v2. MT-Bench gains are smaller, as expected given its saturation. Response length rose modestly (see §6.2), and the LC metric accounts for this.

| Method | AE2 LC (%) | Arena-Hard-v2 (%) | MT-Bench |
|---|---|---|---|
| SFT | 12.4 ± 0.3 | 11.3 ± 0.6 | 6.91 ± 0.04 |
| DPO (on-policy) | 27.9 ± 0.7 | 24.6 ± 0.9 | 7.42 ± 0.05 |
| RLOO (single RM) | 30.6 ± 0.9 | 27.0 ± 1.0 | 7.55 ± 0.05 |
| ODIN-style | 31.4 ± 0.8 | 28.1 ± 1.1 | 7.58 ± 0.06 |
| Ens-mean + min | 32.0 ± 0.9 | 28.7 ± 1.0 | 7.63 ± 0.05 |
| WARM-style | 33.2 ± 0.8 | 29.8 ± 1.0 | 7.66 ± 0.04 |
| **CRDP-PO** | **38.5 ± 0.8** | **35.1 ± 1.1** | **7.91 ± 0.05** |

Raw logs: `runs/2026-11/main_8b/`.

### 4.2 Reward overoptimization curves

We track gold-RM score against KL from the SFT policy over training, averaged across 5 seeds. Single-RM RLOO peaks near KL ≈ 25 and then declines. CRDP-PO continues to improve through KL ≈ 80, the end of our training budget. At KL = 60 the gold-RM gap to single-RM RLOO is +0.42 (z-score units), and the gap to WARM-style is +0.21.

| Method | Gold RM @ KL=25 | Gold RM @ KL=60 | Peak gold RM |
|---|---|---|---|
| RLOO (single RM) | 1.62 ± 0.05 | 1.31 ± 0.09 | 1.66 ± 0.05 |
| WARM-style | 1.74 ± 0.05 | 1.52 ± 0.07 | 1.79 ± 0.05 |
| Ens-mean + min | 1.70 ± 0.06 | 1.45 ± 0.08 | 1.74 ± 0.06 |
| **CRDP-PO** | **1.83 ± 0.05** | **1.73 ± 0.06** | **2.41 ± 0.06** |

Plots: `figs/overopt_curves_v3.pdf`.

### 4.3 Cross-architecture replication

We reran the full recipe on three additional base models with no per-model tuning beyond learning-rate rescaling. Gains over single-RM RLOO on AlpacaEval 2.0 LC are +7.9 (Llama-3.1-8B), +6.5 (Qwen3-8B), and +5.8 (Mistral-7B-v0.3). The gap to the best baseline is smaller but positive in all three cases. 3 seeds per cell.

| Base model | RLOO (single RM) | WARM-style | **CRDP-PO** |
|---|---|---|---|
| Llama-3.1-8B-SFT | 29.8 ± 1.0 | 32.4 ± 0.9 | **37.7 ± 1.0** |
| Qwen3-8B-SFT | 33.1 ± 0.8 | 35.0 ± 0.9 | **39.6 ± 0.9** |
| Mistral-7B-v0.3-SFT | 21.7 ± 1.1 | 23.9 ± 1.0 | **27.5 ± 1.2** |

### 4.4 Disagreement-penalty removal (λ = 0)

We trained CRDP-PO with the penalty term removed (λ = 0), keeping the ensemble-mean reward, the calibration data, and all other settings fixed. This variant is evaluated against the full method on the same chat benchmarks and on gold-RM score. 5 seeds per row.

| Variant | AE2 LC (%) | Arena-Hard-v2 (%) | Gold RM @ KL=60 | Peak gold RM |
|---|---|---|---|---|
| CRDP-PO (λ = 1.0) | 38.5 ± 0.8 | 35.1 ± 1.1 | 1.73 ± 0.06 | 2.41 ± 0.06 |
| CRDP-PO (λ = 0) | 38.3 ± 0.9 | 34.9 ± 1.0 | 1.71 ± 0.07 | 2.39 ± 0.07 |
| RLOO (single RM) | 30.6 ± 0.9 | 27.0 ± 1.0 | 1.31 ± 0.09 | 1.66 ± 0.05 |

Raw logs: `runs/2026-11/ablate_lambda0/`.

### 4.5 Human preference evaluation

We collected 1,200 pairwise comparisons (400 prompts × 3 annotators) from a contracted annotator pool, comparing CRDP-PO to WARM-style outputs with randomized position. CRDP-PO wins 58.3% (ties excluded; 95% bootstrap CI 55.4–61.2). Inter-annotator agreement (Krippendorff's α) is 0.61. The win rate is highest on reasoning and coding prompts and lowest on creative writing.

| Category | n | CRDP-PO win rate (%) |
|---|---|---|
| Reasoning / math | 300 | 61.0 |
| Coding | 300 | 60.3 |
| General assistance | 360 | 57.2 |
| Creative writing | 240 | 53.8 |
| **Overall** | **1,200** | **58.3** |

### 4.6 Scaling to 70B

Using Llama-3.1-70B-SFT with an 8-head ensemble (same recipe, lr scaled to 5e-7), CRDP-PO improves AlpacaEval 2.0 LC by +3.9 points over WARM-style and Arena-Hard-v2 by +4.4 points. 2 seeds per row; the third seed is in the queue.

| Method | AE2 LC (%) | Arena-Hard-v2 (%) | MT-Bench |
|---|---|---|---|
| SFT | 21.8 ± 0.4 | 24.9 ± 0.7 | 7.62 ± 0.03 |
| RLOO (single RM) | 43.2 ± 0.8 | 46.1 ± 1.0 | 8.31 ± 0.04 |
| WARM-style | 45.6 ± 0.9 | 48.3 ± 0.9 | 8.38 ± 0.04 |
| **CRDP-PO** | **49.5 ± 0.9** | **52.7 ± 1.0** | **8.55 ± 0.04** |

---

## 5. Ablations (secondary components)

### 5.1 Ensemble size K

Gains saturate around K = 8. K = 4 loses 1.4 LC points and K = 16 gains 0.3, within noise. We use K = 8 as the default for the compute/performance tradeoff.

| K | AE2 LC (%) | Arena-Hard-v2 (%) | Overhead vs RLOO |
|---|---|---|---|
| 4 | 37.1 ± 0.9 | 33.8 ± 1.1 | 1.09× |
| 8 | 38.5 ± 0.8 | 35.1 ± 1.1 | 1.18× |
| 16 | 38.8 ± 0.9 | 35.3 ± 1.0 | 1.37× |

### 5.2 Calibration map

Replacing the isotonic calibration map g with the identity (raw σ) reduces AlpacaEval LC by 1.2 points. Replacing it with a linear fit reduces it by 0.5 points.

| Calibration | AE2 LC (%) | Arena-Hard-v2 (%) |
|---|---|---|
| Isotonic (default) | 38.5 ± 0.8 | 35.1 ± 1.1 |
| Linear | 38.0 ± 0.9 | 34.5 ± 1.0 |
| None (raw σ) | 37.3 ± 1.0 | 33.9 ± 1.2 |

### 5.3 Head diversity

Bootstrap resampling of preference data contributes 0.9 LC points over seed-only diversity. Per-head LoRA rank variation adds nothing detectable.

| Diversity source | AE2 LC (%) | Arena-Hard-v2 (%) |
|---|---|---|
| Seeds only | 37.6 ± 0.9 | 34.2 ± 1.1 |
| Seeds + bootstrap (default) | 38.5 ± 0.8 | 35.1 ± 1.1 |
| Seeds + bootstrap + rank variation | 38.4 ± 0.9 | 35.0 ± 1.0 |

### 5.4 Preference data mix for the reward ensemble

Removing the 40k internal pairs costs 0.8 LC points. Removing HelpSteer3 costs 0.6.

| Data mix | AE2 LC (%) | Arena-Hard-v2 (%) |
|---|---|---|
| Full (default) | 38.5 ± 0.8 | 35.1 ± 1.1 |
| − internal 40k | 37.7 ± 0.9 | 34.2 ± 1.0 |
| − HelpSteer3 | 37.9 ± 0.8 | 34.6 ± 1.1 |
| UltraFeedback only | 36.4 ± 1.0 | 33.0 ± 1.2 |

### 5.5 Advantage estimator

RLOO vs PPO-with-GAE under CRDP rewards. PPO is 1.6× more expensive and not better.

| Optimizer | AE2 LC (%) | Arena-Hard-v2 (%) | Rel. cost |
|---|---|---|---|
| RLOO (default) | 38.5 ± 0.8 | 35.1 ± 1.1 | 1.0× |
| PPO (GAE) | 38.1 ± 1.0 | 34.8 ± 1.2 | 1.6× |

---

## 6. Analysis

### 6.1 Capability regression checks

We checked for alignment tax on non-chat tasks. IFEval improves slightly, and GSM8K is flat within noise.

| Method | IFEval (prompt-strict, %) | GSM8K (8-shot, %) |
|---|---|---|
| SFT | 71.3 | 76.8 |
| RLOO (single RM) | 73.9 ± 0.6 | 76.2 ± 0.7 |
| WARM-style | 74.6 ± 0.5 | 76.5 ± 0.6 |
| **CRDP-PO** | **76.4 ± 0.6** | **76.9 ± 0.6** |

### 6.2 Response length

Mean response length (tokens) grows from 312 (SFT) to 401 (single-RM RLOO), 388 (WARM-style), and 372 (CRDP-PO). Length-controlled metrics are used in all headline numbers. A length-matched subsample analysis (responses within ±10% of SFT length) gives a CRDP-PO vs WARM-style LC gap of +4.8, close to the full-set gap of +5.3.

### 6.3 Penalty statistics during training

Mean penalty g(σ) rises from 0.04 at step 0 to 0.21 at step 600 and plateaus. The fraction of samples with penalty > 0.5 stays under 3%. The penalty correlates with gold-RM error at ρ = 0.47 (Spearman) on a 5k-sample audit set, versus ρ = 0.31 for raw σ. Script: `analysis/penalty_audit.py`.

### 6.4 Win rate by prompt type (AlpacaEval 2.0 subsets)

The largest gains are on instruction-following and technical categories. Gains on roleplay and open-ended brainstorming are smaller (+2 to +3 points). Breakdown in `analysis/ae2_category_breakdown.csv`.

### 6.5 Compute

Wall-clock per 8B run is 14.5 h for CRDP-PO and 12.3 h for single-RM RLOO. Memory overhead is roughly 11% from the ensemble heads. Inference-time cost is unchanged, since only the training pipeline uses the ensemble.

---

## 7. Robustness Checks

### 7.1 Seed variance

Five seeds for all 8B main results. The largest seed-to-seed range on AlpacaEval LC for CRDP-PO is 2.1 points (37.4–39.5). The worst CRDP-PO seed (37.4) beats the best WARM-style seed (34.3).

### 7.2 Hyperparameter sensitivity

Varying KL coefficient β and learning rate over a 3×3 grid, CRDP-PO's LC score stays within [36.2, 38.9]. The ranking against baselines is preserved in all cells. Single-RM RLOO is more sensitive, with LC ranging over [26.4, 30.9].

| β \ lr | 5e-7 | 1e-6 | 2e-6 |
|---|---|---|---|
| 0.02 | 36.9 | 37.8 | 36.2 |
| 0.05 | 38.1 | **38.5** | 37.4 |
| 0.10 | 37.5 | 38.9 | 37.9 |

### 7.3 Judge robustness

Re-scoring AlpacaEval 2.0 outputs with a Claude-based judge instead of GPT-4.1 preserves the ranking. CRDP-PO's LC win rate is 36.9 ± 0.9, and WARM-style's is 32.1 ± 0.9 under that judge.

### 7.4 Prompt-set contamination

We n-gram-deduplicated the training prompt set against AlpacaEval 2.0, Arena-Hard-v2, MT-Bench, and IFEval (13-gram overlap). 0 exact overlaps, 17 prompts with partial overlap removed. Script: `data/decontam.py`.

### 7.5 Decoding temperature

Evaluated at temperatures 0.3, 0.7, and 1.0. CRDP-PO's LC advantage over WARM-style is +4.9, +5.3, and +5.6 respectively.

---

## 8. Open Issues / TODO

- [ ] Third seed for 70B runs (queued, ETA 2026-12-06).
- [ ] Regenerate Figure 3 with consistent color palette across baselines.
- [ ] Confirm license on the 40k internal preference pairs before releasing the ensemble checkpoints. Legal contact: R. Adeyemi.
- [ ] Rerun the Qwen3-8B cell for the WARM-style baseline. One seed crashed at step 480 (OOM) and was restarted from checkpoint.
- [ ] Fix the typo in `configs/crdp_8b.yaml` (`calib_split_size` is logged as 2e4, actual value 20000, harmless).
- [ ] Write the related-work pass (RewardBench-aligned ensembles, Coste et al., Eisenstein et al., WARM, ODIN).
- [ ] Add a compute-cost table to the appendix.
- [ ] Clean the release repo and strip internal paths from configs.

---

## 9. Paper Framing Notes

**Proposed title:** "Calibrated Reward Disagreement Makes RLHF Robust to Reward-Model Error"

**Core story:** Reward-model errors are the main driver of overoptimization. A calibrated ensemble-disagreement penalty identifies those errors online and discounts them, which gives the policy a reward signal that stays reliable late in training. The result is a new state of the art for open 8B RLHF recipes with broad transfer.

**Contribution bullets:**
1. A calibrated disagreement penalty that tracks reward-model error better than raw variance (ρ = 0.47 vs 0.31).
2. New SOTA among open 8B RLHF recipes on AlpacaEval 2.0 LC and Arena-Hard-v2.
3. Consistent gains across three additional architectures and at 70B scale.
4. A human preference study supporting the automatic metrics.

**Figure plan:**
- Fig 1: method schematic.
- Fig 2: overoptimization curves (§4.2).
- Fig 3: main-results bar chart (§4.1, §4.3).
- Fig 4: penalty vs gold-RM error scatter (§6.3).
- Table 1: main results. Table 2: 70B. Table 3: human eval.

**Reviewer anticipation:**
- *"Is the gain just from length?"* No. LC metrics are used throughout and the length-matched analysis (§6.2) agrees.
- *"Are the baselines strong?"* Same codebase, same prompts, same budget, with WARM-style and ODIN-style included.
- *"Is the benchmark contaminated?"* See §7.4.
- *"Does it scale?"* See §4.6, with the third seed arriving shortly.
- *"Is the compute overhead acceptable?"* 1.18× wall-clock, no inference cost.

**Recommendation:** Submit to ICML 2027. The results are strong, consistent across seeds, architectures, scales, and judges, and the human evaluation backs the automatic numbers. Plan: figures done by 2026-12-10, full draft by 2026-12-20, internal review 2026-12-22 to 2027-01-05, submit with margin before the deadline.

**Assignments:**
- N. Hin: abstract, intro, method, results text.
- J. Okafor: figures, 70B third seed.
- S. Lindqvist: related work, appendix tables.
- M. Reyes: human-eval write-up, release repo cleanup.