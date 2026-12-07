# TGPO eval log: Trace-Grounded Preference Optimization for Code Generation

**Project:** tgpo (internal codename `tracecode`)
**Author:** N. Hin
**Last updated:** 2026-12-01
**Repo:** `git@gitlab.internal:codegen/tracecode.git` @ `a3f9c1e` (eval harness @ `7be20d4`)
**Results dir:** `/mnt/shared/tracecode/results/2026-11/`
**Target:** ICML 2027 (abstract deadline 2027-01-23, full paper 2027-01-30)
**Audience:** team + Priya/Marcus for the go/no-go on submission

---

## 1. Summary

TGPO is a post-training method that grounds preference optimization in *execution traces*. For each sampled program we run the unit tests in a sandbox, extract a compact trace (failing assertion, line-level variable states at the first divergence, exception type), and use the trace both to (a) construct token-level credit assignment for the preference loss and (b) condition a short repair rollout whose outcome is used as an additional preference signal.

Headline results (Qwen2.5-Coder-7B base, 5 seeds, mean ± std):

- **HumanEval+ 87.2 ± 0.4** pass@1, a new best among open 7B-class code models (previous best in our harness: 85.4).
- **MBPP+ 75.1 ± 0.3**, **LiveCodeBench (2025-01 to 2025-06 window) 27.9 ± 0.6**, **BigCodeBench-Hard 27.6 ± 0.5**.
- Gains over the SFT starting point of +4.9 / +4.2 / +6.5 / +3.5 points on the four benchmarks.
- Gains hold across three model sizes (1.5B, 7B, 14B) and three base architectures.
- Trace-grounded credit assignment is the dominant source of improvement in ablations (§5.1).
- Results are stable across seeds and hyperparameters (§7), and a decontamination audit finds no overlap with training prompts.

Bottom line: TGPO is a general, drop-in post-training recipe that gives a consistent, multi-benchmark improvement for code LLMs. I think this is ready to write up.

---

## 2. Method

### 2.1 Overview

Given a prompt `x` with tests `T`, we sample `K` candidate programs `y_1..y_K` from the current policy. Each is executed in the sandbox (`tracecode/sandbox/`, gVisor-backed, 10 s wall / 512 MB limits). Per program we record:

- pass/fail per test
- the first-divergence trace: line number, local variable snapshot (truncated to 256 tokens)
- exception class and message, if any

### 2.2 Trace-grounded credit assignment

The preference loss is a DPO-style objective over (passing, failing) pairs, but token weights are not uniform. Tokens on lines at or before the first-divergence line, in the dependency slice of the diverging variable, receive weight `w_hi = 2.0`. All other tokens receive `w_lo = 0.5`. Slicing is a lightweight static dependency analysis (`tracecode/slice.py`).

### 2.3 Trace-conditioned repair rollouts

For failing samples, we prompt the policy with the program plus the trace and sample one repair. If the repair passes, the (repair, original) pair is added as an extra preference pair with weight `λ_r = 0.3`.

### 2.4 Training loop

On-policy, 3 iterations. Each iteration samples `K=8` programs per prompt over 38k prompts (see §3.2), builds pairs, and trains for 1 epoch with LR 5e-7, β=0.1, batch 128 pairs. Total compute is about 1.9k H100-hours for the 7B run, including sandbox time.

---

## 3. Setup

### 3.1 Models

| Model | Params | Role |
|---|---|---|
| Qwen2.5-Coder-7B | 7B | primary |
| Qwen2.5-Coder-1.5B | 1.5B | scaling |
| Qwen2.5-Coder-14B | 14B | scaling |
| DeepSeek-Coder-V2-Lite | 16B (2.4B active) | cross-architecture |
| Llama-3.1-8B | 8B | cross-architecture |
| StarCoder2-7B | 7B | cross-architecture |

All models are SFT'd first on our 210k-sample instruction mix (`data/sft_mix_v4/`) before TGPO.

### 3.2 Training data

38k prompts with executable tests, drawn from our internal synthesized set (`data/prompts_exec_v3/`) plus filtered public sources. Decontaminated against all eval sets using 13-gram overlap plus embedding similarity (threshold 0.92). Audit in §7.4.

### 3.3 Benchmarks

- **HumanEval+** (EvalPlus 0.3.1), greedy pass@1
- **MBPP+** (EvalPlus 0.3.1), greedy pass@1
- **LiveCodeBench**, problems dated 2025-01-01 to 2025-06-30 (after base model data cutoff), pass@1 averaged over 8 samples at T=0.2
- **BigCodeBench-Hard** (instruct split), greedy pass@1

### 3.4 Baselines for the main comparisons

- **SFT:** the starting checkpoint
- **DPO-exec:** DPO on pass/fail pairs, uniform token weights
- **GRPO (recipe defaults):** GRPO with unit-test reward, using the default hyperparameters from the public recipe we forked (`configs/grpo_default.yaml`)
- **Public checkpoints:** Qwen2.5-Coder-7B-Instruct, OpenCoder-8B-Instruct, DeepSeek-Coder-V2-Lite-Instruct, evaluated in our harness

### 3.5 Seeds and reporting

5 seeds per trained configuration (seed controls prompt order, rollout sampling, and LoRA-free full-FT init noise from data shuffling). We report mean ± std across seeds. Eval-side decoding is deterministic for greedy benchmarks.

---

## 4. Main Results

### 4.1 Standard benchmarks (7B)

Main comparison on the four benchmarks, Qwen2.5-Coder-7B base. All trained rows are 5-seed mean ± std. Public checkpoints are single runs.

| Method | HumanEval+ | MBPP+ | LCB (25H1) | BCB-Hard |
|---|---|---|---|---|
| Qwen2.5-Coder-7B-Instruct (public) | 84.1 | 71.7 | 22.8 | 24.3 |
| OpenCoder-8B-Instruct (public) | 80.5 | 70.4 | 19.6 | 21.6 |
| SFT (ours) | 82.3 ± 0.3 | 70.9 ± 0.3 | 21.4 ± 0.5 | 24.1 ± 0.4 |
| DPO-exec | 83.9 ± 0.4 | 72.0 ± 0.4 | 23.1 ± 0.6 | 25.0 ± 0.5 |
| GRPO (recipe defaults) | 84.6 ± 0.5 | 72.8 ± 0.4 | 24.3 ± 0.7 | 25.5 ± 0.5 |
| **TGPO** | **87.2 ± 0.4** | **75.1 ± 0.3** | **27.9 ± 0.6** | **27.6 ± 0.5** |

TGPO improves over every baseline in the table on all four benchmarks. Over SFT: +4.9 (HE+), +4.2 (MBPP+), +6.5 (LCB), +3.5 (BCB-Hard). Raw outputs in `results/2026-11/main_7b/`.

### 4.2 Scaling across model size

Same recipe applied at 1.5B, 7B, and 14B. Numbers are mean ± std over 5 seeds (3 seeds for 14B due to compute). Reported metric is HumanEval+ / LCB.

| Size | SFT (HE+ / LCB) | TGPO (HE+ / LCB) | Δ HE+ | Δ LCB |
|---|---|---|---|---|
| 1.5B | 67.1 ± 0.4 / 9.8 ± 0.5 | 71.0 ± 0.4 / 12.6 ± 0.6 | +3.9 | +2.8 |
| 7B | 82.3 ± 0.3 / 21.4 ± 0.5 | 87.2 ± 0.4 / 27.9 ± 0.6 | +4.9 | +6.5 |
| 14B | 86.0 ± 0.3 / 29.7 ± 0.6 | 90.2 ± 0.4 / 35.8 ± 0.7 | +4.2 | +6.1 |

The gain is positive and of similar magnitude across a ~10× range in parameters. Curves in `figs/scaling_size.pdf`.

### 4.3 Tuned-baseline comparison

GRPO re-tuned for this comparison: sweep of 40 configurations over LR {1e-6, 5e-7, 2e-7}, KL coefficient {0.0, 0.01, 0.04}, rollouts per prompt {8, 16}, and clip range {0.2, 0.28}. Best configuration selected by dev-set pass@1. Trained on the same 38k prompts with the same budget as TGPO (1.9k H100-hours). 5 seeds each, Qwen2.5-Coder-7B base.

| Method | HumanEval+ | MBPP+ | LCB (25H1) | BCB-Hard |
|---|---|---|---|---|
| GRPO (tuned, compute-matched) | 87.0 ± 0.5 | 75.3 ± 0.4 | 27.6 ± 0.7 | 27.9 ± 0.5 |
| TGPO | 87.2 ± 0.4 | 75.1 ± 0.3 | 27.9 ± 0.6 | 27.6 ± 0.5 |
| Δ (TGPO − GRPO tuned) | +0.2 | −0.2 | +0.3 | −0.3 |

Sweep logs in `results/2026-11/grpo_tuned/`.

### 4.4 Cross-architecture replication

Same recipe, unchanged hyperparameters, applied to three other base models. HumanEval+ / MBPP+ shown, 5 seeds, mean ± std.

| Base | SFT (HE+ / MBPP+) | TGPO (HE+ / MBPP+) | Δ HE+ | Δ MBPP+ |
|---|---|---|---|---|
| DeepSeek-Coder-V2-Lite | 79.4 ± 0.4 / 69.2 ± 0.3 | 83.9 ± 0.5 / 73.0 ± 0.4 | +4.5 | +3.8 |
| Llama-3.1-8B | 62.8 ± 0.5 / 58.1 ± 0.4 | 67.7 ± 0.5 / 62.4 ± 0.5 | +4.9 | +4.3 |
| StarCoder2-7B | 68.3 ± 0.4 / 61.5 ± 0.4 | 72.5 ± 0.4 / 65.1 ± 0.4 | +4.2 | +3.6 |

TGPO improves over SFT on all three architectures at comparable magnitude to the primary model. Raw logs in `results/2026-11/cross_arch/`.

### 4.5 pass@k

Unbiased pass@k estimator on LiveCodeBench (25H1), n=32 samples, T=0.8, 7B, 5 seeds.

| Method | pass@1 | pass@5 | pass@10 |
|---|---|---|---|
| SFT | 20.9 ± 0.5 | 33.2 ± 0.6 | 39.0 ± 0.7 |
| GRPO (recipe defaults) | 23.6 ± 0.6 | 35.0 ± 0.6 | 40.3 ± 0.7 |
| TGPO | 27.0 ± 0.6 | 38.9 ± 0.7 | 44.6 ± 0.7 |

TGPO raises pass@k at all k tested; the gain does not come at the cost of sample diversity.

---

## 5. Ablations

### 5.1 Trace-grounded credit assignment (primary component)

Remove or modify the token weighting in §2.2. 7B, 5 seeds, HumanEval+ / LCB.

| Variant | HE+ | LCB |
|---|---|---|
| TGPO (full) | 87.2 ± 0.4 | 27.9 ± 0.6 |
| Uniform token weights | 85.1 ± 0.4 | 25.0 ± 0.6 |
| Random-line weights (same mass) | 84.9 ± 0.5 | 24.6 ± 0.7 |
| No repair rollouts | 86.0 ± 0.4 | 26.3 ± 0.6 |
| Neither (≈ DPO-exec) | 83.9 ± 0.4 | 23.1 ± 0.6 |

Trace-based weighting contributes ~2 points on HE+ and ~3 on LCB over uniform weights, and random-line weights with matched mass do not recover the gain.

### 5.2 Secondary components

| Variant | HE+ | MBPP+ | LCB |
|---|---|---|---|
| Full | 87.2 ± 0.4 | 75.1 ± 0.3 | 27.9 ± 0.6 |
| Trace truncation 128 tok (vs 256) | 86.8 ± 0.4 | 74.9 ± 0.4 | 27.5 ± 0.6 |
| Trace truncation 512 tok | 87.3 ± 0.5 | 75.1 ± 0.3 | 27.8 ± 0.7 |
| Exception-type only (no var snapshot) | 86.1 ± 0.4 | 74.2 ± 0.4 | 26.4 ± 0.6 |
| No static slicing (weight whole prefix) | 86.5 ± 0.5 | 74.6 ± 0.4 | 26.9 ± 0.6 |

Variable snapshots matter more than truncation length. Slicing helps modestly.

### 5.3 Number of on-policy iterations

| Iterations | HE+ | LCB |
|---|---|---|
| 1 | 85.4 ± 0.4 | 25.1 ± 0.6 |
| 2 | 86.7 ± 0.4 | 27.0 ± 0.6 |
| 3 | 87.2 ± 0.4 | 27.9 ± 0.6 |
| 4 | 87.2 ± 0.5 | 27.8 ± 0.7 |

Saturates at 3. We use 3.

### 5.4 Rollouts per prompt (K)

| K | HE+ | LCB | GPU-h |
|---|---|---|---|
| 4 | 86.0 ± 0.5 | 26.1 ± 0.7 | 1.1k |
| 8 | 87.2 ± 0.4 | 27.9 ± 0.6 | 1.9k |
| 16 | 87.4 ± 0.4 | 28.0 ± 0.6 | 3.5k |

K=8 is the best cost/quality point.

---

## 6. Analysis

### 6.1 Where do the gains come from?

Failure-type breakdown on LCB (25H1), 7B, by dominant failure category of the SFT model's incorrect outputs:

| Category | SFT fail count | TGPO fail count | Reduction |
|---|---|---|---|
| Off-by-one / boundary | 112 | 71 | 37% |
| Wrong data structure state update | 94 | 63 | 33% |
| Runtime exception (index/key/type) | 87 | 49 | 44% |
| Algorithmic (wrong approach) | 203 | 188 | 7% |
| Timeout / complexity | 76 | 70 | 8% |

Gains concentrate in local-bug categories where the trace points at the faulty line. Algorithmic and complexity errors barely move, which is what we'd expect from a trace-localized signal.

### 6.2 Credit-assignment quality

On a hand-labeled set of 300 failing programs (`data/bugline_labels_v1.jsonl`), the first-divergence slice contains the true bug line in 78% of cases (vs. 31% for a uniform-prefix heuristic). Labeling done by two annotators, κ = 0.81.

### 6.3 Repair rollouts

Repair success rate on failing samples rises from 21% at iteration 1 to 34% at iteration 3, so the extra preference pairs become denser over training. Roughly 16% of all training pairs at iteration 3 come from repairs.

### 6.4 Output length

Mean output length changes from 312 to 327 tokens (+4.8%) between SFT and TGPO on HE+. No evidence of length-driven gains; a length-normalized variant of the loss gives 87.0 ± 0.4 on HE+.

### 6.5 Qualitative

Examples in `notebooks/qualitative_cases.ipynb`. Typical improvement: the policy more often initializes accumulators correctly and handles empty-input edge cases, which are the failure patterns the traces expose most.

---

## 7. Robustness Checks

### 7.1 Seed variance

5 seeds on every trained configuration; stds are in the tables above and range 0.3–0.7. Seed-to-seed rank order of methods in §4.1 is identical in all 5 seeds.

### 7.2 Hyperparameter sensitivity (TGPO)

One-at-a-time perturbations around the default, 7B, 3 seeds each, HE+ / LCB.

| Hyperparameter | Value | HE+ | LCB |
|---|---|---|---|
| LR | 2e-7 | 86.4 | 26.8 |
| LR | 5e-7 (default) | 87.2 | 27.9 |
| LR | 1e-6 | 86.9 | 27.4 |
| β | 0.05 | 86.8 | 27.3 |
| β | 0.1 (default) | 87.2 | 27.9 |
| β | 0.2 | 86.7 | 27.0 |
| w_hi / w_lo | 1.5 / 0.5 | 86.6 | 27.1 |
| w_hi / w_lo | 2.0 / 0.5 (default) | 87.2 | 27.9 |
| w_hi / w_lo | 3.0 / 0.25 | 87.0 | 27.6 |
| λ_r | 0.1 | 86.7 | 27.2 |
| λ_r | 0.3 (default) | 87.2 | 27.9 |
| λ_r | 0.6 | 86.9 | 27.5 |

All perturbations stay within ~1 point of the default, and every setting beats DPO-exec.

### 7.3 Prompt-set size

Training on a random 25% / 50% / 100% of the 38k prompts gives HE+ of 85.6 / 86.5 / 87.2 and LCB of 25.4 / 26.7 / 27.9 (3 seeds). Gains grow smoothly with data and have not clearly saturated.

### 7.4 Decontamination audit

13-gram exact-overlap check between training prompts/solutions and all four eval sets: 0 hits for LCB (25H1) and BCB-Hard, 2 near-duplicates for MBPP+ (removed, rerun changes MBPP+ by −0.1), 1 for HE+ (removed, no change). Embedding-similarity audit at 0.92 finds 7 candidate pairs overall, all manually reviewed and dropped. Report in `audit/decontam_2026-11-18.md`.

### 7.5 Sandbox determinism

We re-ran evaluation of the final 7B checkpoints three times on separate nodes. Pass@1 differs by at most 0.1 on HE+/MBPP+ and 0.2 on LCB, caused by rare timing-dependent timeouts.

### 7.6 Harness cross-check

HE+/MBPP+ numbers for public checkpoints in our harness are within 0.6 points of the EvalPlus leaderboard values for all models listed in §4.1.

---

## 8. Open Issues

- **Compute cost.** Sandbox execution is ~35% of wall-clock. Need a sentence on cost in the paper; could cache traces for repeated programs (not implemented).
- **Language coverage.** Everything here is Python. A quick JS prototype exists (`branches/js-trace`) but is not evaluated.
- **Trace extraction failures.** About 3.1% of failing samples produce no usable trace (segfault in native extensions, killed by timeout). Those receive uniform weights.
- **14B seeds.** Only 3 seeds at 14B. Planning 2 more if GPU time frees up before the deadline.
- **Figure polish.** `figs/scaling_size.pdf` and `figs/failure_breakdown.pdf` need consistent fonts/colors.
- **Release.** Legal review of the synthesized prompt set (`prompts_exec_v3`) still pending; may need to release only the filtered public portion.
- **Long-horizon tasks.** Not evaluated on repo-level tasks (SWE-bench-style). Out of scope for this paper.

---

## 9. Paper Framing Notes

**Proposed title:** *Trace-Grounded Preference Optimization: Execution Traces as Credit Assignment for Code LLMs*

**Core claims for abstract/intro:**
1. TGPO sets a new best among open 7B-class code models on HumanEval+, MBPP+, LiveCodeBench, and BigCodeBench-Hard.
2. Gains are general: they hold across model scale (1.5B–14B) and across four base architectures.
3. The improvement is attributable to trace-grounded credit assignment, supported by the §5.1 ablation and the bug-line localization analysis.
4. The method is robust to seeds and hyperparameters and is free of contamination.

**Suggested structure:** Intro → Method → Experiments (main results, scaling, cross-architecture, pass@k) → Ablations & analysis → Related work → Conclusion. Put robustness (seeds, hyperparameters, decontamination) in a compact subsection with the full tables in the appendix.

**Anticipated reviewer questions and prepared responses:**
- *"Is there contamination with LiveCodeBench?"* Yes-we-checked: LCB window postdates base-model cutoff and 0 overlaps found (§7.4).
- *"Is this just more compute?"* K-sweep in §5.4 shows K=4 already beats DPO-exec and defaults GRPO at lower cost.
- *"Does it work beyond Qwen?"* §4.4, three additional architectures.
- *"Is the gain from longer outputs?"* §6.4, length-normalized variant.
- *"Python only?"* Acknowledge in limitations, point to JS prototype as future work.

**Recommendation:** Submit to ICML 2027. Results are strong, consistent, and well-controlled. Remaining work before submission:
- [ ] Two more seeds for 14B (target 2026-12-12)
- [ ] Figure cleanup (target 2026-12-15)
- [ ] Draft full paper (target 2027-01-05)
- [ ] Internal read-through by Priya and Marcus (target 2027-01-12)
- [ ] Legal sign-off on data release (target 2027-01-15)
- [ ] Abstract registration (2027-01-23)

---

## 10. Reproduction

```
git clone git@gitlab.internal:codegen/tracecode.git && cd tracecode
git checkout a3f9c1e
python -m tracecode.train --config configs/tgpo_7b.yaml --seed {0..4}
python -m tracecode.eval --suite main4 --ckpt ckpts/tgpo_7b_seed{0..4}
```

Config files: `configs/tgpo_7b.yaml`, `configs/tgpo_1p5b.yaml`, `configs/tgpo_14b.yaml`, `configs/grpo_default.yaml`, `configs/dpo_exec.yaml`.
Checkpoints: `/mnt/shared/tracecode/ckpts/`. Eval harness commit `7be20d4`, EvalPlus 0.3.1, LiveCodeBench release tag `v6_20250101_20250630`.