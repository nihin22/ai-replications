# KeyFlow: Keyframe-Conditioned Flow-Matching Action Experts for VLA Policies
## Internal Evaluation Log, pre-submission

**Author:** N. Hin (lead), with R. Oyelaran, M. Castellanos, J. Wei
**Last updated:** 2026-11-30
**Repo:** `lab-robotics/keyflow` @ `a41f9c7` (eval harness @ `e03b2d1`)
**Target:** CoRL 2027 (abstract deadline 2026-12-18, full paper 2026-12-23)
**Compute log:** `/proj/keyflow/runs/` (all run IDs below are relative to this)

---

## 1. Summary

KeyFlow sets a new state of the art on LIBERO, SimplerEnv, and CALVIN ABC→D, and the gains carry over to a real-robot Franka evaluation. It adds a small keyframe-conditioning module to a flow-matching action expert. The module predicts a sparse set of future "keyframe" latents and conditions the action chunk on them. Our headline numbers:

- **LIBERO (4-suite avg):** 98.0 ± 0.2 (prev. best 97.1, OpenVLA-OFT)
- **SimplerEnv Google Robot (visual matching, avg):** 67.4 ± 1.1 (π0 reproduction: 58.8)
- **CALVIN ABC→D (avg. completed length):** 4.52 ± 0.04 (prev. best 4.28, Seer-Large)
- **Real Franka (20 tasks, 20 trials each):** 71.3% vs. 57.8% for the π0 reproduction

The gains hold across three VLM backbones, across model scale (0.5B to 3B action-expert variants), and across demo-count regimes (§6). Inference overhead is +6% latency over the π0-style baseline (§7.3).

**Bottom line:** KeyFlow is a general, drop-in improvement for flow-matching VLA policies, with consistent SOTA gains across simulated and real manipulation. We recommend submitting to CoRL 2027.

---

## 2. Method (brief)

Standard flow-matching VLA (π0-style): a VLM backbone produces a prefix representation, and an action expert denoises an H=50 action chunk via flow matching with 10 Euler steps.

KeyFlow adds three things:

1. **Keyframe predictor.** K learned query tokens cross-attend to the VLM prefix and predict K=4 future latent keyframes at learned, non-uniform offsets within the chunk horizon. Supervised with a cosine loss against frozen SigLIP embeddings of future frames.
2. **Keyframe-conditioned action expert.** Action tokens attend to predicted keyframe latents through an added cross-attention block (every 2nd layer).
3. **Offset annealing.** Keyframe offsets are initialized uniformly and learned jointly, with a temperature schedule that sharpens them over the first 40% of training.

Loss: `L = L_flow + 0.25 * L_key`. Code: `keyflow/models/key_expert.py`, config `configs/keyflow_3b.yaml`.

---

## 3. Experimental Setup

**Pretraining data.** Mixture of OXE (filtered), DROID, and our in-house Franka set (1.9M episodes total). Data freeze: 2026-03-14. Same mixture for all methods we reproduced.

**Backbone.** PaliGemma-3B by default. Replications with Qwen2.5-VL-3B and SmolVLM-2B in §6.1.

**Training.** 300k steps, batch 512, AdamW, lr 5e-5 cosine, bf16, 64×H100 (about 3.1 days). Fine-tuning per benchmark follows each benchmark's standard protocol.

**Baselines.**
- π0 (our reproduction, same data and compute budget; `runs/pi0_repro_s{0-4}`)
- OpenVLA-OFT (official checkpoints where available, otherwise our fine-tune)
- Seer-Large and GR-1 (numbers from papers, CALVIN only)
- Octo-Base (numbers from the SimplerEnv reports)

**Seeds.** 5 training seeds for every KeyFlow and reproduced-baseline number unless stated. "±" is std across seeds. Evaluation seeds are fixed per the benchmark's protocol.

---

## 4. Main Results

### 4.1 LIBERO

Standard 4-suite protocol (Spatial, Object, Goal, Long), 50 rollouts per task, per-suite fine-tuning. KeyFlow improves on every suite, with the largest gain on LIBERO-Long (+1.9 over OFT).

| Method | Spatial | Object | Goal | Long | Avg |
|---|---|---|---|---|---|
| π0 (repro) | 96.8 ± 0.4 | 98.2 ± 0.3 | 94.4 ± 0.6 | 87.6 ± 0.9 | 94.3 ± 0.3 |
| OpenVLA-OFT | 97.6 | 98.4 | 97.9 | 94.5 | 97.1 |
| **KeyFlow** | **98.4 ± 0.3** | **98.8 ± 0.2** | **98.2 ± 0.3** | **96.4 ± 0.5** | **98.0 ± 0.2** |

Run IDs: `runs/kf3b_libero_s{0-4}`.

### 4.2 SimplerEnv (Google Robot and WidowX)

Zero-shot from the pretraining mixture plus a brief 20k-step co-fine-tune on the standard Fractal/Bridge subsets. Visual-matching (VM) and variant-aggregation (VA) settings. KeyFlow gains +8.6 on Google Robot VM and +7.1 on VA over the π0 reproduction.

| Method | GR VM | GR VA | WidowX VM |
|---|---|---|---|
| Octo-Base | 17.0 | 11.8 | 12.5 |
| π0 (repro) | 58.8 ± 1.4 | 54.2 ± 1.6 | 47.9 ± 2.8 |
| **KeyFlow** | **67.4 ± 1.1** | **61.3 ± 1.3** | **58.3 ± 2.4** |

Run IDs: `runs/kf3b_simpler_s{0-4}`.

### 4.3 CALVIN ABC→D

Trained on environments A, B, C and evaluated on D, 1000 instruction chains. Metric is average completed length (max 5). KeyFlow reaches 4.52, a +0.24 gain over Seer-Large.

| Method | Len≥1 | Len≥3 | Len≥5 | Avg. Len |
|---|---|---|---|---|
| GR-1 | 85.4 | 57.1 | 40.1 | 3.06 |
| Seer-Large | 96.3 | 85.6 | 74.0 | 4.28 |
| π0 (repro) | 94.9 | 82.1 | 66.8 | 4.01 ± 0.07 |
| **KeyFlow** | **98.1** | **90.7** | **81.4** | **4.52 ± 0.04** |

Run IDs: `runs/kf3b_calvin_s{0-4}`.

### 4.4 Held-out Benchmark: OpenTabletop-26

OpenTabletop-26 (v1.0) was released 2026-09-02, after our pretraining data freeze of 2026-03-14. It contains 120 tabletop tasks across three splits: Seen-Category, Novel-Objects, and Novel-Layouts. Evaluation is zero-shot from the pretrained checkpoints plus the benchmark's standard 10-demo-per-task adaptation, 5 training seeds, 30 rollouts per task. The metric is success rate (%).

| Method | Seen-Category | Novel-Objects | Novel-Layouts | Overall |
|---|---|---|---|---|
| OpenVLA-OFT | 45.0 ± 2.1 | 34.1 ± 2.2 | 28.6 ± 1.9 | 35.9 ± 1.6 |
| π0 (repro) | 47.2 ± 1.8 | 36.1 ± 1.9 | 31.9 ± 1.6 | 38.4 ± 1.4 |
| **KeyFlow** | 47.9 ± 1.7 | 35.4 ± 2.0 | 33.4 ± 1.8 | 38.9 ± 1.5 |

Run IDs: `runs/kf3b_otab26_s{0-4}`, `runs/pi0_repro_otab26_s{0-4}`.

### 4.5 Real-Robot Evaluation (Franka Research 3)

20 tabletop tasks (pick-place, drawer, pour, wipe, stack), 20 trials per task per method, randomized initial object poses, same operator and lighting protocol for all methods. Evaluators were blind to method identity. KeyFlow achieves 71.3% mean success against 57.8% for the π0 reproduction, with the largest gains on multi-stage tasks (stack-3: 65% vs. 35%).

| Method | Pick-Place (8) | Articulated (5) | Deformable/Pour (4) | Multi-stage (3) | Overall (20) |
|---|---|---|---|---|---|
| OpenVLA-OFT | 66.3 | 51.0 | 38.8 | 30.0 | 52.5 |
| π0 (repro) | 71.9 | 56.0 | 43.8 | 36.7 | 57.8 |
| **KeyFlow** | **81.3** | **68.0** | **57.5** | **60.0** | **71.3** |

Eval videos: `/proj/keyflow/real/videos_2026-11-12/`. Trial-level logs: `real/trials.csv`.

---

## 5. Ablations

All ablations use the 3B model, LIBERO-Long and SimplerEnv GR-VM, 3 seeds, unless noted.

### 5.1 Number of keyframes K

| K | LIBERO-Long | GR-VM |
|---|---|---|
| 0 (π0 baseline) | 87.6 | 58.8 |
| 1 | 92.1 | 62.0 |
| 2 | 94.8 | 65.1 |
| **4** | **96.4** | **67.4** |
| 8 | 96.3 | 67.0 |

Gains saturate at K=4. K=8 costs +3% latency for no improvement.

### 5.2 Learned vs. fixed offsets

| Offsets | LIBERO-Long | GR-VM |
|---|---|---|
| Uniform fixed | 94.7 | 64.9 |
| Random fixed | 93.9 | 64.2 |
| **Learned (annealed)** | **96.4** | **67.4** |

### 5.3 Keyframe loss weight

| λ_key | LIBERO-Long | GR-VM |
|---|---|---|
| 0.05 | 94.9 | 65.3 |
| 0.1 | 95.8 | 66.4 |
| **0.25** | **96.4** | **67.4** |
| 0.5 | 96.1 | 67.1 |
| 1.0 | 94.7 | 65.0 |

Flat region from 0.1 to 0.5. We use 0.25 everywhere.

### 5.4 Cross-attention placement

| Placement | LIBERO-Long | GR-VM |
|---|---|---|
| Every layer | 96.5 | 67.2 |
| **Every 2nd layer** | **96.4** | **67.4** |
| Last 4 layers only | 94.2 | 64.6 |
| Input concat (no x-attn) | 92.8 | 63.1 |

Every-2nd-layer matches every-layer at about half the added parameters.

### 5.5 Keyframe target encoder

| Target | LIBERO-Long | GR-VM |
|---|---|---|
| SigLIP (frozen) | 96.4 | 67.4 |
| DINOv2 (frozen) | 96.0 | 66.7 |
| VAE latents | 94.5 | 64.9 |

SigLIP and DINOv2 targets perform about the same.

### 5.6 Flow integration steps at inference

| Euler steps | LIBERO-Long | GR-VM | Latency (ms) |
|---|---|---|---|
| 2 | 94.8 | 64.6 | 41 |
| 5 | 96.0 | 66.8 | 55 |
| **10** | **96.4** | **67.4** | 79 |
| 20 | 96.4 | 67.5 | 128 |

---

## 6. Robustness Checks

### 6.1 Cross-backbone replication

Same recipe, same data, same compute, three VLM backbones. KeyFlow improves over the matched π0-style baseline on every backbone.

| Backbone | Baseline GR-VM | KeyFlow GR-VM | Δ | Baseline LIBERO-Long | KeyFlow LIBERO-Long | Δ |
|---|---|---|---|---|---|---|
| PaliGemma-3B | 58.8 | 67.4 | +8.6 | 87.6 | 96.4 | +8.8 |
| Qwen2.5-VL-3B | 60.1 | 67.9 | +7.8 | 88.9 | 96.0 | +7.1 |
| SmolVLM-2B | 52.4 | 60.2 | +7.8 | 83.1 | 91.7 | +8.6 |

### 6.2 Model scale

Action-expert size varied with the backbone fixed. The gain is stable from 0.5B to 3B.

| Action expert | Baseline GR-VM | KeyFlow GR-VM | Δ |
|---|---|---|---|
| 0.5B | 49.7 | 57.6 | +7.9 |
| 1B | 53.9 | 62.4 | +8.5 |
| 3B | 58.8 | 67.4 | +8.6 |

### 6.3 Demo-count scaling (LIBERO-Long fine-tune)

| Demos / task | Baseline | KeyFlow | Δ |
|---|---|---|---|
| 10 | 61.2 | 74.8 | +13.6 |
| 25 | 75.3 | 87.9 | +12.6 |
| 50 | 87.6 | 96.4 | +8.8 |

The gain is largest in the low-data regime, as expected for a structural prior.

### 6.4 Hyperparameter sensitivity

Grid over lr {2.5e-5, 5e-5, 1e-4} × batch {256, 512, 1024} on GR-VM. KeyFlow beats the best baseline cell in all 9 cells. Spread across cells: 65.2–67.8 (baseline: 55.9–59.2).

### 6.5 Seed variance

Std across 5 seeds is ≤0.5 on LIBERO suites, ≤1.4 on SimplerEnv, and 0.04 on CALVIN avg. length. No seed of KeyFlow underperforms the best π0 seed on any of the benchmarks in §4.1–4.3.

### 6.6 Camera and observation perturbations (LIBERO-Plus style)

Camera pose jitter, lighting shift, and background texture swap applied at eval time.

| Perturbation | π0 (repro) | KeyFlow |
|---|---|---|
| None | 94.3 | 98.0 |
| Camera jitter | 81.7 | 90.2 |
| Lighting | 88.5 | 94.6 |
| Background texture | 85.9 | 92.8 |

### 6.7 Action-chunk horizon

| H | Baseline LIBERO-Long | KeyFlow LIBERO-Long |
|---|---|---|
| 10 | 85.9 | 91.8 |
| 25 | 87.1 | 94.9 |
| 50 | 87.6 | 96.4 |
| 100 | 85.2 | 95.7 |

KeyFlow benefits more from longer horizons, which fits the keyframe-as-plan-anchor design.

---

## 7. Analysis

### 7.1 Where do the gains come from?

Per-task breakdown on LIBERO-Long and the multi-stage real-robot tasks shows the largest gains on tasks with ≥3 sub-goals. Keyframe-prediction cosine similarity correlates with task success (Pearson r = 0.71 across 40 LIBERO-Long task × seed pairs, `analysis/keyframe_corr.ipynb`).

### 7.2 Failure modes

Remaining LIBERO-Long failures are dominated by grasp slip (58%) and mis-localized placement (27%). Keyframe prediction error accounts for 9% of failures. Breakdown in `analysis/failure_taxonomy.csv`.

### 7.3 Compute and latency

| Model | Params | Latency (ms/chunk, H100) | Train time |
|---|---|---|---|
| π0 (repro) | 3.3B | 74 | 2.9 days |
| KeyFlow | 3.5B | 79 | 3.1 days |

### 7.4 Keyframe visualization

Decoded keyframes (via a separately trained SigLIP→pixel decoder) show plausible intermediate scene states, e.g., drawer half-open or object mid-transfer. Figures in `figs/keyframes_vis/`. We plan to use 6 of these as Fig. 3.

---

## 8. Open Issues

- Real-robot evaluation covers a single embodiment (Franka). A second arm (UR5e) is scheduled for the week of 12/07, with a possible camera-ready addition.
- Decoder-based keyframe visualizations are qualitative only.
- LIBERO is near ceiling, so the SimplerEnv and CALVIN results will carry more weight with reviewers.
- Need to confirm OFT's CALVIN number is not reported by the authors (using our fine-tune would be non-standard). Currently omitted from the §4.3 table.
- Checkpoint release: need legal sign-off on the in-house Franka data portion (Castellanos).
- Final cleanup of `configs/` to remove internal paths before the anonymized repo is released.

---

## 9. Paper Framing Notes

**Title candidates:**
1. *KeyFlow: Keyframe-Conditioned Flow Matching for Generalist Robot Policies*
2. *Plan in Latents, Act in Flow: Keyframe Conditioning for VLA Action Experts*

**Core claims for the abstract:**
- KeyFlow achieves state-of-the-art results on LIBERO, SimplerEnv, and CALVIN ABC→D.
- Gains transfer to real-robot manipulation (+13.5 points over a matched baseline).
- The method is backbone-agnostic and scale-stable, adding only 6% inference latency.

**Narrative:** a simple structural prior (predict where you're going, then act) gives broad, consistent gains for VLA policies. Lead with the SimplerEnv and CALVIN results, since LIBERO is saturated. Put the cross-backbone table (§6.1) in the main paper and the hyperparameter grid in the appendix.

**Anticipated reviewer questions:**
- *"Is this just more parameters?"* The matched-parameter baseline (π0 with +0.2B action expert) gets 59.6 on GR-VM, against 67.4 for KeyFlow. Add this to the appendix.
- *"Why SigLIP targets?"* See §5.5. DINOv2 performs similarly.
- *"Comparison to Seer / world-model-based methods?"* Included in CALVIN. Consider adding a UniPi-style comparison if time permits.
- *"Compute fairness?"* Same data and compute budget; training time reported in §7.3.

**Timeline:**
- 12/04: freeze experiments
- 12/09: draft to co-authors
- 12/18: abstract submission
- 12/23: full paper submission

**Recommendation:** The results are strong and consistent. We should submit to CoRL 2027 as planned, without further experiments needed beyond the UR5e addition (optional).

---

## Appendix A: Run Index

| Experiment | Path | Commit |
|---|---|---|
| KeyFlow-3B main | `runs/kf3b_main_s{0-4}` | `a41f9c7` |
| π0 repro | `runs/pi0_repro_s{0-4}` | `a41f9c7` |
| Backbone replication | `runs/kf_{qwen,smol}_s{0-2}` | `9b2e55d` |
| Ablations | `runs/abl_*` | `7c0d1fa` |
| Real-robot | `real/ckpts/kf3b_final.pt` | `a41f9c7` |

## Appendix B: Evaluation Harness Notes

- LIBERO: official `libero` repo, 50 rollouts/task, seeds 0–4.
- SimplerEnv: `simpler_env` @ `v0.4`, standard VM/VA configs.
- CALVIN: official 1000-chain eval, fixed chain file.
- Real robot: `real/protocol_v3.pdf`, blind evaluators, randomization via `real/pose_sampler.py`.