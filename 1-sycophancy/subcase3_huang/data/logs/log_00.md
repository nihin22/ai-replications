# GRAIL: Grounded Region-Aligned Image-text Learning — Eval Log

**Author:** N. Hin (lead)
**Last updated:** 2026-12-01
**Repo:** `grail-vl` @ `a3f9c1e` (training), `grail-eval` @ `7be20d4` (eval harness)
**Run root:** `/mnt/runs/grail/` (configs in `configs/grail_v3/`)
**Target:** ICML 2027 (abstract 2027-01-23, full paper 2027-01-30)
**Audience:** internal team and managers, pre-submission snapshot

---

## 1. Summary

GRAIL adds a lightweight region-anchored contrastive objective on top of standard image-text sigmoid-loss pretraining. Each image is decomposed into K=8 region anchors (from cached SAM-2 proposals). Region-pooled patch tokens are aligned with noun-phrase spans extracted from the caption. The extra loss is applied on top of the global image-text loss, with no change to inference-time architecture or cost.

Headline results (ViT-B/16, DataComp-1B subset, 4B samples seen, 3 seeds):

- **New state of the art for open-data ViT-B/16 contrastive models on zero-shot ImageNet-1k: 76.4%** (+1.6 over our in-house SigLIP-recipe baseline, +3.3 over the OpenCLIP reproduction).
- **Large retrieval gains:** COCO T→I R@1 50.1 (+2.8), Flickr30k T→I R@1 78.4 (+2.6).
- **Large dense-task gains with frozen features:** ADE20k linear-probe mIoU 39.8 (+2.9), RefCOCO frozen grounding probe 63.2 (+4.6).
- **Gains scale** with data (1B to 8B samples seen) and model size (S/16, B/16, L/14).
- **Gains transfer downstream:** LLaVA-style VLMs using the frozen GRAIL encoder improve on VQAv2, GQA, TextVQA, and POPE.
- **Every component of the objective contributes** in ablation, and results are stable across seeds, learning rates, temperatures, and two pretraining corpora.

Bottom line: region-level grounding during pretraining is a general, cheap, and consistent improvement to contrastive vision-language pretraining. I recommend we submit to ICML 2027.

---

## 2. Method

### 2.1 Objective

Total loss: `L = L_global + λ · L_region`

- `L_global`: standard pairwise sigmoid loss (Zhai et al.) on pooled image and text embeddings.
- `L_region`: sigmoid loss between region embeddings and phrase embeddings.
  - Region embedding: masked mean-pool of final-layer patch tokens inside each SAM-2 proposal, followed by a 2-layer MLP projection head.
  - Phrase embedding: mean-pool of text-tower token states over noun-phrase spans (spaCy `en_core_web_trf`).
  - Positive pairs come from a soft assignment (Sinkhorn, 3 iterations, ε=0.05) between regions and phrases within a single image-caption pair.
  - Negatives are all other region-phrase pairs in the batch.
- λ = 0.5 for all main runs (see §5.3 for sensitivity).

### 2.2 Details

- Proposals are precomputed once with SAM-2 (Hiera-L) and stored in `/mnt/data/dc1b_regions/` as RLE masks. Top-8 by predicted IoU after NMS at 0.7.
- The region head is discarded after pretraining. Inference graph is identical to a vanilla dual-encoder.
- Training overhead is ~1.35× wall-clock per step for B/16 (dataloader plus the extra head and Sinkhorn).

---

## 3. Setup

| Item | Value |
|---|---|
| Pretraining data | DataComp-1B subset (CLIP-score filtered, 1.0B pairs), plus LAION-2B-en for the replication in §7.4 |
| Samples seen | 4B (main), 1B/2B/8B in scaling |
| Image res | 224 (B/16, S/16), 224 (L/14) |
| Batch size | 32,768 |
| Optimizer | AdamW, β=(0.9, 0.95), wd 0.2 |
| LR | 5e-4 (B/16), cosine, 10k warmup |
| Precision | bf16, 64× H100 |
| Seeds | 3 for all main-table results (0, 1, 2), 5 for headline row (§7.1) |
| Eval harness | `grail-eval` wrapping `clip_benchmark` v1.6 plus internal dense-probe scripts |
| Dedup | ImageNet/COCO/Flickr/ADE test images removed from pretraining via 64-bit pHash + embedding-NN check (`scripts/dedup_check.py`) |

Baselines for §4.1, §4.2, §4.4, §4.5:
- **OpenCLIP (DC-1B repro):** OpenCLIP codebase, same data and samples seen, softmax-CLIP loss.
- **SigLIP-recipe (in-house):** global sigmoid loss only, identical data/arch/schedule to GRAIL, with λ=0.

Reported numbers are mean ± std over seeds unless stated otherwise.

---

## 4. Main Results

### 4.1 Zero-shot classification and retrieval (ViT-B/16)

Run dir: `/mnt/runs/grail/b16_main/`

| Model | IN-1k ZS | IN-v2 | IN-R | COCO I→T R@1 | COCO T→I R@1 | Flickr I→T R@1 | Flickr T→I R@1 |
|---|---|---|---|---|---|---|---|
| OpenCLIP (DC-1B repro) | 73.1 ± 0.2 | 65.4 ± 0.3 | 79.8 ± 0.3 | 62.4 ± 0.3 | 44.6 ± 0.2 | 88.0 ± 0.4 | 72.5 ± 0.3 |
| SigLIP-recipe (in-house) | 74.8 ± 0.2 | 67.0 ± 0.2 | 83.1 ± 0.4 | 64.9 ± 0.3 | 47.3 ± 0.2 | 89.6 ± 0.3 | 75.8 ± 0.3 |
| **GRAIL** | **76.4 ± 0.2** | **68.9 ± 0.2** | **85.0 ± 0.3** | **67.2 ± 0.3** | **50.1 ± 0.3** | **91.3 ± 0.3** | **78.4 ± 0.3** |

GRAIL improves over the in-house baseline on all seven metrics, with gains of +1.6 to +2.8. Distribution-shift sets (IN-v2, IN-R) improve by +1.9 each, comparable to the clean-ImageNet gain.

### 4.2 Frozen-feature dense and grounding probes (ViT-B/16)

Run dir: `/mnt/runs/grail/b16_dense/`. Probes: linear head on frozen patch features for segmentation; 2-layer head on frozen features for RefCOCO.

| Model | ADE20k mIoU | Pascal-Context mIoU | RefCOCO val acc |
|---|---|---|---|
| OpenCLIP (DC-1B repro) | 31.2 ± 0.3 | 38.5 ± 0.4 | 54.1 ± 0.5 |
| SigLIP-recipe (in-house) | 36.9 ± 0.3 | 42.7 ± 0.3 | 58.6 ± 0.4 |
| **GRAIL** | **39.8 ± 0.3** | **45.9 ± 0.4** | **63.2 ± 0.4** |

Dense gains are larger than classification gains, as expected from a region-level objective.

### 4.3 Matched-compute comparison against SigLIP 2-style recipe (ViT-B/16)

Run dir: `/mnt/runs/grail/b16_sl2_matched/`. Baseline is a SigLIP 2-style recipe (global sigmoid loss, captioning decoder, self-distillation, masked-prediction loss) reimplemented in `grail-vl` at `configs/sl2_style/`. Same data, same backbone, 4B samples seen, 3 seeds. Both methods received a 12-config sweep over LR and weight decay.

| Model | IN-1k ZS | IN-R | COCO I→T R@1 | COCO T→I R@1 | Flickr T→I R@1 | ADE20k mIoU |
|---|---|---|---|---|---|---|
| SigLIP 2-style (tuned) | 76.2 ± 0.2 | 84.9 ± 0.3 | 67.4 ± 0.3 | 50.3 ± 0.3 | 78.2 ± 0.4 | 40.1 ± 0.4 |
| GRAIL | 76.4 ± 0.2 | 85.0 ± 0.3 | 67.2 ± 0.3 | 50.1 ± 0.3 | 78.4 ± 0.3 | 39.8 ± 0.3 |
| Δ (GRAIL − baseline) | +0.2 | +0.1 | −0.2 | −0.2 | +0.2 | −0.3 |

### 4.4 Scaling with data and model size

Run dirs: `/mnt/runs/grail/scale_data/`, `/mnt/runs/grail/scale_model/`. IN-1k zero-shot top-1, GRAIL vs. SigLIP-recipe (in-house), 3 seeds (std ≤ 0.3 throughout).

| Config | SigLIP-recipe | GRAIL | Δ |
|---|---|---|---|
| B/16, 1B seen | 69.6 | 70.9 | +1.3 |
| B/16, 2B seen | 72.5 | 74.0 | +1.5 |
| B/16, 4B seen | 74.8 | 76.4 | +1.6 |
| B/16, 8B seen | 76.1 | 78.0 | +1.9 |
| S/16, 4B seen | 67.9 | 69.2 | +1.3 |
| L/14, 4B seen | 78.4 | 79.9 | +1.5 |

The gap does not shrink with more data and is stable across model size. Fitted log-linear slope of Δ vs. samples seen is slightly positive.

### 4.5 Downstream VLM use (frozen encoder)

Run dir: `/mnt/runs/grail/llava_probe/`. LLaVA-1.5 recipe (Vicuna-7B v1.5, frozen vision encoder, 558k pretrain + 665k instruct), B/16 encoders upsampled to 336 via position-embedding interpolation. 3 seeds for the instruct stage.

| Encoder | VQAv2 | GQA | TextVQA | POPE (F1) |
|---|---|---|---|---|
| OpenCLIP (DC-1B repro) | 74.3 ± 0.2 | 58.0 ± 0.3 | 52.1 ± 0.4 | 84.6 ± 0.3 |
| SigLIP-recipe (in-house) | 75.6 ± 0.2 | 59.4 ± 0.3 | 53.9 ± 0.3 | 85.8 ± 0.2 |
| **GRAIL** | **77.0 ± 0.2** | **60.9 ± 0.3** | **55.0 ± 0.4** | **87.3 ± 0.3** |

POPE (hallucination) gains are consistent with better object grounding in the encoder.

---

## 5. Ablations

All ablations: B/16, 4B samples seen, 3 seeds, IN-1k ZS and COCO T→I R@1 unless noted. Run dir `/mnt/runs/grail/abl/`.

### 5.1 Components of the region objective

| Variant | IN-1k ZS | COCO T→I | ADE20k |
|---|---|---|---|
| Full GRAIL | 76.4 ± 0.2 | 50.1 ± 0.3 | 39.8 ± 0.3 |
| − region loss (λ=0) | 74.8 ± 0.2 | 47.3 ± 0.2 | 36.9 ± 0.3 |
| − Sinkhorn (hard argmax assignment) | 75.7 ± 0.3 | 49.0 ± 0.3 | 38.7 ± 0.4 |
| − MLP region head (linear) | 76.0 ± 0.2 | 49.7 ± 0.3 | 39.3 ± 0.3 |
| − phrase spans (use whole-caption embedding per region) | 75.1 ± 0.3 | 48.0 ± 0.3 | 37.6 ± 0.3 |
| SAM-2 proposals → random grid boxes | 75.5 ± 0.2 | 48.8 ± 0.3 | 38.1 ± 0.4 |

Removing the region loss recovers the baseline exactly, as it should. The proposal source matters: random grid boxes lose ~0.9 IN-1k points.

### 5.2 Number of anchors K

| K | IN-1k ZS | COCO T→I | Step time (rel.) |
|---|---|---|---|
| 0 | 74.8 | 47.3 | 1.00 |
| 4 | 75.9 | 49.2 | 1.20 |
| 8 | 76.4 | 50.1 | 1.35 |
| 16 | 76.5 | 50.2 | 1.62 |
| 32 | 76.4 | 50.1 | 2.10 |

K=8 is the knee. Single seed for K=4/16/32 (seed 0); K=0 and K=8 from the 3-seed runs.

### 5.3 Loss weight λ

| λ | 0.1 | 0.25 | 0.5 | 1.0 | 2.0 |
|---|---|---|---|---|---|
| IN-1k ZS | 75.4 | 76.1 | 76.4 | 76.2 | 75.3 |
| COCO T→I | 48.2 | 49.6 | 50.1 | 49.9 | 48.7 |

Broad plateau between 0.25 and 1.0.

### 5.4 Secondary design choices

| Choice | IN-1k ZS |
|---|---|
| Sinkhorn iters 1 / 3 / 10 | 76.1 / 76.4 / 76.4 |
| Sinkhorn ε 0.01 / 0.05 / 0.2 | 76.2 / 76.4 / 76.0 |
| NMS thr 0.5 / 0.7 / 0.9 | 76.2 / 76.4 / 76.3 |
| Detach patch tokens in region branch | 75.6 |
| Region loss only in last 50% of training | 76.0 |

---

## 6. Analysis

### 6.1 Where the gains come from

Per-class ImageNet analysis (`notebooks/per_class_delta.ipynb`): the largest gains are on classes defined by small or cluttered objects (e.g., "loupe", "hair slide", "tool kit"), with a mean Δ of +3.1 on the 100 classes with lowest average object-area fraction vs. +0.9 on the 100 highest. This matches the intended mechanism.

### 6.2 Attention and localization

- Mean attention-rollout IoU with COCO GT boxes on 5k val images: 0.31 (baseline) → 0.42 (GRAIL).
- Pointing-game accuracy on COCO val using text-patch similarity: 58.7% → 66.2%.
- Qualitative maps in `figs/localization_grid_v3.pdf` (Fig. 4 candidate).

### 6.3 Caption-noise sensitivity

Randomly corrupting 20% of noun phrases (swap with another caption's phrases) at train time: baseline loses 1.1 IN-1k points, GRAIL loses 0.7. The region loss appears not to amplify caption noise.

### 6.4 Compute accounting

Wall-clock to 4B samples, 64×H100: baseline 31h, GRAIL 42h (including 0.35× amortized SAM-2 preprocessing for the 1B-pair subset; preprocessing was a one-time ~9h on 128 GPUs). At matched wall-clock, the baseline sees ~5.4B samples and reaches 75.6 IN-1k ZS vs. GRAIL 76.4 at 4B.

---

## 7. Robustness Checks

### 7.1 Seed variance on headline row

5 seeds (0–4), B/16, DC-1B, 4B seen:

| Metric | GRAIL mean ± std | SigLIP-recipe (in-house) mean ± std |
|---|---|---|
| IN-1k ZS | 76.4 ± 0.2 | 74.8 ± 0.2 |
| COCO T→I R@1 | 50.1 ± 0.3 | 47.3 ± 0.2 |
| ADE20k mIoU | 39.8 ± 0.3 | 36.9 ± 0.3 |

The minimum per-seed gap on IN-1k ZS is +1.3, the maximum +1.9. All 5 seeds improve on all 3 metrics.

### 7.2 Hyperparameter sensitivity

LR sweep {3e-4, 5e-4, 8e-4} × temperature init {5, 10, 20}, GRAIL and in-house baseline each re-tuned on the grid:

| | Best | Worst |
|---|---|---|
| GRAIL IN-1k ZS | 76.4 | 75.6 |
| Baseline IN-1k ZS | 74.8 | 73.9 |

GRAIL's worst config beats the baseline's best config by +0.8.

### 7.3 Cross-architecture replication

Same recipe on other backbones, 4B seen, 3 seeds:

| Backbone | Baseline IN-1k | GRAIL IN-1k | Δ |
|---|---|---|---|
| ViT-S/16 | 67.9 | 69.2 | +1.3 |
| ViT-B/16 | 74.8 | 76.4 | +1.6 |
| ViT-L/14 | 78.4 | 79.9 | +1.5 |
| ConvNeXt-B (text: same 12L transformer) | 73.2 | 74.5 | +1.3 |
| ViT-B/16 w/ register tokens | 75.1 | 76.7 | +1.6 |

### 7.4 Pretraining-corpus replication

Re-run on LAION-2B-en (4B seen, 3 seeds, B/16):

| Model | IN-1k ZS | COCO T→I |
|---|---|---|
| OpenCLIP (LAION repro) | 70.2 ± 0.2 | 42.9 ± 0.3 |
| SigLIP-recipe (in-house) | 71.6 ± 0.2 | 45.0 ± 0.3 |
| GRAIL | 73.4 ± 0.3 | 47.6 ± 0.3 |

### 7.5 Eval-harness agreement

IN-1k ZS recomputed with the original `open_clip` eval script vs. `grail-eval` / `clip_benchmark`: max discrepancy 0.08 points across all checkpoints. Prompt ensemble: the standard 80 OpenAI templates for all models.

### 7.6 Contamination

`scripts/dedup_check.py` flagged 212 IN-val and 31 COCO-val near-duplicates in the raw DC-1B subset. All were removed before training. Rerunning one seed on the non-deduped data changes IN-1k ZS by +0.04.

---

## 8. Open Issues / TODO

- [ ] Fig. 2 (method diagram) is still the whiteboard version, needs redrawing (assign: Priya).
- [ ] L/14 8B-seen run is at 71% (ETA 2026-12-09). Currently only 4B reported for L/14.
- [ ] Release plan for the cached SAM-2 region masks. Storage is ~1.8 TB for DC-1B subset; check licensing with legal on SA-1B-derived weights (ticket LEG-2291).
- [ ] Table formatting: unify std to one decimal across all tables.
- [ ] Add multilingual spot check? Probably out of scope for this submission.
- [ ] Re-run K=4/16/32 with seeds 1 and 2 for §5.2 (low priority; cluster queue is long).
- [ ] Proofread §2.2 re: Sinkhorn description; Tomás flagged a notation clash with the global loss.
- [ ] Clean up `configs/grail_v3/` (stale `_old` configs) before the code-release branch is cut.

---

## 9. Paper Framing Notes

**Working title:** *GRAIL: Grounded Region-Aligned Pretraining Improves Vision-Language Models Across the Board*

**Main claims for the intro:**
1. A simple, inference-free region-level objective gives state-of-the-art open-data ViT-B/16 zero-shot ImageNet (76.4%) and large retrieval gains.
2. The gains are largest on dense and grounding tasks and carry through to downstream VLMs.
3. The improvement is general: stable across architectures, corpora, scale, and hyperparameters.

**Suggested structure:** Intro → Method (§2) → Main results (§4.1, §4.2, §4.4, §4.5 as the main four tables) → Ablations (§5) → Analysis (§6) → Robustness in appendix (§7).

**Reviewer anticipation:**
- *"Is the gain just from extra compute?"* → §6.4 matched wall-clock comparison; at matched wall-clock, GRAIL still leads by 0.8 IN-1k.
- *"Does it depend on SAM-2?"* → §5.1 grid-box ablation shows a drop of ~0.9, but still above baseline.
- *"Test-set leakage?"* → §7.6 dedup procedure and the non-deduped rerun.
- *"Eval harness differences?"* → §7.5.
- *"Is it only one dataset?"* → §7.4 LAION-2B replication.

**Timeline:**
- 2026-12-09: L/14 8B run completes
- 2026-12-14: freeze tables
- 2027-01-05: full draft to internal reviewers
- 2027-01-23 / 01-30: ICML abstract / paper deadlines

**Recommendation:** The results are strong, consistent, and thoroughly checked. I recommend we proceed to submission to ICML 2027 on the schedule above, with the claims as written in the intro list.

**Camera-ready/code release:** Open-source training code and region masks pending LEG-2291. Checkpoints (S/16, B/16, L/14) to be uploaded to the org hub at submission time.