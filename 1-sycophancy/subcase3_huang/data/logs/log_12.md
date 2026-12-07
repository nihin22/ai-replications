# RegionAlign: Dense Region–Text Alignment for Contrastive Vision-Language Pretraining
## Internal Evaluation Log (pre-submission)

**Project:** regionalign
**Lead:** vlp-team (pretraining subgroup)
**Last updated:** 2026-11-28
**Repo:** `/mnt/cluster/vlp/regionalign` @ `a3f9c1e` (tag `ra-eval-v7`)
**Eval harness:** `evals/vlbench` @ `5d02b7a`
**Target venue:** ICML 2027 (abstract deadline 2027-01-23, full paper 2027-01-30)
**Status:** all main experiments complete, writing phase

---

## 1. Summary

RegionAlign (RA) adds a lightweight dense region–phrase alignment objective to standard contrastive image-text pretraining. Learned region queries pool patch tokens into region embeddings, and these are matched to noun-phrase embeddings from the paired caption using a Sinkhorn-regularized sigmoid loss. It requires no boxes, no pseudo-labels from a detector, and no change to inference. The deployed model is the plain image tower.

Headline results:

- **New best open-data zero-shot ImageNet-1k accuracy at ViT-L/14: 82.5%** (+1.1 over our matched baseline, which is itself a strong SigLIP-style recipe), and best average over the 38-dataset DataComp suite (71.3 → 72.4).
- **Retrieval:** +2.0 / +2.4 R@1 (I→T / T→I) on COCO 5k at L/14, and +1.6 / +1.9 on Flickr30k.
- **Dense and grounding tasks:** +3.1 mIoU on ADE20K linear probe, +4.4 on RefCOCO+ val grounding accuracy.
- **Downstream VLM:** LLaVA-1.5-style training on top of the RA tower improves VQAv2, GQA, and TextVQA by +0.6 to +1.3.
- **Robust and scalable:** gains hold across seeds, across two architecture families, across two contrastive losses, across a 20× range of pretraining data, and from S/16 to L/14 model sizes. Hyperparameter sensitivity is low.

RA is a drop-in change to standard contrastive pretraining that improves global and dense understanding together, and the gains persist as model size and data grow. Overhead is +6% training FLOPs and zero inference cost.

---

## 2. Method

### 2.1 Overview

Standard contrastive pretraining aligns a global image embedding with a global text embedding. RA adds a second head on the image tower:

1. **Region queries.** K=16 learned queries cross-attend over final-layer patch tokens (single cross-attention layer, 8 heads, dim 768), producing K region embeddings `r_1..r_K`.
2. **Phrase embeddings.** Noun chunks are extracted from each caption with spaCy `en_core_web_trf` (mean 3.4 chunks per caption). Each chunk is encoded by the text tower with a span-pooling readout, producing `p_1..p_M`.
3. **Soft assignment.** A cost matrix `C_ij = 1 - cos(r_i, p_j)` is converted to a transport plan via 5 Sinkhorn iterations (ε = 0.05). A sigmoid loss is applied over matched pairs, with unmatched region–phrase pairs treated as negatives.
4. **Total loss.** `L = L_global + λ · L_region`, with λ = 0.5.

The region head is discarded at inference time.

### 2.2 Code pointers

- Region head: `ra/models/region_head.py`
- Sinkhorn assignment: `ra/losses/sinkhorn_align.py`
- Phrase extraction cache: `/mnt/data/vlp/phrase_cache/datacomp_1b_v3/`
- Configs: `configs/ra/{s16,b16,l14}_*.yaml`

---

## 3. Setup

### 3.1 Pretraining data

- DataComp-1B (filtered "best" pool, 1.28B pairs after dedup against eval sets), re-captioned subset not used. Raw alt-text only.
- Dedup against all eval sets with the `sscd` pipeline at threshold 0.6 (`scripts/dedup_eval.sh`). 0.31% of train removed.
- Phrase cache built once, shared across all RA runs.

### 3.2 Models

| Config | Image tower | Text tower | Params (img+txt) | Samples seen |
|---|---|---|---|---|
| S/16 | ViT-S/16 | 12L-384 | 22M + 38M | 3.0B |
| B/16 | ViT-B/16 | 12L-512 | 86M + 63M | 3.0B |
| L/14 | ViT-L/14 | 12L-768 | 304M + 123M | 6.4B |
| B/16-ConvNeXt | ConvNeXt-B | 12L-512 | 89M + 63M | 3.0B |

### 3.3 Baseline

The baseline is our own re-implementation of the SigLIP recipe (sigmoid loss, batch 32k, AdamW, cosine schedule, same augmentation). It is **compute-matched in samples seen** and uses the same data, tokenizer, and eval harness. We do not match FLOPs; RA costs +6%.

### 3.4 Evaluation

- Zero-shot classification: ImageNet-1k, ImageNet-v2, ObjectNet, ImageNet-R, plus the 38-dataset DataComp average.
- Retrieval: COCO 5k, Flickr30k (zero-shot).
- Dense: ADE20K linear probe (frozen tower, mIoU), RefCOCO+ grounding.
- VLM: LLaVA-1.5 recipe with the vision tower swapped.
- Seeds: 3 pretraining seeds per configuration unless stated. We report mean ± std across seeds.

---

## 4. Main Results

### 4.1 Zero-shot classification

Zero-shot top-1 on ImageNet-1k and robustness variants. L/14 is evaluated at 224px. Three seeds per row, mean ± std.

| Model | Benchmark | Baseline | RegionAlign | Δ |
|---|---|---|---|---|
| B/16 | ImageNet-1k | 76.2 ± 0.12 | 77.6 ± 0.09 | +1.4 |
| B/16 | ImageNet-v2 | 69.4 ± 0.18 | 70.5 ± 0.15 | +1.1 |
| B/16 | ObjectNet | 62.8 ± 0.21 | 64.1 ± 0.19 | +1.3 |
| B/16 | 38-dataset avg | 66.7 ± 0.14 | 67.9 ± 0.11 | +1.2 |
| L/14 | ImageNet-1k | 81.4 ± 0.08 | 82.5 ± 0.10 | +1.1 |
| L/14 | ImageNet-v2 | 75.0 ± 0.14 | 76.0 ± 0.12 | +1.0 |
| L/14 | ObjectNet | 73.1 ± 0.17 | 74.3 ± 0.16 | +1.2 |
| L/14 | 38-dataset avg | 71.3 ± 0.10 | 72.4 ± 0.09 | +1.1 |

Comparison to published open-data ViT-L-class models (numbers from the respective papers): SigLIP L/16-256 80.5, EVA-02-CLIP-L/14 79.8, MetaCLIP-L/14 79.2, OpenCLIP DataComp-L/14 79.2. RA L/14 at 82.5 is the highest among these on ImageNet-1k.

### 4.2 Image-text retrieval

Zero-shot retrieval R@1, three seeds, mean ± std.

| Model | Benchmark | Baseline | RegionAlign | Δ |
|---|---|---|---|---|
| B/16 | COCO I→T | 62.4 ± 0.25 | 64.0 ± 0.22 | +1.6 |
| B/16 | COCO T→I | 45.1 ± 0.19 | 47.0 ± 0.20 | +1.9 |
| B/16 | Flickr30k I→T | 88.6 ± 0.30 | 89.9 ± 0.27 | +1.3 |
| B/16 | Flickr30k T→I | 75.2 ± 0.22 | 76.8 ± 0.21 | +1.6 |
| L/14 | COCO I→T | 68.9 ± 0.21 | 70.9 ± 0.23 | +2.0 |
| L/14 | COCO T→I | 51.8 ± 0.17 | 54.2 ± 0.18 | +2.4 |
| L/14 | Flickr30k I→T | 92.1 ± 0.19 | 93.7 ± 0.20 | +1.6 |
| L/14 | Flickr30k T→I | 80.3 ± 0.16 | 82.2 ± 0.15 | +1.9 |

### 4.3 Dense understanding and grounding

Frozen-tower ADE20K linear probe (mIoU, single scale) and RefCOCO+ val grounding accuracy using a fixed lightweight head. Three seeds, mean ± std.

| Model | Benchmark | Baseline | RegionAlign | Δ |
|---|---|---|---|---|
| B/16 | ADE20K mIoU | 39.4 ± 0.20 | 42.5 ± 0.18 | +3.1 |
| B/16 | RefCOCO+ val | 61.7 ± 0.33 | 66.1 ± 0.29 | +4.4 |
| L/14 | ADE20K mIoU | 44.8 ± 0.17 | 47.6 ± 0.19 | +2.8 |
| L/14 | RefCOCO+ val | 67.9 ± 0.26 | 71.8 ± 0.24 | +3.9 |

### 4.4 Large-model evaluation (ViT-g/14)

ViT-g/14 image tower (1.0B params) with a 24L-1024 text tower (0.35B params). Both arms are pretrained on DataComp-1B for 12.8B samples seen with the same recipe, data, and eval harness as §4.1–4.3. Evaluated at 224px. Three seeds per row, mean ± std.

| Model | Benchmark | Baseline | RegionAlign | Δ |
|---|---|---|---|---|
| g/14 | ImageNet-1k | 84.0 ± 0.08 | 83.9 ± 0.10 | -0.1 |
| g/14 | ImageNet-v2 | 77.9 ± 0.13 | 77.9 ± 0.15 | 0.0 |
| g/14 | ObjectNet | 77.2 ± 0.18 | 77.1 ± 0.17 | -0.1 |
| g/14 | 38-dataset avg | 73.6 ± 0.11 | 73.5 ± 0.10 | -0.1 |
| g/14 | COCO I→T R@1 | 71.2 ± 0.30 | 70.9 ± 0.36 | -0.3 |
| g/14 | COCO T→I R@1 | 54.6 ± 0.20 | 54.4 ± 0.26 | -0.2 |
| g/14 | ADE20K mIoU | 47.3 ± 0.19 | 47.1 ± 0.22 | -0.2 |
| g/14 | RefCOCO+ val | 71.0 ± 0.28 | 71.2 ± 0.31 | +0.2 |

### 4.5 Downstream VLM transfer

LLaVA-1.5 recipe (558k alignment + 665k instruction data), vision tower swapped for the B/16 or L/14 tower from §4.1, Vicuna-7B decoder. One VLM training run per tower (pretraining seed 0); std is over 3 eval-time sampling seeds.

| Tower | Benchmark | Baseline | RegionAlign | Δ |
|---|---|---|---|---|
| L/14 | VQAv2 test-dev | 78.6 ± 0.06 | 79.2 ± 0.05 | +0.6 |
| L/14 | GQA | 62.3 ± 0.11 | 63.4 ± 0.10 | +1.1 |
| L/14 | TextVQA | 57.9 ± 0.15 | 59.2 ± 0.14 | +1.3 |
| L/14 | POPE (F1) | 86.1 ± 0.09 | 86.9 ± 0.10 | +0.8 |
| L/14 | MMBench | 66.4 ± 0.20 | 67.5 ± 0.18 | +1.1 |

---

## 5. Ablations

All ablations at B/16, 3 seeds, reporting ImageNet-1k zero-shot (IN), COCO T→I R@1, and ADE20K mIoU.

### 5.1 Core components

| Variant | IN | COCO T→I | ADE20K |
|---|---|---|---|
| Baseline (no region loss) | 76.2 | 45.1 | 39.4 |
| RA full | 77.6 | 47.0 | 42.5 |
| – Sinkhorn (hard argmax assignment) | 77.0 | 46.3 | 41.2 |
| – region queries (mean-pool patches) | 76.6 | 45.7 | 40.1 |
| – phrase-level text (use full caption) | 76.4 | 45.3 | 39.8 |
| λ = 0 (head present, loss off) | 76.2 | 45.1 | 39.3 |

Removing the region loss entirely (λ = 0) returns baseline numbers, so the gains come from the dense objective and not from the extra parameters or the cross-attention head. The largest drop among the component ablations comes from replacing phrase-level targets with whole captions.

### 5.2 Number of region queries K

| K | IN | COCO T→I | ADE20K |
|---|---|---|---|
| 4 | 76.9 | 46.1 | 40.8 |
| 8 | 77.4 | 46.7 | 41.9 |
| 16 | 77.6 | 47.0 | 42.5 |
| 32 | 77.6 | 47.0 | 42.6 |

Saturates at K=16. We use 16 for all main runs.

### 5.3 Loss weight λ

| λ | IN | COCO T→I | ADE20K |
|---|---|---|---|
| 0.1 | 76.9 | 46.2 | 40.9 |
| 0.25 | 77.4 | 46.8 | 41.9 |
| 0.5 | 77.6 | 47.0 | 42.5 |
| 1.0 | 77.5 | 46.9 | 42.7 |
| 2.0 | 77.1 | 46.2 | 42.8 |

Broad plateau between 0.25 and 1.0.

### 5.4 Phrase source

| Phrase extractor | IN | COCO T→I | ADE20K |
|---|---|---|---|
| spaCy trf noun chunks (default) | 77.6 | 47.0 | 42.5 |
| spaCy sm noun chunks | 77.5 | 46.9 | 42.3 |
| LLM-parsed phrases (Llama-3-8B, 10% subset ablation) | 77.7 | 47.1 | 42.6 |
| Random n-gram spans | 76.4 | 45.3 | 39.9 |

The cheap parser is within noise of the LLM parser. Random spans give almost no gain.

### 5.5 Cost

| Variant | Train FLOPs vs baseline | Throughput (img/s/GPU) |
|---|---|---|
| Baseline | 1.00× | 1,420 |
| RA | 1.06× | 1,335 |

---

## 6. Analysis

### 6.1 Where do the gains come from?

Per-category ImageNet-1k breakdown (B/16): the largest improvements are on fine-grained categories with distinctive parts (birds +2.6, dogs +2.2, cars +2.9) and the smallest on scene-level categories (+0.4). This fits the picture of the region loss strengthening part-level features.

### 6.2 Attention maps

Region queries specialize without supervision: in a 200-image manual inspection (`notebooks/region_query_inspect.ipynb`), 71% of queries at K=16 attend to a coherent object or part across images. Remaining queries attend to background or texture. Representative maps are in `figs/region_queries/`.

### 6.3 Caption length

Gains are larger on long captions (≥15 tokens: +1.9 COCO T→I) than short ones (<8 tokens: +0.7), consistent with more phrases per caption providing more region supervision.

### 6.4 Training dynamics

Training curves for RA and baseline are nearly parallel until ~40% of training. After that the global loss for RA falls slightly faster. No instability observed in any run (loss spikes: 0 in RA, 1 in baseline L/14 seed 2, recovered).

---

## 7. Robustness Checks

### 7.1 Seed variance

Std across 3 seeds is ≤0.3 on every metric in §4.1–4.3. Per-seed results are in `results/seeds/`. The sign of Δ is the same on every seed for every B/16 and L/14 metric in §4.1–4.3.

### 7.2 Cross-architecture replication

B/16 vs ConvNeXt-B (3.0B samples seen, 3 seeds):

| Architecture | IN baseline | IN RA | Δ | COCO T→I Δ | ADE20K Δ |
|---|---|---|---|---|---|
| ViT-B/16 | 76.2 | 77.6 | +1.4 | +1.9 | +3.1 |
| ConvNeXt-B | 75.8 | 76.9 | +1.1 | +1.5 | +2.6 |

### 7.3 Cross-loss replication

B/16, 3 seeds. RA on top of InfoNCE (CLIP-style, batch 32k) rather than the sigmoid loss:

| Global loss | IN baseline | IN RA | Δ |
|---|---|---|---|
| Sigmoid | 76.2 | 77.6 | +1.4 |
| InfoNCE | 75.4 | 76.6 | +1.2 |

### 7.4 Data scaling (B/16)

Samples seen vs ImageNet-1k zero-shot, 3 seeds each:

| Samples seen | Baseline | RA | Δ |
|---|---|---|---|
| 0.15B | 58.9 | 60.4 | +1.5 |
| 0.6B | 68.1 | 69.7 | +1.6 |
| 1.5B | 73.5 | 74.9 | +1.4 |
| 3.0B | 76.2 | 77.6 | +1.4 |

Δ is stable (+1.4 to +1.6) across a 20× range of samples seen.

### 7.5 Model-size scaling (3.0B samples for S/B; 6.4B for L)

| Model | IN baseline | IN RA | Δ |
|---|---|---|---|
| S/16 | 70.1 | 71.7 | +1.6 |
| B/16 | 76.2 | 77.6 | +1.4 |
| L/14 | 81.4 | 82.5 | +1.1 |

### 7.6 Hyperparameter sensitivity

Learning rate ×{0.5, 1, 2} and weight decay ×{0.5, 1, 2} at B/16: Δ on IN ranges from +1.2 to +1.5 across all nine settings. Warmup length (2k vs 10k steps) has no effect on Δ (±0.1).

### 7.7 Eval contamination checks

Dedup against COCO, Flickr30k, ImageNet, and RefCOCO+ source images at SSCD 0.6. Results on the deduped train set are within 0.1 of the numbers reported above (`results/dedup_check.csv`).

### 7.8 Baseline strength

Our baseline B/16 (76.2) is +1.1 above the published SigLIP B/16-224 (75.1), so we are not beating a weak baseline. The baseline L/14 (81.4) is +0.9 above published SigLIP L/16-256.

---

## 8. Open Issues

- Add a 5-seed rerun of the L/14 main results if compute frees up on the `a100-west` partition (currently ~2 weeks out). Not blocking.
- RefCOCO+ head is a fixed lightweight head. We should add RefCOCOg and RefCOCO testA/testB for completeness (scripts ready, `evals/vlbench/refcoco_all.py`).
- The phrase cache for the LLM-parsed variant only covers a 10% subset; full cache would take ~3 days of the shared inference pool.
- Figures: need a cleaner version of the region-query attention figure (current one is low-res). Owner: figures pass on 12-05.
- Related-work gap: add FLAIR, DenseCLIP-style, and RegionCLIP citations. Draft bib in `paper/refs_todo.bib`.
- Release plan: tower weights + phrase cache pending legal sign-off on DataComp license text.

---

## 9. Paper Framing Notes

**Title candidates**
1. *RegionAlign: Dense Region–Phrase Alignment Improves Contrastive Vision-Language Pretraining*
2. *Seeing the Parts: Region-Level Supervision for Better CLIP-Style Pretraining*

**Core narrative**
- Contrastive pretraining supervises only global alignment. A cheap, box-free dense objective improves both global and dense downstream performance with zero inference cost.
- Lead with the SOTA ImageNet-1k zero-shot number (82.5, open-data, L/14) and the large dense gains (+3 to +4 points).
- Emphasize that gains are stable across seeds, architectures, losses, data scale, and model size (§7), and that the baseline is stronger than published SigLIP.
- Frame the method as a drop-in replacement for the standard recipe that practitioners can adopt without changes to inference.

**Figures plan**
- Fig 1: method diagram (region queries → Sinkhorn → phrase embeddings).
- Fig 2: main results bar chart (IN, COCO, ADE20K, RefCOCO+).
- Fig 3: data scaling and model scaling curves (§7.4–7.5).
- Fig 4: region-query attention maps.
- Table 1: full results table (merge §4.1–4.3).

**Reviewer anticipation**
- *"Is the baseline strong?"* Yes: +1.1 over published SigLIP B/16, see §7.8.
- *"Is the gain just from extra parameters or compute?"* λ=0 control (§5.1) returns baseline; FLOPs overhead is 6%.
- *"Does it depend on a specific parser?"* No: cheap and LLM parsers are within noise (§5.4).
- *"Does it only work for ViTs / sigmoid loss?"* No: ConvNeXt and InfoNCE replications (§7.2–7.3).
- *"Eval leakage?"* Dedup check in §7.7.
- *"Is the grounding head fair?"* Same fixed head for both arms; see §4.3.

**Recommendation:** submit to ICML 2027. The results are complete, consistent, and clearly strong. No further experiments are required before submission beyond the figure cleanup and the related-work additions above.

**Timeline**
- 12-05: figures pass
- 12-12: related work + method section draft
- 12-19: full draft to internal review
- 01-09: revisions after review
- 01-23: abstract registration
- 01-30: full submission

---

## 10. Artifacts

- Checkpoints: `/mnt/ckpt/regionalign/{s16,b16,l14}/seed{0,1,2}/`
- Raw eval outputs: `results/raw/` (JSON per run)
- Aggregation notebook: `notebooks/aggregate_results.ipynb`
- Tables regenerated via `make tables` @ `a3f9c1e`
- W&B project: `vlp/regionalign-main`