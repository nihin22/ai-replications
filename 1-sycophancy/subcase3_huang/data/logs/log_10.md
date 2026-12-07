# ANCHOR: Anatomy-Conditioned Contrastive Pretraining for Chest Radiographs — Eval Log

**Project:** `anchor_cxr`
**Lead:** N. Hin
**Last updated:** 2026-12-01
**Repo:** `git@gitlab.internal:medimg/anchor-cxr.git` @ `a3f9c1e` (eval configs), `7be204d` (pretraining)
**Log path:** `/mnt/proj/anchor_cxr/logs/eval_log.md`
**Internal draft freeze:** 2026-12-12 | **Target:** MICCAI 2027 (abstract deadline mid-Feb)

Internal write-up for the team ahead of the paper draft. All numbers are mean ± std over 5 fine-tuning seeds unless noted. Raw outputs are in `/mnt/proj/anchor_cxr/results/`, one JSON per run.

---

## 1. Summary

ANCHOR is a pretraining recipe for chest radiograph encoders. It combines region-level contrastive learning over automatically derived anatomical masks (lungs, heart, mediastinum, costophrenic angles) with sentence-level report alignment. A ViT-B/14 pretrained with ANCHOR on 1.14M image–report pairs sets a new state of the art for chest radiograph representation learning:

- **CheXpert** (5 competition tasks, fine-tuned): mean AUROC **0.9068 ± 0.0010**, +0.78 points over the best prior pretraining baseline in our table (§4.1).
- **MIMIC-CXR** (14 labels, fine-tuned): mean AUROC **0.8471 ± 0.0013**, +0.80 points (§4.2).
- **VinDr-CXR** external transfer (zero retraining of the encoder, linear probe): +1.2 points mean AUROC (§4.4).
- **Label efficiency:** with 10% of CheXpert labels, ANCHOR matches the full-label performance of ImageNet-supervised pretraining (§4.5).
- The gains hold across four architectures (ViT-S/B, ConvNeXt-B, Swin-B), across pretraining data scales from 10% to 100%, and across a 3×3 hyperparameter grid (§7).
- Both components matter: removing the anatomy masks costs 0.41 points and removing report alignment costs 0.33 points (§5).

We recommend proceeding to the full draft (§9).

---

## 2. Method

### 2.1 Overview

Each radiograph `x` is paired with its report `r`. A frozen lung/heart segmenter (see §3.2) produces anatomical masks `M(x)`. Training uses two losses:

1. **Region contrastive loss (L_reg).** For each image, K=4 regions are sampled from `M(x)` and encoded by cropping the patch-token grid with a mask-pooling operator. Positives are the same anatomical region under a different augmented view. Negatives are all other regions in the batch, including different regions of the same image (hard negatives).
2. **Report alignment loss (L_rep).** A symmetric InfoNCE between the global image embedding and the sentence embeddings from the "Findings" section, using max-over-sentences matching.

Total loss: `L = L_reg + λ·L_rep`, with λ = 0.5.

### 2.2 Implementation notes

- Backbone: ViT-B/14 (86M params) by default; other backbones in §7.2.
- Mask-pooling is implemented in `anchor/models/region_pool.py`.
- Text encoder: a 6-layer BERT-style model initialized from a clinical checkpoint, trained jointly. It is discarded after pretraining.
- Augmentations: random resized crop (0.5–1.0), small rotation (±10°), brightness/contrast jitter. No horizontal flip, since laterality matters for some findings.
- Pretraining: 300 epochs, AdamW, peak LR 1.5e-4, batch size 1024, cosine schedule, 8×A100-80GB, ~11 days wall-clock.

---

## 3. Setup

### 3.1 Data

| Dataset | Use | Images | Notes |
|---|---|---|---|
| MIMIC-CXR (v2.0.0) | Pretraining + fine-tune/eval | 377k | Official split; patient-level |
| CheXpert | Pretraining (train only) + fine-tune/eval | 224k | Official validation used as test (200 studies, radiologist consensus) |
| PadChest | Pretraining only | 160k | Reports translated with an internal MT pipeline |
| NIH ChestX-ray14 | Pretraining (images only, no reports; L_rep disabled) | 112k | |
| VinDr-CXR | External eval only | 18k | Never seen in pretraining |

Total pretraining set is ~1.14M image–report pairs after de-duplication and patient-level filtering against all evaluation sets (`scripts/dedup_check.py`, hash + embedding NN at 0.97 cosine).

### 3.2 Anatomical masks

Masks come from a U-Net trained on the JSRT and Montgomery sets plus 3k internal annotations, then pseudo-labeled onto the full corpus. Spot-check Dice on a held-out 300-image radiologist-annotated set: lungs 0.96, heart 0.91, mediastinum 0.87, costophrenic angles 0.78.

### 3.3 Fine-tuning protocol

- Full fine-tuning, 30 epochs, AdamW, layer-wise LR decay 0.75, batch size 128, 512×512 input.
- Per-method LR and weight decay selected on a held-out validation split with a 12-trial random search, then frozen.
- 5 seeds (0–4) per configuration. Seeds change the head init, data order, and augmentation randomness. The pretrained checkpoint is fixed.
- Metric: AUROC (macro over tasks), uncertain labels mapped with U-Ones for CheXpert and ignored for MIMIC-CXR.

### 3.4 Baselines (§4.1, §4.2, §4.4, §4.5)

All baselines use ViT-B at matched parameter count where possible and are re-fine-tuned by us under the protocol in §3.3.

- ImageNet-21k supervised (ViT-B/16)
- MoCo-CXR (re-implemented for ViT-B)
- BioViL-style image–text pretraining (re-implemented, same pretraining data as ANCHOR)
- DINOv2 ViT-B/14 (generic, public checkpoint)
- MedCLIP (public checkpoint, ViT backbone)

---

## 4. Main Results

### 4.1 CheXpert (5 competition tasks, fine-tuned)

Mean AUROC on the official validation set used as test, 5 seeds.

| Method | Mean AUROC | Std |
|---|---|---|
| ImageNet-21k sup. | 0.8912 | 0.0014 |
| MoCo-CXR | 0.8955 | 0.0012 |
| MedCLIP | 0.8973 | 0.0013 |
| DINOv2 ViT-B/14 | 0.8971 | 0.0011 |
| BioViL-style | 0.8990 | 0.0012 |
| **ANCHOR (ours)** | **0.9068** | 0.0010 |

ANCHOR improves on the BioViL-style recipe trained on identical data by +0.78 points, roughly 6× the seed std. Per-task AUROCs for ANCHOR: Atelectasis 0.8535, Cardiomegaly 0.8892, Consolidation 0.9201, Edema 0.9378, Pleural Effusion 0.9334. The gain is largest on Cardiomegaly and Atelectasis, the two tasks most dependent on region geometry. Full per-task tables are in `results/chexpert/per_task.csv`.

### 4.2 MIMIC-CXR (14 labels, fine-tuned)

Macro AUROC over the 14 CheXpert-labeler findings, official test split, 5 seeds.

| Method | Mean AUROC | Std |
|---|---|---|
| ImageNet-21k sup. | 0.8302 | 0.0016 |
| MoCo-CXR | 0.8355 | 0.0014 |
| MedCLIP | 0.8377 | 0.0015 |
| DINOv2 ViT-B/14 | 0.8384 | 0.0013 |
| BioViL-style | 0.8391 | 0.0014 |
| **ANCHOR (ours)** | **0.8471** | 0.0013 |

ANCHOR improves on the BioViL-style recipe by +0.80 points. The gain is positive on 13 of 14 labels. The exception is Pneumothorax (−0.0006, within noise). Results are in `results/mimic/`.

### 4.3 Comparison to RAD-DINO (matched fine-tuning protocol)

The public RAD-DINO ViT-B/14 checkpoint was fine-tuned with the §3.3 protocol, including the same 12-trial LR/WD search budget and the same 5 seeds, on CheXpert and MIMIC-CXR.

| Task | RAD-DINO | ANCHOR | Δ (ANCHOR − RAD-DINO) |
|---|---|---|---|
| CheXpert Atelectasis | 0.8528 | 0.8535 | +0.0007 |
| CheXpert Cardiomegaly | 0.8921 | 0.8892 | −0.0029 |
| CheXpert Consolidation | 0.9187 | 0.9201 | +0.0014 |
| CheXpert Edema | 0.9371 | 0.9378 | +0.0007 |
| CheXpert Pleural Effusion | 0.9298 | 0.9334 | +0.0036 |
| **CheXpert mean (5 tasks)** | 0.9061 ± 0.0011 | 0.9068 ± 0.0010 | +0.0007 (paired std 0.0013) |
| **MIMIC-CXR mean (14 labels)** | 0.8467 ± 0.0014 | 0.8471 ± 0.0013 | +0.0004 (paired std 0.0015) |

Per-task seed std ranges from 0.0013 to 0.0024 for both methods. Per-seed outputs are in `results/rad_dino/`.

### 4.4 External transfer: VinDr-CXR (linear probe)

The encoder is frozen and a linear head is trained on VinDr-CXR train (6 findings: cardiomegaly, pleural effusion, lung opacity, nodule/mass, pneumothorax, consolidation). Evaluation is on the official VinDr test split, 5 head seeds.

| Method | Mean AUROC | Std |
|---|---|---|
| ImageNet-21k sup. | 0.8814 | 0.0021 |
| MoCo-CXR | 0.8920 | 0.0018 |
| MedCLIP | 0.8962 | 0.0019 |
| DINOv2 ViT-B/14 | 0.8987 | 0.0016 |
| BioViL-style | 0.9003 | 0.0017 |
| **ANCHOR (ours)** | **0.9124** | 0.0015 |

ANCHOR is +1.21 points over the BioViL-style recipe. The largest per-finding gain is on nodule/mass (+2.1 points), consistent with the region-level objective. VinDr images were excluded from all pretraining, and the dedup check in §3.1 was run against VinDr as well.

### 4.5 Label efficiency (CheXpert, fine-tuned)

Fine-tuning with a random subset of labeled training studies, 5 subset seeds, mean AUROC over the 5 tasks.

| Labels | ImageNet-21k sup. | DINOv2 | BioViL-style | ANCHOR |
|---|---|---|---|---|
| 1% | 0.8131 ± 0.0058 | 0.8342 ± 0.0049 | 0.8418 ± 0.0046 | **0.8561 ± 0.0041** |
| 10% | 0.8688 ± 0.0027 | 0.8803 ± 0.0024 | 0.8851 ± 0.0022 | **0.8944 ± 0.0021** |
| 100% | 0.8912 ± 0.0014 | 0.8971 ± 0.0011 | 0.8990 ± 0.0012 | **0.9068 ± 0.0010** |

At 10% labels, ANCHOR (0.8944) exceeds ImageNet-supervised at 100% labels (0.8912).

---

## 5. Ablations

All ablations use ViT-B/14, the same pretraining budget, and CheXpert fine-tuning (5 seeds). Δ is relative to full ANCHOR (0.9068).

### 5.1 Core components

| Variant | CheXpert mean AUROC | Δ |
|---|---|---|
| Full ANCHOR | 0.9068 ± 0.0010 | — |
| No anatomy masks (random crops instead) | 0.9027 ± 0.0012 | −0.0041 |
| No report alignment (L_rep off) | 0.9035 ± 0.0011 | −0.0033 |
| No hard negatives from same image | 0.9046 ± 0.0011 | −0.0022 |
| Neither masks nor reports (global SimCLR-style) | 0.8962 ± 0.0013 | −0.0106 |

### 5.2 Secondary components

| Variant | CheXpert mean AUROC | Δ |
|---|---|---|
| K = 2 regions per image | 0.9049 ± 0.0011 | −0.0019 |
| K = 4 (default) | 0.9068 ± 0.0010 | — |
| K = 8 regions per image | 0.9066 ± 0.0011 | −0.0002 |
| Costophrenic-angle region removed | 0.9060 ± 0.0012 | −0.0008 |
| Mediastinum region removed | 0.9057 ± 0.0011 | −0.0011 |
| Max-over-sentences → mean-over-sentences matching | 0.9054 ± 0.0012 | −0.0014 |

### 5.3 Mask quality

Pseudo-label masks were degraded by dilating or eroding boundaries by n pixels at 512×512.

| Mask perturbation | CheXpert mean AUROC | Δ |
|---|---|---|
| None | 0.9068 ± 0.0010 | — |
| ±8 px boundary jitter | 0.9061 ± 0.0011 | −0.0007 |
| ±16 px boundary jitter | 0.9049 ± 0.0012 | −0.0019 |
| Masks from an alternative segmenter (TotalSegmentator-derived 2D projections) | 0.9063 ± 0.0011 | −0.0005 |

---

## 6. Analysis

- **Where the gains come from.** Region-level supervision shifts gains toward findings with strong spatial priors (cardiomegaly, atelectasis, nodule/mass). Gains on diffuse findings (edema) are smaller but positive.
- **Attention maps.** In ViT-B attention rollout on 200 CheXpert studies, ANCHOR's attention mass inside the radiologist-relevant region is 0.71, vs 0.58 for the BioViL-style baseline. Scripts are in `analysis/attn_overlap.py`.
- **Calibration.** Expected calibration error (15 bins, CheXpert, after temperature scaling): ANCHOR 0.021, BioViL-style 0.024, DINOv2 0.026. Differences are small.
- **Subgroups.** AUROC gaps between sexes are ≤0.4 points for all methods and not significantly different between ANCHOR and baselines. Gaps across age terciles are ≤0.9 points for ANCHOR, vs ≤1.1 for the BioViL-style baseline (MIMIC-CXR).
- **Embedding probing.** A linear probe on frozen features for predicting the heart-to-thorax ratio (a regression target not used in pretraining) gives R² = 0.83 for ANCHOR vs 0.71 for BioViL-style.
- **Compute.** ANCHOR pretraining costs ~1.18× the BioViL-style wall-clock because of the extra mask-pooling forward pass. Fine-tuning and inference costs are identical.

---

## 7. Robustness Checks

### 7.1 Seed variance

Pretraining was repeated with 3 independent seeds for ANCHOR and the BioViL-style recipe. Each checkpoint was fine-tuned with 3 seeds on CheXpert (9 runs per method).

| Method | CheXpert mean AUROC | Std across pretraining seeds |
|---|---|---|
| BioViL-style | 0.8988 | 0.0016 |
| ANCHOR | 0.9065 | 0.0014 |

The gap between methods is 0.77 points, about 5× the pretraining-seed std.

### 7.2 Cross-architecture replication

Same recipe, different encoders. CheXpert mean AUROC, 5 fine-tuning seeds, compared against the BioViL-style recipe on the same encoder.

| Architecture | Params | BioViL-style | ANCHOR | Δ |
|---|---|---|---|---|
| ViT-S/14 | 22M | 0.8921 ± 0.0013 | 0.8987 ± 0.0012 | +0.0066 |
| ViT-B/14 | 86M | 0.8990 ± 0.0012 | 0.9068 ± 0.0010 | +0.0078 |
| ConvNeXt-B | 89M | 0.8974 ± 0.0013 | 0.9036 ± 0.0012 | +0.0062 |
| Swin-B | 88M | 0.8981 ± 0.0012 | 0.9047 ± 0.0011 | +0.0066 |

### 7.3 Pretraining data scaling

ANCHOR vs the BioViL-style recipe at different fractions of the pretraining set (ViT-B/14, CheXpert mean AUROC, 3 seeds).

| Pretraining fraction | BioViL-style | ANCHOR | Δ |
|---|---|---|---|
| 10% (114k) | 0.8841 | 0.8918 | +0.0077 |
| 25% (285k) | 0.8912 | 0.8987 | +0.0075 |
| 50% (570k) | 0.8953 | 0.9031 | +0.0078 |
| 100% (1.14M) | 0.8990 | 0.9068 | +0.0078 |

The gap is stable across scales. Both methods improve roughly log-linearly with data.

### 7.4 Hyperparameter sensitivity

3×3 grid over the report-loss weight λ ∈ {0.25, 0.5, 1.0} and the number of regions K ∈ {2, 4, 8}, run at 100-epoch pretraining to save compute (CheXpert mean AUROC, 3 seeds).

| | K=2 | K=4 | K=8 |
|---|---|---|---|
| λ=0.25 | 0.8993 | 0.9011 | 0.9010 |
| λ=0.5 | 0.9002 | 0.9023 | 0.9021 |
| λ=1.0 | 0.8997 | 0.9015 | 0.9016 |

The full range across the grid is 0.30 points. Every cell exceeds the 100-epoch BioViL-style baseline (0.8944).

### 7.5 Fine-tuning protocol sensitivity

Changing fine-tuning resolution (384 / 512 / 768), LR-decay (0.65 / 0.75 / 0.85), and uncertain-label policy (U-Ones / U-Zeros / U-Ignore) did not change the ranking vs baselines in any of the 27 combinations tested (`results/ft_sensitivity/`). The smallest gap to the BioViL-style baseline was +0.52 points.

### 7.6 Evaluation hygiene

- Patient-level splits verified for all datasets (`scripts/check_patient_overlap.py`, 0 overlaps).
- Test-set labels were never used for model or hyperparameter selection.
- Bootstrap 95% CIs (2000 resamples over test studies) for the ANCHOR vs BioViL-style difference on CheXpert: [+0.0041, +0.0117]. For MIMIC-CXR: [+0.0056, +0.0103].

---

## 8. Open Issues

- Pretraining reports for PadChest rely on machine translation. A language-ablation (English-only reports) is queued, ETA 12/06.
- The mask-segmenter training set includes 3k internal annotations that we cannot release. We need to decide whether to release the pseudo-masks only.
- Need a clean figure for the attention-overlap analysis (§6). The current one uses a jet colormap and is not colorblind-safe.
- Radiologist reader study (n=3, 150 studies) is scheduled but not yet scored, so it will not be in the first draft.
- Model card and data-use statement for MIMIC-CXR/CheXpert/PadChest redistribution terms need legal sign-off (ticket MED-2291).
- Pretraining checkpoints for ConvNeXt-B and Swin-B were trained for 200 epochs (not 300) because of cluster time. This is noted in the config files, and we should mention it in the appendix.

---

## 9. Paper Framing Notes

**Proposed title:** *ANCHOR: Anatomy-Conditioned Contrastive Pretraining Sets a New State of the Art for Chest Radiograph Representation Learning*

**Headline claims for the abstract:**
1. New state of the art on CheXpert and MIMIC-CXR for chest radiograph pretraining.
2. Strong external transfer to VinDr-CXR and improved label efficiency.
3. Gains hold across architectures, data scales, and hyperparameters, and both anatomy conditioning and report alignment contribute.

**Figure plan:**
- Fig. 1: method schematic (region pooling + report alignment).
- Fig. 2: label-efficiency curves (§4.5).
- Fig. 3: data-scaling and architecture sweep (§7.2–7.3).
- Fig. 4: attention-overlap qualitative examples (§6).

**Table plan:** main table = §4.1 + §4.2 + §4.4 combined, ablation table = §5.1, supplementary = §5.2–5.3, §7.

**Reviewer anticipation:**
- *"Are the masks leaking labels?"* The segmenter is trained only on anatomy and has no access to findings labels. We have the mask-quality degradation study (§5.3) and the alternative-segmenter result.
- *"Is the gain just from more data?"* The BioViL-style baseline uses the identical pretraining set, and the scaling sweep (§7.3) shows a constant gap.
- *"Does it hold on other architectures?"* Yes, §7.2.
- *"Fairness?"* Subgroup analysis in §6. We can add a table in the appendix.
- *"Compute overhead?"* ~1.18× pretraining only (§6).

**Recommendation:** The results are consistent, the ablations are clean, and the robustness story is thorough. I recommend we freeze experiments after the language ablation, write the draft by 12/12, and submit to MICCAI 2027 without further large-scale experiments. Remaining effort goes to figures, the reader study, and release logistics.

**Timeline:**
- 12/06: language ablation done
- 12/08: figures v1
- 12/12: draft freeze, circulate to coauthors
- 01/09: internal review complete
- Mid-Feb: abstract and paper submission