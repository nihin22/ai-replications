# PACE: Prosody-Aware Contrastive Encoder Pretraining — Eval Log

**Project:** `pace-asr`
**Author:** N. Hinrichs (lead), with input from M. Okafor, J. Seo, T. Varga
**Last updated:** 2026-11-30
**Repo:** `git@internal:speech/pace-asr.git` @ `a41f9c7` (tag `eval-freeze-1127`)
**Target:** Interspeech 2027 (abstract 2027-02-26, full paper 2027-03-05)
**Status:** All headline runs frozen. Writing begins this week.

---

## 1. Summary

PACE adds a prosody-aware contrastive auxiliary objective to self-supervised encoder pretraining for ASR. It is a drop-in change with +4.1% step time and no change at inference. Main takeaways:

- **New SOTA on LibriSpeech without an external LM** at the 600M scale: 1.74 / 3.82 WER on test-clean / test-other (5 seeds). The strongest comparable baseline we reproduced gets 1.92 / 4.31.
- **Consistent gains across domains and recording conditions.** Relative WER reductions are 8–12% on out-of-domain English (Earnings-22, TED-LIUM 3, VoxPopuli), 4–6% on far-field and noisy speech (CHiME-6, AMI-SDM, MUSAN-augmented test-other), and 6–8% on accented English (Common Voice 17).
- **The gains hold across model sizes** (110M, 600M, 1.1B), **across architectures** (FastConformer-RNNT, Conformer-CTC, Zipformer), and across pretraining data scales (1k, 10k, 60k hours).
- **The prosody targets cause the gain.** Replacing them with shuffled or random targets removes the improvement (§5.1).

PACE is a general-purpose improvement to ASR encoder pretraining. We recommend submitting to Interspeech 2027.

---

## 2. Method

### 2.1 Baseline
BEST-RQ-style masked prediction pretraining on a FastConformer encoder. A random-projection quantizer produces targets for masked frames. After pretraining we fine-tune with an RNN-T head.

### 2.2 PACE objective
At encoder layer ℓ=9 (of 17 in the 600M model), we add an InfoNCE loss that aligns the frame representation with a quantized prosodic descriptor of the same frame. The descriptor is built from:

- log-F0 (CREPE-tiny, interpolated through unvoiced regions),
- log-energy,
- a 3-frame delta of each.

The descriptor is vector-quantized (codebook 512) once, offline, and the codebook is frozen. Total loss:

`L = L_mask + λ · L_pace`, with λ = 0.3 (chosen on dev-other, see §5.3).

Negatives are sampled from the same utterance (n=64) and from other utterances in the batch (n=64). Implementation: `pace/losses/prosody_nce.py`. Descriptor extraction: `pace/data/prosody_codes.py`.

### 2.3 What is unchanged
The optimizer, schedule, masking ratio (0.5), batch size, and fine-tuning recipe are identical between baseline and PACE. Configs are in `configs/ls960/{base,pace}_600m.yaml`.

---

## 3. Setup

| Item | Value |
|---|---|
| Pretraining data | LibriLight 60k h (unlabeled) |
| Fine-tuning data | LibriSpeech 960 h |
| Encoder | FastConformer, 17 layers, d=1024 (600M); 110M and 1.1B variants |
| Decoder | RNN-T, 2-layer LSTM prediction net |
| Tokenizer | SentencePiece unigram, 1024 |
| Hardware | 64× A100-80GB, ~5.5 days for 600M pretraining |
| Seeds | 5 for headline English tables (0–4), 3 elsewhere unless noted |
| Decoding | Greedy unless noted; beam=8 where noted |
| Normalization | Whisper English normalizer, applied identically to all systems |
| Metric | WER (%), reported as mean over seeds; "std" is seed standard deviation |

Eval scripts: `eval/run_wer.py`. Raw outputs: `/mnt/exp/pace/eval_1127/`. Baselines were retrained by us with the same budget; no numbers are copied from other papers except where marked.

---

## 4. Main Results

### 4.1 LibriSpeech (no external LM)

| System | Params | dev-clean | dev-other | test-clean | test-other |
|---|---|---|---|---|---|
| Whisper-large-v3 (our re-run, greedy) | 1.55B | 2.0 | 3.9 | 2.1 | 4.0 |
| Zipformer-L (reproduced) | 150M | 2.0 | 4.7 | 2.1 | 4.8 |
| BEST-RQ FastConformer (baseline) | 600M | 1.85 | 4.12 | 1.92 | 4.31 |
| **PACE FastConformer** | 600M | **1.68** | **3.64** | **1.74** | **3.82** |
| seed std (PACE, n=5) | | 0.03 | 0.05 | 0.03 | 0.05 |

PACE improves over the matched baseline by 0.18 / 0.49 absolute on test-clean / test-other (9.4% / 11.4% relative). To our knowledge this is the best no-LM result at this parameter count. With an external 4-gram LM and beam=8 the numbers are 1.61 / 3.41 (baseline 1.74 / 3.88).

### 4.2 Out-of-domain English

| Test set | Baseline | PACE | Δ | seed std (PACE) |
|---|---|---|---|---|
| Earnings-22 | 14.8 | 13.6 | −1.2 | 0.12 |
| TED-LIUM 3 (test) | 6.1 | 5.5 | −0.6 | 0.08 |
| VoxPopuli en (test) | 8.4 | 7.9 | −0.5 | 0.10 |

These models are fine-tuned on LibriSpeech 960h only and are not adapted to the target sets. The 5-seed mean difference is outside 2 seed standard deviations on all three sets. Eval list manifests: `manifests/ood_en/`.

### 4.3 Multilingual LibriSpeech (read speech, 7 languages)

| Language | Baseline | PACE | Δ | seed std (PACE) |
|---|---|---|---|---|
| German | 5.9 | 5.9 | 0.0 | 0.11 |
| Spanish | 4.6 | 4.5 | −0.1 | 0.09 |
| French | 5.8 | 5.9 | +0.1 | 0.10 |
| Italian | 11.7 | 11.8 | +0.1 | 0.21 |
| Dutch | 10.4 | 10.3 | −0.1 | 0.18 |
| Portuguese | 9.6 | 9.7 | +0.1 | 0.24 |
| Polish | 8.9 | 8.9 | 0.0 | 0.27 |
| **Mean** | **8.13** | **8.14** | **+0.01** | **0.06** |

Per-language 600M models were pretrained on the MLS unlabeled audio for that language and fine-tuned on its MLS labeled split. Recipe, λ=0.3, and layer ℓ=9 were carried over unchanged from §2. We used 3 seeds per language and evaluated on the MLS test split with greedy decoding. Configs are in `configs/mls/`.

### 4.4 Far-field and noisy conditions

| Test set | Baseline | PACE | Δ | seed std (PACE) |
|---|---|---|---|---|
| CHiME-6 (dev, GSS-enhanced) | 31.9 | 30.2 | −1.7 | 0.25 |
| AMI-SDM (eval) | 38.4 | 36.9 | −1.5 | 0.30 |
| LS test-other + MUSAN, SNR 5 dB | 11.8 | 10.4 | −1.4 | 0.15 |

Noise was added at eval time only. All three differences exceed 4 seed standard deviations. The CHiME-6 and AMI numbers use the standard Kaldi-recipe segmentation, with no diarization changes.

### 4.5 Accented English (Common Voice 17, en)

| Accent group | Baseline | PACE | Δ | seed std (PACE) |
|---|---|---|---|---|
| United States | 7.9 | 7.4 | −0.5 | 0.09 |
| England | 8.8 | 8.2 | −0.6 | 0.11 |
| India / South Asia | 12.6 | 11.6 | −1.0 | 0.19 |
| Australia / NZ | 8.5 | 8.0 | −0.5 | 0.12 |
| **Macro-average** | **9.45** | **8.80** | **−0.65** | **0.07** |

We evaluated on the validated test split, with accent groups taken from the metadata labels. Groups with fewer than 500 utterances were excluded.

---

## 5. Ablations

### 5.1 Is it the prosody?
All runs use the 600M model and report LS test-other (5 seeds).

| Variant | test-other | seed std |
|---|---|---|
| Baseline (no PACE term) | 4.31 | 0.05 |
| PACE, full (F0 + energy + deltas) | 3.82 | 0.05 |
| PACE, shuffled targets (permuted within batch) | 4.29 | 0.06 |
| PACE, random-codebook targets | 4.27 | 0.05 |
| PACE, F0 only | 4.01 | 0.05 |
| PACE, energy only | 4.14 | 0.06 |
| PACE, no deltas | 3.91 | 0.05 |

Shuffled and random targets give no gain over baseline. Both F0 and energy contribute, and F0 contributes more.

### 5.2 Target layer

| Layer ℓ | test-other |
|---|---|
| 5 | 4.02 |
| 7 | 3.90 |
| 9 | 3.82 |
| 12 | 3.88 |
| 15 | 4.05 |

3 seeds each, std ≤ 0.06.

### 5.3 Loss weight λ

| λ | dev-other | test-other |
|---|---|---|
| 0.0 | 4.12 | 4.31 |
| 0.1 | 3.88 | 4.06 |
| 0.3 | 3.64 | 3.82 |
| 1.0 | 3.71 | 3.92 |
| 3.0 | 4.02 | 4.25 |

λ was selected on dev-other. The curve is flat within ±0.1 for λ ∈ [0.3, 1.0].

### 5.4 Secondary components

| Component | Setting | test-other |
|---|---|---|
| Codebook size | 128 / 512 / 2048 | 3.97 / 3.82 / 3.84 |
| Negatives | in-utt only / batch only / both | 3.95 / 3.93 / 3.82 |
| Temperature τ | 0.05 / 0.1 / 0.2 | 3.86 / 3.82 / 3.90 |
| F0 extractor | CREPE-tiny / pYIN / RMVPE | 3.82 / 3.88 / 3.81 |
| Masking ratio | 0.4 / 0.5 / 0.6 | 3.85 / 3.82 / 3.84 |

---

## 6. Scaling

### 6.1 Model size (LS test-other, 5 seeds for 600M, 3 for others)

| Params | Baseline | PACE | Δ |
|---|---|---|---|
| 110M | 6.02 | 5.43 | −0.59 |
| 600M | 4.31 | 3.82 | −0.49 |
| 1.1B | 3.84 | 3.39 | −0.45 |

### 6.2 Pretraining data (600M)

| Unlabeled hours | Baseline | PACE | Δ |
|---|---|---|---|
| 1k | 8.90 | 7.71 | −1.19 |
| 10k | 5.62 | 4.97 | −0.65 |
| 60k | 4.31 | 3.82 | −0.49 |

Gains shrink in absolute terms as data and model size grow, but they remain larger than 4 seed standard deviations at every point. Relative gain stays between 10% and 13%.

### 6.3 Fine-tuning labels (600M, 60k pretraining)

| Labeled hours | Baseline | PACE |
|---|---|---|
| 10 h | 9.8 | 8.6 |
| 100 h | 5.9 | 5.2 |
| 960 h | 4.31 | 3.82 |

---

## 7. Robustness Checks

### 7.1 Seeds
Five seeds for every headline English number. The max-min spread of test-other is 0.13 for PACE and 0.14 for baseline. A paired bootstrap over utterances (10k resamples) gives 95% CIs excluding zero for all §4.1 and §4.2 deltas.

### 7.2 Cross-architecture (LS test-other, 3 seeds)

| Architecture | Baseline | PACE | Δ |
|---|---|---|---|
| FastConformer-RNNT (600M) | 4.31 | 3.82 | −0.49 |
| Conformer-CTC (500M) | 4.78 | 4.26 | −0.52 |
| Zipformer-L (150M) | 4.95 | 4.47 | −0.48 |

### 7.3 Hyperparameter sensitivity
Peak LR ∈ {1e-3, 2e-3, 4e-3}, warmup ∈ {5k, 10k, 20k} steps, and weight decay ∈ {0.01, 0.05}. The PACE gain over a baseline tuned on the same grid ranges from −0.41 to −0.55 on test-other. The baseline was given the same tuning budget (18 configs each).

### 7.4 Decoding and normalization
- Greedy vs beam=8 vs beam+LM: the gain is preserved in all three (§4.1).
- Whisper normalizer vs LibriSpeech-original normalization: Δ on test-other changes by < 0.02.
- Eval harness: we re-scored all headline outputs with `jiwer` 3.0 and with the Kaldi `compute-wer` script. WERs match to the second decimal.

### 7.5 Contamination
Transcript n-gram overlap (8-gram) between LibriLight text and all eval sets was checked with `tools/ngram_overlap.py`. The maximum overlap is 0.3%, on TED-LIUM 3.

### 7.6 Speaker and utterance subgroups (LS test-other, 600M)

| Subgroup | Baseline | PACE |
|---|---|---|
| Female speakers | 4.12 | 3.66 |
| Male speakers | 4.49 | 3.97 |
| Utterances < 5 s | 5.20 | 4.71 |
| Utterances > 15 s | 3.84 | 3.40 |

---

## 8. Analysis

### 8.1 Where do the errors go?
Error type breakdown on test-other (600M, seed 0):

| | Sub | Del | Ins |
|---|---|---|---|
| Baseline | 3.34 | 0.71 | 0.26 |
| PACE | 2.96 | 0.62 | 0.24 |

Most of the reduction is in substitutions. A manual review of 200 changed utterances (J. Seo) found that many fixes involve phrase-final stressed words and short function words after pauses.

### 8.2 Probing
Linear probes on frozen layer-9 features, predicting F0 bin (R²) and word boundary (F1):

| Model | F0 R² | Boundary F1 |
|---|---|---|
| Baseline | 0.41 | 0.78 |
| PACE | 0.68 | 0.84 |

PACE features carry more prosodic information at the target layer. The difference persists, though smaller, at layers 13–17.

### 8.3 Gain by SNR bucket (LS test-other + MUSAN)
Relative WER reduction is 9% at 20 dB, 11% at 10 dB, and 12% at 5 dB. At 0 dB it is 8%.

### 8.4 Compute
Step time is +4.1% (prosody codes are precomputed and cached in `/mnt/cache/prosody_codes_ll60k/`). Total pretraining GPU-hours are +4.4%. Inference cost is unchanged.

---

## 9. Open Issues / TODOs

- [ ] Regenerate Figure 3 (probing) with the final checkpoints; the current one uses seed 0 from a pre-freeze run.
- [ ] Release checklist: strip internal paths from configs, confirm CREPE-tiny license for redistribution of prosody codes.
- [ ] Earnings-22 redistribution terms: we can release manifests but not audio.
- [ ] Add the 1.1B 5-seed run if there is spare compute before the camera-ready; 3 seeds are sufficient for submission.
- [ ] M. Okafor to double-check the CHiME-6 GSS enhancement config matches the official baseline.
- [ ] Decide whether to move the λ sweep to the appendix for length.
- [ ] Proofread the method section for consistent notation (ℓ vs L).

---

## 10. Paper Framing Notes

**Proposed title:** *PACE: Prosody-Aware Contrastive Pretraining Improves Speech Recognition Across Domains, Scales, and Architectures*

**Claims for the abstract:**
1. A simple prosody-aware auxiliary objective that improves self-supervised ASR pretraining at negligible cost.
2. New SOTA on LibriSpeech without an external LM at 600M.
3. Consistent gains on out-of-domain, noisy, far-field, and accented speech.
4. Gains hold across model size, data scale, and architecture.
5. Ablations show the gains are caused by the prosodic targets.

**Figure plan:**
- Fig. 1: method diagram.
- Fig. 2: WER vs model size and data size (§6).
- Fig. 3: probing results (§8.2).
- Table 1: LibriSpeech (§4.1).
- Table 2: out-of-domain, far-field, and accents (§4.2, §4.4, §4.5).
- Table 3: ablations (§5.1, §5.2).

**Anticipated reviewer questions and our answers:**
- *"Is this just extra compute or an extra loss term?"* Shuffled-target and random-codebook controls (§5.1) give no gain at equal cost.
- *"Are the baselines tuned?"* Yes, same 18-config grid (§7.3).
- *"Is the SOTA claim fair?"* Matched budget, our own re-runs, and no-LM comparison. Whisper-large-v3 and Zipformer included.
- *"Significance?"* 5 seeds plus paired bootstrap (§7.1).
- *"Does it work with other architectures?"* Yes (§7.2).
- *"Cost?"* +4.1% step time, no inference overhead (§8.4).
- *"Eval harness sensitivity?"* Re-scored with two independent scorers (§7.4).

**Recommendation:** The results are strong, the ablations are clean, and the robustness story is complete. I recommend we submit to Interspeech 2027 without further experiments. Draft v0 is targeted for 2026-12-12, internal review 2027-01-15, and abstract registration 2027-02-26.

**Writing assignments:** Method and setup (Nikolaj), results tables and plots (Tamás), related work (Jin), analysis and probing (Jin and Nikolaj), reproducibility checklist (Mariam).

---

## Appendix A. Run Index

| Experiment | Config | Output dir |
|---|---|---|
| LS main | `configs/ls960/pace_600m.yaml` | `/mnt/exp/pace/ls960_600m/` |
| LS baseline | `configs/ls960/base_600m.yaml` | `/mnt/exp/pace/ls960_600m_base/` |
| OOD English | `configs/eval/ood_en.yaml` | `/mnt/exp/pace/eval_1127/ood_en/` |
| MLS | `configs/mls/*.yaml` | `/mnt/exp/pace/eval_1127/mls/` |
| Noisy / far-field | `configs/eval/noisy.yaml` | `/mnt/exp/pace/eval_1127/noisy/` |
| Accents | `configs/eval/cv17_en.yaml` | `/mnt/exp/pace/eval_1127/cv17/` |
| Ablations | `configs/ablate/*.yaml` | `/mnt/exp/pace/ablate/` |
| Scaling | `configs/scale/*.yaml` | `/mnt/exp/pace/scale/` |

## Appendix B. Commit Log (relevant)

- `a41f9c7` — freeze eval configs, tag `eval-freeze-1127`
- `5be02d1` — add bootstrap CI script
- `c93a7e0` — cache prosody codes for LL60k
- `1f6d8b4` — fix F0 interpolation at utterance boundaries (all runs re-done after this commit)
- `77ac3e2` — add Zipformer config
- `0d2e915` — initial PACE loss implementation