# Sentinel-VLM technical report: a multispectral VLM on DFC2020 (DOFA + SmolLM2)

Hobglobin · December 2026 · Research use only (see [LICENSE](../LICENSE))

## Summary

A vision-language model that reads Sentinel-1 radar and all 13 Sentinel-2 bands scores **0.762 micro F1** on the DFC2020 test set (5,128 scenes) for multi-label land-cover questions, and 0.705 on validation. That is about 2 points above a linear probe on the same features and labels, and far above SmolVLM2 zero-shot on true-colour images (0.091 on validation).

The model feeds frozen DOFA ViT-B features (49 tokens per scene) through a small MLP projector into SmolLM2-1.7B, the language model inside SmolVLM2-2.2B-Instruct. It was trained on 60,000 SEN12MS patches with template-generated captions and question-answer conversations, and scored on the original DFC2020 high-resolution labels.

Three findings matter most:

- **Training-label resolution was the largest lever.** Coarse 500 m MODIS labels taught the model that Shrubland and Barren cover whole patches (median 79% and 100% when present), while in DFC2020 they are small fractions (10% and 15%). Relabelling the same patches with 10 m ESA WorldCover lifted the linear probe by 9.5 points and the VLM's Shrubland F1 from 0.19 to 0.34.
- **The model learns the classes, not the question wording.** On question phrasings held out of training, scores stay within 0.5 points of in-training phrasings in every run.
- **Over-answering "yes" is the main open problem.** The best model says yes to an absent class 12.9% of the time on test (16.5% on validation), and its dominant-class average accuracy is about 0.52, below the more conservative MODIS-trained runs.

Checkpoints and all development decisions used the 986-scene DFC2020 validation split. The 5,128-scene test split was scored once per final model, after every choice was fixed; both are reported.

## Goals and scope

The question was whether a small open VLM can answer land-cover questions from multispectral and SAR imagery, instead of the RGB composites general VLMs are built for. DFC2020 was the benchmark because its labels are high-resolution and semi-manually annotated, unlike most large Earth-observation label sets.

Four choices were fixed up front:

- **Encoder:** DOFA ViT-B, which accepts any set of bands via wavelength-conditioned patch embedding, so all 15 channels go in at once.
- **Language model:** SmolLM2-1.7B from SmolVLM2-2.2B-Instruct; SmolVLM2's SigLIP image encoder is not used.
- **Budget:** one RTX PRO 6000 (96 GB) and roughly 10–14 GPU hours for the full plan.
- **Scoring:** structured likelihood scoring rather than parsing free text, so results do not depend on answer formatting.

This report covers data preparation, baselines B0 and B1, and the main model (Stage 1 and Stage 2), run three times with different training labels. Not done: baseline B2 (SmolVLM2 fine-tuned on RGB), optional Stage 3 (partial DOFA unfreezing), the ablations (S2 only vs S1+S2, token count, LoRA, encoder choice, learning curve), the cloudy-scene test on SEN12MS-CR and a larger language model.

## Model architecture

The model passes 49 DOFA tokens per scene through a two-layer MLP into SmolLM2-1.7B; only the projector and the language model are trained.

```text
+--------------------------------------------------------------+
|  Sentinel-1 (VV, VH)  +  Sentinel-2 (13 bands)               |
|  15 channels, 256 x 256 px                                   |
+--------------------------------------------------------------+
                                |  per-band standardisation, resize to 224 px
                                v
+--------------------------------------------------------------+
|  DOFA ViT-B/16                                     [frozen]  |
|  wavelength-conditioned patch embedding                      |
+--------------------------------------------------------------+
                                |  196 x 768 tokens
                                v
+--------------------------------------------------------------+
|  2 x 2 average merge                  [cached once to disk]  |
+--------------------------------------------------------------+
                                |  49 x 768 tokens
                                v
+--------------------------------------------------------------+
|  MLP projector                       [trained, 5.8M params]  |
|  LayerNorm -> 768 to 2048 -> GELU -> 2048 to 2048            |
+--------------------------------------------------------------+
                                |  49 x 2048 image embeddings
                                v
+--------------------------------------------------------------+
|  [ms_start] 49 image embeddings [ms_end]  +  question text   |
+--------------------------------------------------------------+
                                |
                                v
+--------------------------------------------------------------+
|  SmolLM2-1.7B                          [trained in Stage 2]  |
|  LlamaForCausalLM, from SmolVLM2-2.2B-Instruct               |
+--------------------------------------------------------------+
                                |
                                v
                           answer text
```

DOFA is never run during training: its merged tokens are computed once and read from disk, which makes Stage 1 and Stage 2 language-model-only workloads. The projector's output is calibrated at initialisation to the RMS of the text embeddings (0.069), and two learned vectors mark the start and end of the image block, so the vocabulary is unchanged. Swapping in a larger language model only changes the projector's output width, for example 2048 to 4096.

## Data

Training used 60,000 SEN12MS patches; evaluation used the original full-scene DFC2020 release with its high-resolution labels, not the GFM-Bench copy.

### Sources

| Dataset | Use | Size | Source |
| --- | --- | --- | --- |
| SEN12MS | Training patches (S1, S2, land-cover labels) | 180,662 patches, 252 regions, 4 seasons; 295 GB compressed | mediaTUM (m1474000) |
| DFC2020, original release | Validation (986 scenes) and test (5,128 scenes) | 256 × 256 px, 10 m, high-res labels in classes 1–10 | IEEE DataPort (contest release) |
| ESA WorldCover 2021 v200 | 10 m relabelling of SEN12MS (run 3) | Read per region from public cloud-optimized files | AWS `esa-worldcover` bucket |

### DFC2020 source finding

The `GFM-Bench/DFC2020` copy on Hugging Face is unsuitable for this evaluation. Its labels are the 4-band MODIS IGBP product at 500 m, and its scenes are cut into nine overlapping 96 px crops.

The evaluation therefore uses the original-format release, which carries the high-resolution `dfc_*` label rasters. During development these files came from a community re-upload whose pixel values were checked against the GFM-Bench crops and match exactly; this repository's scripts read the official release from IEEE DataPort instead. Splits follow the plan: the 986 original validation scenes for model selection, the 5,128 original test scenes for final numbers only. Savanna and Snow/Ice cover zero pixels in both splits, so evaluation scores the other 8 classes.

### Preprocessing

- **Sentinel-2:** digital numbers divided by 10,000 and clipped to [0, 1].
- **Sentinel-1:** VV and VH clipped to [−25, 0] dB.
- **Normalisation:** per-band mean and standard deviation from 3,000 training patches, applied at load time together with a bilinear resize from 256 to 224 px.
- **Storage:** one FP16 memory-mapped array per split (60,000 × 15 × 256 × 256, about 118 GB), instead of the planned WebDataset shards, for random access on a single NVMe machine.
- **Per-patch facts:** class fractions, NDVI, NDWI and NDBI statistics, mean VV, VH and VV−VH, season and region.

### Training labels: three versions

The same pipeline was run with three label versions. Each run selected its own 60,000 training patches plus 3,000 internal-validation patches from 25 held-out regions (10% of regions, stratified by season), with rare classes up-weighted and a per-region cap.

| Version | Labels | Savanna handling | Selection pool |
| --- | --- | --- | --- |
| Run 1: MODIS | SEN12MS IGBP band, official IGBP→DFC mapping | Kept as a class | 180,662 |
| Run 2: no savanna | Same, DFC2020 baseline `no_savanna` convention | Patches >20% savanna dropped; remaining savanna pixels unlabelled | 118,520 |
| Run 3: WorldCover | ESA WorldCover 2021, 10 m | None exists | 180,662 |

The WorldCover mapping is tree→Forest, shrub→Shrubland, grass→Grassland, crop→Cropland, built→Built-up, bare→Barren, snow→Snow/Ice, water→Water, herbaceous wetland→Wetland. Mangroves were mapped to Wetland and moss/lichen to Grassland; both are rare. WorldCover water correlates with optically visible water (NDWI > 0.2) at r = 0.975 across 60,000 patches, which confirms the labels are aligned with the imagery.

### Text generation

Captions and questions come from a template bank written in code: 169 core question phrasings in 8 types, 1,690 surface forms with prefixes. About 14% of core phrasings are held out of training to test generalisation.

- **Per patch:** two single-turn captions and one packed question-answer conversation.
- **Question types:** dominant class, list of classes, yes/no presence, which of two classes is larger, percentage range, urban or rural, season.
- **Presence balance:** run 1 asked 2 yes and 2 no questions per conversation. Runs 2 and 3 asked 2 yes and 3 no, choosing absent classes in proportion to how common they are, so the model is asked about plausible confusions rather than snow.
- **Fixed answer openings:** every answer starts with a fixed token (the class name, Yes/No, Urban/Rural), which the scorer relies on.

A class counts as present at ≥ 5% of the patch and absent below 1%; the 1–5% band is never asked about.

## Training

Each run took about 1.5 GPU hours: 20 minutes of projector alignment, then 66–85 minutes of full fine-tuning with early stopping on DFC2020 validation micro F1.

| Setting | Stage 1: projector alignment | Stage 2: instruction tuning |
| --- | --- | --- |
| Trainable | Projector only (5.8M parameters) | Projector + full language model (1,818M) |
| Data | Captions: 120,000 conversations | Captions + QA: 180,000 conversations |
| Epochs / steps | 2 epochs, 1,876 steps | Up to 3 epochs, 8,439 steps |
| Effective batch (micro-batch) | 128 (64) | 64 (16) |
| Learning rate | 1e-3 | 1e-5 language model, 2e-5 projector |
| Schedule | Cosine, 3% warmup | Cosine, 3% warmup |
| Selection | Last step | Best DFC2020 val micro F1, checked every 500 steps; patience 4 checks |

Shared settings: AdamW (β = 0.9, 0.95, no weight decay), gradient clipping at 1.0, FP32 master weights with BF16 autocast, PyTorch SDPA attention, no gradient checkpointing. Batches are padded and grouped by length; the planned FlashAttention packing, Liger kernels and `torch.compile` were not needed at these sequence lengths. Loss is computed only on assistant answer tokens.

| Run | Stage 1 | Stage 2 | Best step | Notes |
| --- | --- | --- | --- | --- |
| Run 1: MODIS | 19 min | 66 min | 3,000 | Early stop at 5,000 |
| Run 2: no savanna | 20 min | 75 min | 3,500 | Early stop at 5,500 |
| Run 3: WorldCover | 21 min | 85 min | 6,000 | Best validation micro F1 at step 6,000 |

Run 3's step 6,000 checkpoint is its final model and the released one; its checks from step 5,000 to 6,000 scored between 0.701 and 0.705 micro F1. A smoke test of Stage 2 at micro-batch 16 peaked at 16.6 GB before optimizer state; full-run peak memory was not logged.

## Evaluation protocol

Every model is scored from its probabilities in a single forward pass per question, never from parsed free text, on 8 DFC2020 classes: Forest, Shrubland, Grassland, Wetland, Cropland, Built-up, Barren and Water.

**Targets.** From each 256 × 256 high-resolution label raster, a class is present if it covers at least 5% of pixels; the dominant class is the one with the most pixels.

**Presence.** The model is asked the canonical question "Is there any {class} in this image?" for each class. P(yes) is the softmax over the " Yes" and " No" tokens at the first answer position, and the class counts as present when P(yes) > 0.5 unless stated otherwise.

**Dominant class.** The model is asked "What is the dominant land cover in this image?" and each of the 8 class names is scored by the summed log-probability of its tokens as the start of the answer. The highest-scoring name is the prediction.

| Metric | Definition |
| --- | --- |
| Micro F1 | F1 over all (scene, class) presence decisions pooled; main multi-label number |
| Macro F1 | Mean of per-class presence F1; weights rare classes equally |
| Exact match | Share of scenes where all 8 presence decisions are right |
| Hallucination rate | False positives ÷ all absent (scene, class) pairs |
| Dominant AA | Mean per-class recall of the dominant class; main dominant-class number |
| Dominant OA | Share of scenes whose dominant class is right |

**Unseen phrasings.** The same metrics are also computed with one presence and one dominant-class phrasing from the held-out 14% of templates.

**Baselines.**

- **B0, zero-shot:** SmolVLM2-2.2B-Instruct on a percentile-stretched B4/B3/B2 true-colour image at 384 px, without image splitting. It uses the same Yes/No scoring, and its dominant-class prompt lists the 8 options.
- **B1, linear probe:** the DOFA tokens mean-pooled to 768 dimensions, a LayerNorm and two linear heads: multi-label (binary cross-entropy) and dominant class (cross-entropy). It is trained on each run's training patches for 30 epochs, with the epoch chosen on DFC2020 validation micro F1.

The DFC2020 validation split has an unusual class mix: Water dominates 36% of scenes and Wetland 18%, against Forest 30%, Cropland 24% and Water 23% in the test split. Validation-based selection can therefore favour water-related classes.

## Results

Run 3 (WorldCover labels) has the best presence scores on both splits: 0.762 micro F1 on test and 0.705 on validation. The MODIS-trained runs answer "yes" less often and have higher dominant-class average accuracy. The table below is validation; test results follow it.

| Model (DFC2020 val, threshold 0.5) | Micro F1 | Macro F1 | Exact match | Hallucination | Dominant OA | Dominant AA |
| --- | --- | --- | --- | --- | --- | --- |
| B0: SmolVLM2 zero-shot, RGB | 0.091 | 0.049 | 0.006 | 0.3% | 0.074 | 0.144 |
| B1: linear probe, MODIS labels | 0.577 | 0.476 | 0.348 | 4.7% | 0.558 | 0.414 |
| B1: linear probe, no-savanna labels | 0.587 | 0.491 | 0.296 | 6.7% | 0.593 | 0.448 |
| B1: linear probe, WorldCover labels | 0.682 | 0.573 | 0.327 | 13.2% | 0.651 | 0.515 |
| Run 1: VLM, MODIS (step 3,000) | 0.678 | 0.593 | **0.352** | 10.8% | 0.635 | 0.474 |
| Run 2: VLM, no savanna (step 3,500) | 0.663 | 0.552 | 0.301 | 9.2% | **0.674** | **0.526** |
| Run 3: VLM, WorldCover (step 6,000) | **0.705** | **0.644** | 0.323 | 16.5% | 0.655 | 0.512 |

VLM validation figures are from the check logged during training (`results/*/stage2_log.jsonl`); the standalone re-evaluations in `results/*/eval_val.json` agree to within 0.003.

**Zero-shot is not usable.** B0 says No to almost everything; only Water reaches a non-trivial F1 (0.35), and its dominant-class accuracy is below the 12.5% chance level. Some of this may be prompt and answer-format bias in the base model, so B0 is a lower bound rather than a precise number.

**The VLM beats the linear probe on the same labels.** On every label version the fine-tuned VLM is ahead of B1 on micro F1 (+2.3 to +10.1 points) and macro F1 (+6.1 to +11.7 points). Part of B1's gap is that it sees only a mean-pooled vector, while the VLM attends over 49 spatial tokens.

**Label changes move both models the same way.** Dropping savanna raised dominant-class AA for both B1 (+3.4) and the VLM (+5.2). WorldCover raised micro F1 for both (B1 +9.5 over no-savanna, VLM +4.2) and raised hallucination for both.

**Unseen question phrasings cost almost nothing.** Micro F1 on held-out phrasings was 0.673 for run 1 and 0.657 for run 2, against 0.678 and 0.662 on the canonical phrasing at the same checkpoints. Run 3 scored 0.706 on held-out phrasings against 0.705 canonical, and 0.758 against 0.762 on test.

### Test set

On the 5,128 test scenes, run 3 leads every presence metric, while runs 1 and 2 keep their lead on dominant-class accuracy and false "yes" answers.

| DFC2020 test | B1 MODIS | B1 WorldCover | Run 1 MODIS | Run 2 no savanna | Run 3 WorldCover |
| --- | --- | --- | --- | --- | --- |
| Micro F1 | 0.570 | 0.740 | 0.707 | 0.659 | **0.762** |
| Macro F1 | 0.441 | 0.578 | 0.572 | 0.529 | **0.647** |
| Exact match | 0.261 | 0.395 | 0.328 | 0.273 | **0.439** |
| Hallucination | **1.9%** | 10.3% | 5.9% | 5.9% | 12.9% |
| Dominant OA | 0.747 | 0.738 | 0.750 | **0.757** | 0.733 |
| Dominant AA | 0.525 | 0.480 | 0.545 | **0.556** | 0.523 |

Run 3's test presence F1 by class: Water 0.95, Built-up 0.84, Forest 0.83, Cropland 0.77, Grassland 0.74, Shrubland 0.48, Wetland 0.33, Barren 0.25. Against run 1, Shrubland rises from 0.21 to 0.48 and Barren from 0.08 to 0.25, confirming the label-resolution finding on unseen data. The WorldCover-trained models gain about 6 points of micro F1 from validation to test, run 1 gains 3, and run 2 and the MODIS probe change by under 1. A likely reason is that the test split has more Forest and Cropland and fewer Water and Wetland scenes.

## Analysis

### Presence threshold

The 0.5 cutoff on P(yes) is too strict: a threshold near 0.15–0.2 raises micro F1 by up to 3.4 points, at the cost of more false positives.

Thresholds were chosen on one random half of the validation scenes and scored on the other half, repeated 20 times, so these are honest estimates rather than in-sample fits.

| Presence, DFC2020 val | Micro F1 | Macro F1 | Hallucination |
| --- | --- | --- | --- |
| Run 1 at 0.5 | 0.678 | 0.593 | 10.7% |
| Run 1, one global threshold | 0.677 | 0.605 | 14.4% |
| Run 1, one threshold per class | 0.694 | 0.657 | 18.4% |
| Run 2 at 0.5 | 0.662 | 0.551 | 9.2% |
| Run 2, one global threshold | 0.685 | 0.601 | 16.0% |
| Run 2, one threshold per class | 0.696 | 0.635 | 16.0% |

The models are under-confident on classes that are present but small, so the best operating point trades hallucination for recall. With thresholds tuned, runs 1 and 2 detect classes equally well; run 3 reaches 0.704 micro F1 with one global threshold and 0.722 with per-class thresholds, at 16.9% and 17.6% hallucination. The standard deviation of micro F1 across the 40 splits was 0.006–0.009.

### Weak classes and label resolution

Shrubland and Barren failed under MODIS labels because those labels show them only as whole-patch blobs, while DFC2020 shows them as small fractions.

| Median share of a patch when the class is present | SEN12MS, MODIS 500 m | SEN12MS, WorldCover 10 m | DFC2020 val, high-res |
| --- | --- | --- | --- |
| Shrubland | 79% | 22% | 10% |
| Barren | 100% | 38% | 15% |
| Water | 92% | 29% | not computed |

Three observations support this diagnosis for run 2:

- **The model never says yes to small Shrubland.** Median P(yes) for Shrubland is 0.02 on scenes where it is present, and 22 of 37 Shrubland-dominant scenes are called Grassland.
- **The classes are learnable.** On the internal SEN12MS validation regions, whose labels match training, Shrubland F1 is 0.49 against 0.12 on DFC2020.
- **Thresholds cannot rescue it.** No cutoff helps a class whose probability stays near zero.

With WorldCover labels, Shrubland presence F1 rose to 0.34 (run 1: 0.19) and Barren to 0.36 (run 1: 0.22). Wetland F1 rose to 0.60, but Wetland as the dominant class is almost never recognised (recall 0.02). WorldCover counts only herbaceous wetland, which covers 3.8% of SEN12MS patches.

Presence F1 by class at each run's best checkpoint (DFC2020 val, 986 scenes, threshold 0.5):

| Class | Run 1: MODIS | Run 2: no savanna | Run 3: WorldCover |
| --- | --- | --- | --- |
| Forest | 0.61 | 0.59 | 0.60 |
| Shrubland | 0.19 | 0.12 | **0.34** |
| Grassland | 0.71 | 0.73 | 0.74 |
| Wetland | 0.51 | 0.53 | 0.60 |
| Cropland | 0.76 | 0.72 | 0.77 |
| Built-up | 0.80 | 0.74 | 0.80 |
| Barren | 0.22 | 0.05 | **0.36** |
| Water | 0.95 | 0.94 | 0.95 |

Run 2's drop in Barren F1 to 0.05 is unexplained: its filter kept 98% of Barren-present patches, and with only 85 Barren-present validation scenes the drop may be noise. WorldCover lifts Barren above both MODIS runs.

### Hallucination

WorldCover labels mark Forest as present in 68% and Grassland in 70% of SEN12MS patches, against 22% and 34% under MODIS. Training then rewards answering yes, which explains why hallucination rose with WorldCover for both the VLM (9.2% to 16.5%) and B1 (6.7% to 13.2%). Asking 3 no questions for every 2 yes questions in runs 2 and 3 did not offset it; during run 2's training, hallucination moved between 3% and 9% from one check to the next.

## Engineering notes

The whole study used about 6 GPU hours on one RTX PRO 6000, well inside the plan's 10–14 hour budget; the longest waits were downloads and CPU preprocessing.

| Step | Wall time | Notes |
| --- | --- | --- |
| SEN12MS download, 295 GB | ~70 min | FTP capped at ~20 MB/s per connection; switching to 14 parallel byte-range connections raised throughput from 57 to 156 MB/s |
| SHA-512 check of 12 archives | ~10 min | All matched the published checksums |
| Patch extraction per run | 14–18 min | Streams the tar.gz archives once; 8 archives in parallel |
| DOFA feature cache per run | ~1 min | About 69,000 scenes at 224 px |
| WorldCover relabelling, 180,662 patches | 79 s | One window per region, read over HTTP range requests |
| B1 linear probe per run | <1 min | |
| Stage 1 + Stage 2 per run | 85–115 min | |
| B0 zero-shot, 986 scenes | ~17 min | 16 forward passes per batch of 32 |

**Orchestration.** Each run is a resumable driver (`reproduce.sh` in this repository) launched with `setsid nohup`, so it survives a session disconnect. Every finished step leaves a marker file; a restarted driver skips completed steps, and a failed step stops the run before later steps can use bad data.

Issues found and fixed along the way:

- **Wrong benchmark labels:** the GFM-Bench DFC2020 copy uses 500 m MODIS labels; replaced with the original release and verified pixel-identical.
- **Prompt format:** the hand-built sequence had a stray space and a doubled newline compared with SmolVLM2's chat template; fixed and checked token for token.
- **Model loading:** transformers 5 renamed `torch_dtype` to `dtype`; the SmolVLM2 text tower is lifted into a plain `LlamaForCausalLM` and loads cleanly.
- **Checkpoint precision:** the first save routine cast FP32 master weights to BF16 in place; replaced with a BF16 copy of the state dict.
- **Missing Python headers:** text generation triggers a Triton compile that needs `Python.h`; if your Python lacks development headers, point `C_INCLUDE_PATH` at a Python 3.12 include directory.
- **DOFA SAR input:** confirmed from the torchgeo source that the DOFA v1 weights expect `[3.75, 3.75]` as placeholder wavelengths for VV and VH.
- **Orphaned downloads:** stopping the first segmented downloader left retry loops that restarted their connections; stopped them before relaunching detached.

## Limitations

Validation numbers are optimistic because the same 986 scenes picked the checkpoints; test numbers come from a single scoring of each final model. Differences under about 2–3 points between runs are within checkpoint-to-checkpoint noise.

- **Splits disagree on the trade-off.** Run 3 wins presence on both splits, but on test the MODIS runs have higher dominant-class AA (0.545–0.556 against 0.523) and under half its hallucination rate (5.9% against 12.9%).
- **Noisy validation signal.** Micro F1 moved by ±2–3 points between consecutive checks of the same run. Run 3's lead over run 1 (+2.7 micro F1) is near that range; its macro F1 lead (+5.1) is clearer.
- **Skewed validation mix.** Validation is water- and wetland-heavy, unlike the test split, and only 37 Shrubland-dominant and 23 Barren-dominant scenes back those classes' dominant-class recall.
- **Single seed.** Each configuration was trained once.
- **Label time gap.** WorldCover is from 2021 and the SEN12MS imagery from 2016–17, so land-cover change between them is label noise. Its mangrove and moss/lichen mappings are judgement calls.
- **Captions not fact-checked.** Run 3's 50 validation and 50 test captions were generated but have not been checked by hand against the labels.
- **Savanna in captions.** Run 1's 50 validation captions mentioned savanna, a class absent from DFC2020, in 18 cases; runs 2 and 3 mentioned it in none.
- **Zero-shot baseline is a floor.** B0 may be held back by its prompt and answer format rather than lack of knowledge.
- **Template text.** All training text is template-generated from patch statistics, so the model has seen no natural human questions.

## Next steps

With test results in, the next step is reducing false "yes" answers without losing run 3's gains on the weak classes.

1. **Fact-check captions:** check run 3's 100 sample captions (50 validation, 50 test) by hand against the labels.
2. **Tuned thresholds on test:** apply run 3's validation-tuned per-class thresholds to its saved test scores and report them beside the 0.5 numbers.
3. **Reduce hallucination:** weight the loss on No answers, or calibrate P(yes) per class with temperature scaling on the internal SEN12MS validation set so the DFC2020 split stays untouched.
4. **Strengthen weak classes:** oversample patches where Wetland, Barren or Shrubland cover 5–30%, and consider mapping WorldCover mangroves to Forest instead of Wetland.
5. **Ablations on run 3's setup**, about 20–30 minutes each on 20% of the data: S2 only vs S1+S2, 49 vs 196 tokens, full fine-tuning vs LoRA r = 64, and a learning curve over 20%, 40% and 100% of patches.
6. **Remaining baselines and scale:** B2 (SmolVLM2 fine-tuned on RGB) to isolate the value of the multispectral input, the SEN12MS-CR cloudy-scene test, and a larger language model with a 4096-wide projector on the same cached features.
7. **Change detection:** the [demo](../demo/README.md) compares two single-date answers to flag forest loss and gain; a model trained on pairs of dates is the natural next step for that use.

## Appendix: reproduction

Environment: Python 3.12 with PyTorch 2.11 (CUDA 12.8), transformers 5.27, torchgeo 0.10.1, PEFT 0.22 and rasterio; exact versions are in [`requirements.txt`](../requirements.txt).

### Code

| Path | Purpose |
| --- | --- |
| `eo_vlm/common.py` | Classes, IGBP→DFC mapping, band wavelengths, per-patch facts |
| `eo_vlm/templates.py` | Template bank and fact-to-text generation |
| `eo_vlm/model.py` | Projector, language-model loading, `Formatter` (single source of tokenisation) |
| `eo_vlm/evaluate.py` | Structured scoring and metrics |
| `scripts/01_index_sen12ms.py` … `06_cache_dofa.py` | Data pipeline: index, select, extract, text, DFC2020 prep, DOFA cache |
| `scripts/07_worldcover_labels.py` | WorldCover relabelling |
| `scripts/train.py` | Stage 1 and Stage 2 (options: `--subset`, `--lora`, `--feats-suffix`) |
| `scripts/eval_dfc.py`, `scripts/analyze.py` | Evaluation, threshold and weak-class analysis |
| `scripts/baseline_b0_zeroshot.py`, `scripts/baseline_b1_linear.py` | Baselines |
| `scripts/download_sen12ms.sh` | Resumable, checksum-verified SEN12MS download |
| `reproduce.sh` | Resumable driver for all three runs (`LABELS=worldcover|nosav|modis`) |

### Outputs

Each run writes its checkpoint to `runs/<labels>/s2/best` and its logs to `logs/`. The metrics and logs from the runs reported here are in [`results/`](../results): `run1_modis`, `run2_nosav` and `run3_worldcover` (training arguments, Stage 2 log, validation and test evaluations, threshold analysis, sample captions), and `baselines/` for B0 and B1.

### Commands

```bash
# Full run 3 from raw data (resumable; skips finished steps)
LABELS=worldcover setsid nohup ./reproduce.sh >> logs/reproduce_worldcover.log 2>&1 < /dev/null &

# Score a saved checkpoint on validation, with 50 sample captions
python scripts/eval_dfc.py --ckpt runs/worldcover/s2/best --split val --proc data/proc_worldcover --captions 50
python scripts/analyze.py --ckpt runs/worldcover/s2/best --proc data/proc_worldcover

# Final test-set numbers (run once, after the configuration is fixed)
python scripts/eval_dfc.py --ckpt runs/worldcover/s2/best --split test --proc data/proc_worldcover
```
