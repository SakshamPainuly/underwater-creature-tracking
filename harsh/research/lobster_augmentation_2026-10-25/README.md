# Underwater and lobster augmentation: research audit

Research date: 25 October 2026. Purpose: find training-time augmentation methods that could improve lobster
**detection** on our footage, with priority on any lobster-specific work. Companion to
[`../lobster_enhancement_2026-09-22/`](../lobster_enhancement_2026-09-22/README.md), which covers image
*enhancement* (preprocessing) and is not repeated here.

**Decision: test two new augmentation arms against the raw baseline. (1) Context-matched lobster box-crop pasting.
(2) Physics-based water-type colour augmentation. Keep enhancement-as-augmentation (already planned) as the
third arm. No method has been shown to work on our data. Every claim below is about other people's datasets.**

[Paper-by-paper catalogue](CATALOGUE.md) and a [machine-readable catalogue](catalogue.json) accompany this file.
30 sources: 10 read in depth (full text, key sections, or audited in the September folder), the rest from abstracts
or search excerpts. Each entry says which. No PDFs were stored; every entry links to a reading source.
`build_catalogue.py` regenerates CATALOGUE.md from the JSON. This is a targeted evidence map, not a systematic review.

## What our data needs from augmentation (measured on canonical-v2)

| Fact | Value | Why it matters |
|---|---|---|
| Train images / boxes | 1,371 / 4,233 | Already far larger than the lobster papers (Mahmood: 187 real train images). Expect smaller gains than theirs. |
| Median box size | ~165 px at 1920 wide; no COCO-small boxes | Small-object tricks (tiling, small-object copy-paste) are not needed. |
| Audit-confirmed empty train frames | 94, from **6 of 31** train deployments (sites SUB1 33, HERR 30, MACK 19, CHOR 12) | This is the only clean background pool for pasting. ALRA, SUB6 and SHRI have no empty frames. |
| Condition tags, train | dark 314, low_contrast 322, red_lit 110, border_heavy 136, crowded 178 | Colour/brightness variation is real and large. |
| Condition tags, holdout val | dark 98, low_contrast 89, crowded 6, **red_lit 0** | A red-lit effect **cannot** be measured on holdout val. It needs the 5-fold CV. |
| Labels | systematically incomplete (audit: 39 of 90 sampled labelled frames had unboxed lobsters) | Pasting onto labelled frames is safe. Treating unlabelled frames as backgrounds is not. |
| Baseline recipe | Ultralytics defaults on (HSV jitter, flips, mosaic, scale/translate) | Every arm must be compared against this, not against "no augmentation". |

## Ranked decision

| Order | Arm | Evidence (other datasets) | Main risk here | Effort / T4 cost |
|---|---|---|---|---|
| 1 | **Context-matched box-crop pasting** | Lobster parts pasted onto seabed: mAP50 21.0 → 46.9–51.1 (Mahmood 2020). Box crops on matched substrate: YOLOv5 test AP50 0.452 → 0.470; **random backgrounds hurt** (0.437) (McEver 2022). | Small, unbalanced background pool; crops carry their own background. | Medium code, one extra model |
| 2 | **Physics water-type colour augmentation** | Style-transferred water types: unseen-type mAP 16.4 → 30.6, in-domain only 56.5 → 58.6 (Liu 2020, WQT). | Gains were measured on *synthetic* target domains. Colour can become a shortcut. | Low code, one extra model |
| 3 | **Enhancement-as-augmentation** (`fusion_mild` copies mixed into train, test on raw) | mAP50 0.847 → 0.874 (Saleem 2026). Single run, possible tile leakage. | Doubles train size at the same epoch budget. | Already planned (HANDOFF §10.5) |
| 4 | Default-augmentation strength sweep (HSV, mosaic, scale) | No underwater study isolates these cleanly. | Many small arms; compute. | Cheap control (HANDOFF §10.6) |
| Defer | Diffusion generation (ULGF; SD-LoRA + ControlNet) | +4.2 AP50 on rare deep-sea classes (Sci. Rep. 2026). | Heavy compute, new failure modes. | Too heavy for a T4 now |
| Skip | GAN synthesis, marine snow, RoIMix, noise injection | Mixed, absent or detector-specific evidence (see catalogue). | — | — |

These rankings are project-specific judgments, not published rankings.

## Lobster-specific evidence

Only **one** lobster paper tests augmentation. No paper tests augmentation for American lobster in in-situ video.

**Mahmood et al. 2020, Western rock lobster (ICES J. Mar. Sci. 77(4):1308–1317). Full text.**
237 annotated stereo seabed images (1360×1024, ~2 m range), 187 train / 50 test. Antennae and bodies were segmented
by hand, then randomly placed, scaled and rotated on Benthoz15 seabed backgrounds with Poisson blending
("Synthetic Parts Data"). YOLOv3 mAP50:

| Training data | mAP50 |
|---|---:|
| Real only | 21.0 |
| Real only + standard augmentation | 22.8 |
| Synthetic only | 2.1 |
| Real + 500 antennae crops | 48.7 |
| Real + 1,000 synthetic | 46.9 |
| Real + 500 synthetic (Table 3) | **51.1** |
| 50 real + 250 synthetic | 33.4 |
| 50 real + 1,000 synthetic | 11.9 (worse than real only, 17.1) |

What transfers: pasting *parts* (antennae) helps with occluded lobsters, and more synthetic data is not always better.
What does not transfer: their baseline is very weak (21 mAP from 187 images); ours is much stronger. Single region,
50-image test set, no significance testing; Table 1 and Table 3 disagree on the best configuration.

**Burguera et al. 2024, Norway lobster (ICES J. Mar. Sci. 81(7):1307). Full text (key sections).**
YOLOv5 s/m/l on 13,267 grayscale 640×480 tiles from ROV, AUV and towed-sledge video. Augmentation: random flips,
rotation, brightness changes and **synthetic vignetting** to mimic lamp halos; grayscale input. Nephrops mAP50
0.89–0.94. **No ablation**, so the augmentations' contribution is unknown.

**Fiorina 2025 MSc thesis, European lobster (Univ. Gothenburg; Zenodo 21983917). Full text.**
The source of our `external_v1` Zenodo data. 933 annotated daytime frames from baited pot cameras. Trained on Roboflow
"without any pre-processing or augmentation applied". RF-DETR mAP 80.1% (P 92%, R 93%), YOLOv12 72.2%, Roboflow 3.0
73.3%. Night and artificially lit footage was excluded, which the author lists as a limitation. The thesis reports
lobster **and brown crab** annotations; our export has a single "european lobster" class (checked below).

**Iftikhar et al. 2024, crabs and lobsters on fishing boats (Computers 13(5):119). Abstract only** (full text blocked).
YOLOv4 mAP 99.2%, YOLOv4-tiny 95.2% at 64 FPS; k-means anchors helped. Deck photos, not underwater.

**Why our frames are sometimes red-lit.** American lobster vision spans roughly 400–600 nm with a peak near
520–525 nm (Kennedy & Bruno 1961; NOAA summary), and lobster-trap video systems use red LED arrays for night viewing
(Jury et al., Mar. Freshw. Res. 52(8):1125). Red light is close to invisible to the animal, so red-lit footage is a
deliberate, recurring condition, not noise. Abstract-level sources only.

## Underwater augmentation evidence (decision-critical)

**McEver, Zhang & Manjunath 2022, Context-Matched Collages (arXiv 2211.08479). Full text.**
Deep-sea ROV video (DUSIA), 8,682 partially labelled frames, 10 boxed species including squat lobster. Whole
**box crops** (no masks) from training frames are pasted, 1–15 per image with partial overlap allowed, onto training
frames with no annotated animals, matched by **substrate label**. ~2,000 matched and ~2,000 random-background collages.

| Detector | Train | Test AP50 |
|---|---|---:|
| YOLOv5-L | real | 0.452 |
| YOLOv5-L | + random-background collages | 0.437 |
| YOLOv5-L | + context-matched collages | 0.470 |
| Faster R-CNN (NRD) | real | 0.439 |
| Faster R-CNN (NRD) | + matched collages, then fine-tune on real | 0.482 |

Context is the active ingredient: random backgrounds hurt YOLOv5. Single runs; blending and scale not described;
backgrounds chosen by a time heuristic may contain unlabelled animals. This is the closest method to what our labels
allow (boxes only, some empty frames).

**Liu et al. 2020, WQT and DG-YOLO (ICIP; arXiv 2004.06333). Full text (tables).**
URPC2019 (3,765 train images) restyled into 7 water types with WCT²; type 8 kept unseen. YOLOv3 mAP:

| Training | Original val | Unseen type 8 (avg) |
|---|---:|---:|
| Baseline | 56.45 | 16.37 |
| + full WQT | 58.56 | 30.55 |
| + rot/flip only | 62.53 | — |
| + full WQT + rot/flip | 63.83 | — |
| WQT + DG-YOLO | 54.81 | 33.77 |

The authors note that WQT alone learns "spurious correlation" (colour as a cue). All target domains are synthetic
restylings, so the 14-point gain on type 8 overstates real-world transfer. Our deployment-grouped validation is a real
domain shift and is the right test.

**Li, Anwar & Porikli 2020, UWCNN (Pattern Recognit. 98:107038). Local PDF in the September folder.**
Gives per-channel transmission ratios N_λ for 10 Jerlov water types (I, IA, IB, II, III; coastal 1, 3, 5, 7, 9) and a
synthesis model I = J·t + B·(1−t) with t = N_λ^d, d from 0.5 to 15 m, global light 0.8 < B < 1. For example, coastal
type 9: blue 0.29, green 0.46, red 0.55 per metre. This table is a ready-made parameter source for arm 2.

**Saleem et al. 2026, Enhancement as Augmentation (WACVW). Detailed audit in the September folder.**
Raw + TUDA-enhanced copies: raw-test mAP50 0.847 → 0.874 (+2.7 points). Over-enhanced methods with the best quality
scores helped least. Caveats: tiles split randomly after tiling, single runs, doubled sample count.

**Nabahirwa et al. 2025, robustness of YOLOv8–v12 (arXiv 2509.17561). Full text (key sections).**
Green and blue casts simulated with the same physical model (green: β = 0.12/0.04/0.08 for R/G/B, veiling light
(0.05, 0.20, 0.10)). For YOLOv12m trained on clean data, a green cast barely hurt (mAP50 0.759 vs 0.770 clean), while
noise was severe (0.192). Injecting noise into 10% of training images kept clean mAP (0.770) and raised noisy-test mAP
(0.292 → 0.512). Implication: colour cast alone is not what limits a YOLO detector; structure (blur, noise, contrast)
matters more. Our green cast is much stronger than their simulation, so this is indicative only.

**Nguyen 2025, YOLOv12 + physics-informed augmentation (arXiv 2506.23505). Full text.**
HSV shifts motivated by spectral absorption, depth-dependent blur, random erasing and flips. Brackish cumulative
ablation mAP50 89.3 → 98.3. Not reproducible as written: no parameter values or probabilities, ordered cumulative
ablation, single runs, and several numbers in the text contradict the tables. Treat as ideas, not evidence.

## Proposed designs (for the experiment notebook, not yet built)

**Arm 1: context-matched box-crop pasting.**
- Crops: human-labelled train boxes plus a ~10% margin. Keep native pixel size (same camera geometry), scale jitter
  ±10%, horizontal flip. Optionally add antenna-only crops later, following Mahmood.
- Backgrounds: the 94 audit-confirmed empty train frames, plus labelled train frames with no overlap against existing
  boxes. Match the crop's deployment first, then site, then condition tag (dark/red_lit). Never use val/test frames or
  unlabelled frames.
- Blending: `cv2.seamlessClone` (Poisson, as Mahmood) versus a feathered alpha mask. Pick one before training, on
  visual checks of train images only.
- Volume: 1–3 pastes per image; synthetic images ≤ 30% of train. Screen a second ratio only if the first helps.

**Arm 2: water-type colour augmentation.**
- On the fly, probability ~0.3 per training image: I' = I·t + B·(1−t), t = N_λ^d with N_λ from the UWCNN table,
  d ~ U(0.5, 5) m. Veiling light B is sampled from our own frames' background colours, not from a fixed grey.
- A small grayscale/channel-permutation probability (~0.1) to discourage colour shortcuts (WQT's warning) and to cover
  red-lit frames.
- Honest limitation: our images are already underwater, so this simulates *extra* water path, not the true formation
  process.

**Evaluation (both arms).** Same recipe and seed as the baseline; compare with `underwater_lobster/evaluation.py`
paired group bootstrap on holdout val for screening. Report the dark/low_contrast slices. Red-lit effects need the
5-fold CV, because holdout val has no red-lit frames. Adopt only under the pre-registered rule in `docs/EVALUATION.md`
(5 folds, at least 2 seeds, CI above 0, no slice regression, no rise in FP per negative image).

## Cross-cutting lessons

1. **Too much synthetic data hurts.** Mahmood's 50-real setting fell below real-only with 1,000 synthetic images.
   A 2025 sonar study also found a best ratio (60%) and decline beyond it. Cap the share and sweep it.
2. **Context beats randomness.** Random-background collages hurt YOLOv5 in McEver; matched ones helped.
3. **Synthetic test domains flatter augmentation.** WQT's large gain was on restyled images. Measure on real held-out
   deployments, ideally the new data from Dr. Wyeth.
4. **Most evidence is weak.** Nearly every study is a single run with no confidence intervals. Our protocol is stricter
   than any paper cited here, so a null result for us would not contradict them.
5. **Enhancement scores do not predict detection gains** (Saleem 2026; Wang et al. 2023 in the September folder).

## Side check: crab boxes in the Zenodo data

The thesis mentions brown crab annotations, but our Roboflow export has one class ("european lobster", 380 boxes).
Claude viewed every box as a crop (25 Oct 2026, visual check, not expert ID):
- No crop clearly shows a brown crab (round carapace, short claws). Most show a clawed lobster outline.
- 6 crops show no recognisable animal: `kso__mpa_cam1_110822_rec_003_frame_0041…`, `…rec_010_frame_0040…`,
  `kso__mpa_cam2_110822_rec_014_frame_0032…`, `kso__mpa_cam2_130822_rec_001_frame_0037…`, `…rec_001_frame_0049…`,
  `…rec_003_frame_0015…`. They are probably faint or partly visible lobsters.
- Many 2022 Kåvra crops (cam2, low visibility) are too blurry to tell lobster from crab.

Conclusion: crabs were most likely not exported into the lobster class, but this cannot be fully confirmed by eye.
No change to `external_v1` was made; the Zenodo experiment's paired comparison will show if the data hurts.

## Search coverage and remaining uncertainty

Searched: web, arXiv, Kaggle, Hugging Face, Roboflow, Zenodo, journal pages (ICES JMS, MDPI, Nature, Frontiers). Terms:
lobster/Homarus/Nephrops/Panulirus/Jasus detection, underwater augmentation, copy-paste, water-type/physics synthesis,
domain generalization, diffusion/GAN synthesis, marine snow, red-light imaging. Not found: any augmentation study on
*Homarus americanus*, any rock-lobster (*Jasus*) BRUV detector, any head-to-head mosaic/mixup/copy-paste comparison on
underwater data. Blocked full texts: Iftikhar 2024 (MDPI), JTA-GAN 2026 (MDPI), ULGF 2025 and Sci. Rep. 2026 (Nature
login); those entries rely on abstracts.
