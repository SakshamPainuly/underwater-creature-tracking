# Sea-slug tracking results (12-13 Nov 2026)

Data: "Dr Wyeth dataset" on Kaggle (84 MP4 videos, 64 tracked). Same split for every run, by recording date:
50 train videos, **val = 8 videos** (20240620, 20240626), **test = 6 videos** (20240704, 20240710, locked).
Detector YOLO11s, image size 960, 100 epochs max (early stopping 30), tracking every 5th frame (5 s).

## Runs

| Kaggle notebook | What | Time |
|---|---|---|
| `sea-slug-v2` | v2 mode (review fixes), started by Harsh | 11.7 h (stopped degradation at the session guard: 11 of 36 levels) |
| `sea-slug-v1` | v1 mode (original behaviour), same data/settings, no degradation | 7.4 h |
| `sea-slug-v2-test` | resumes v2 (no retraining): tunes the track filter on val, runs the locked test | 0.5 h |

## Detection (val images, 2,023 images, 3,130 boxes)

| | best mAP50 | at epoch | stopped at | final val cls loss |
|---|---|---|---|---|
| v1 | 0.343 | 31 | 60 | 2.84 |
| v2 | 0.328 | 19 | 49 | 3.05 |

Both **overfit**: training classification loss keeps falling (3.1 → 0.66) while validation classification loss
rises (2.1 → 3.0) and validation mAP is flat from about epoch 5. A bigger model (YOLO11m) would most likely
overfit more, so it was **not** run.

## Tracking (val, scored on the same v2 labels)

| Run | IDF1 | IDR | MOTA | Precision | Recall | Click recall | ID switches |
|---|---|---|---|---|---|---|---|
| v1 + ByteTrack | 0.144 | 0.155 | −0.21 | 0.41 | 0.47 | 0.54 | 301 |
| v2 + ByteTrack | 0.160 | 0.167 | −0.17 | 0.42 | 0.46 | 0.39 | 306 |
| **v2 + Distance tracker** | **0.211** | **0.273** | −0.41 | 0.37 | **0.59** | **0.55** | 305 |
| v2 + Distance + track filter | **0.250** | 0.267 | −0.15 | **0.44** | 0.50 | 0.40 | 165 |

IDR (ID recall) = share of labelled slug positions covered by the right single track. It is not hurt by
detections of slugs that were never labelled (see below), so it is the fairest single number here.

- **Label fixes (v2 vs v1, same tracker): no clear gain.** IDF1 +0.016, but click recall drops 0.54 → 0.39. With 8 val
  videos this is within noise.
- **Distance tracker: the real gain.** IDR 0.17 → 0.27 (+64 %), recall 0.46 → 0.59.
- **Track filter** (keep tracks with ≥ 24 detections ≈ 2 min, median speed ≤ 1.5 px/s, mean confidence ≥ 0.3; tuned on
  val only): IDF1 0.211 → 0.250, precision 0.37 → 0.44, half the ID switches, at some recall cost. Speed hardly
  mattered, so the false alarms are **slow or still** things, not fish.

## Locked test (6 videos, 20240704 + 20240710, never used for any choice)

Setup chosen on val: v2 model + distance tracker + track filter `{min_len 24, max_speed 1.5, min_conf 0.3}`
(the Kaggle run re-tuned the filter on val and picked exactly the same one).

| | Raw tracks | With track filter |
|---|---|---|
| **IDF1** | 0.193 | **0.245** |
| MOTA | −0.50 | −0.11 |
| Precision | 0.33 | **0.44** |
| Recall | 0.50 | 0.36 |
| Click recall | 0.41 | 0.31 |
| ID switches | 293 | **107** |
| Detections per unlabelled frame | 1.42 | 0.66 |

Test matches val (0.211 → 0.250), so the choices made on val transfer to new dates.

## Why the numbers are low: the labels are incomplete

Looking at the "false positives" on the real frames (streamed from OneDrive):
- `DEP_20240620_OHT_01_B4`, frame 26,306: a detection at confidence 0.67 is a clear *Hermissenda* (translucent body,
  cerata), but **no slug is labelled anywhere in that frame**.
- `DEP_20240626_OHT_04_C5`, frame 16,916: all 3 labelled slugs are detected; one of the "false" detections is another
  clearly visible slug.
- Only 155 of 1,215 val tracks match a labelled slug; 565 tracks lie entirely in frames with no labels at all.
- The scenes are open water: fish swim over the camera, sea urchins, anemones and pale objects are in view
  (e.g. `DEP_20240626_OHT_06_B1`, which has only 2 labelled tracks in 9 h).

So **precision, MOTA and IDF1 are lower bounds**: many "false alarms" are real slugs. The same gaps also hurt
training: unlabelled slugs in training frames are taught as background, which fits the rising validation loss.

## Self-training (13 Nov): the best model so far

Kaggle `sea-slug-selftrain` (8.6 h) and `sea-slug-selftrain-test` (0.6 h). The v2 model (teacher) tracked the 50
training videos; tracks it was sure about (≥ 12 detections at every 10th frame ≈ 2 min, median speed ≤ 1.5 px/s,
mean confidence ≥ 0.5), minus anything near a labelled point, became extra labels on **training images only**:
360 tracks, 449,880 points (35 % on top of the 1.29 M real labelled points). A fresh YOLO11s (40 epochs) was trained
on real + pseudo labels. Validation and test are scored on the professor's labels only.

Detection (val images): best mAP50 **0.356** (teacher 0.328), recall 0.70 (teacher 0.51), and less overfitting
(val classification loss min 1.75, teacher about 2.1 rising to 3.05).

Tracking, distance tracker, zones ignored, same labels:

| | Teacher (v2) val | **Student val** | Teacher test | **Student test** |
|---|---|---|---|---|
| IDF1 | 0.211 | **0.222** | 0.193 | **0.256** |
| **IDR** | 0.273 | **0.366** | 0.241 | **0.431** |
| Recall | 0.59 | **0.78** | 0.50 | **0.71** |
| Click recall | 0.60 | **0.79** | 0.51 | **0.72** |
| Precision | **0.37** | 0.34 | **0.33** | 0.30 |
| MOTA | **−0.41** | −0.75 | **−0.50** | −0.96 |
| IDF1 + track filter | **0.250** | 0.234 | 0.244 | **0.268** |

- The student finds far more of the labelled slugs: **IDR +34 % on val, +79 % on test**; it is higher on 5 of 8 val
  videos, with the biggest gains on the hardest (`0626_06_B1` 0.08 → 0.32, `0626_01_C2` 0.30 → 0.55).
- Precision and MOTA drop: the student detects more things the labels don't contain. Given the audit, part of that is
  real unlabelled slugs, so IDR is the fairer judge, and it improves a lot.
- The student was chosen on **val** (IDR) before the test run. The test videos had been used once before (teacher), so
  this is their second use, for one model fixed in advance; nothing was tuned on test.

### Are the pseudo-labels right? (12 random pseudo tracks checked on the video)
6 clearly slugs (translucent body, cerata), 2 unclear, 4 wrong (murky water, a dark frame edge, bright crust; both
samples from `DEP_20240702_OHT_06_C2` were wrong). So roughly **50-67 % are correct**. Confidence (0.51-0.68) and
movement (67-249 px) do **not** separate good from bad in this sample, so a simple extra rule won't clean them.

### Metric fix
Click recall checked only clicks on tracked frames; clicks fall every 20 frames and tracking runs every 5th, so in some
videos no click was ever checked (nan) and others used a subset. Each click is now checked at the nearest tracked
frame. All numbers above use the fixed metric (v1 0.48, teacher 0.60, student 0.79 on val).

## Label review (13 Nov): scores on corrected labels

Every visible slug was meant to be clicked, so tracks that both models agree on where nobody clicked are mostly
**missed labels**, not model errors. `Tritonia_Label_Review.ipynb` (Kaggle, CPU, 27 min) cut thumbnails for every track
with at least 1 minute of unmatched detections on labelled frames (v2 and self-trained tracks merged, so the same
labels are added for both) and for the 360 pseudo-label tracks. **The review was done by Claude (an AI) from contact
sheets** (5 close-ups + the whole frame per item), compared against crops of the professor's own clicks.

**Human spot-check (Harsh, 13 Nov):** 30 random items (10 per page, mixed answers), answered blind before seeing the AI's
answer. Agreement **29 / 30**: all 12 "slug" and all 9 "not a slug" answers matched; 8 of 9 "unsure" matched, 1 the human
called a slug. With 12 of 12 slug answers confirmed, the share of AI "slug" answers that are right is very likely above
about 75% (95% lower bound, rule of three); the one disagreement makes the AI slightly *conservative*, not optimistic.
Files: `review_decisions/spotcheck_key.json` (AI) and `spotcheck_human.json`.

| Page | Items | Slug | Not a slug | Unsure |
|---|---|---|---|---|
| Validation (missed slugs) | 348 | 168 | 82 | 98 |
| Test (missed slugs) | 475 | 238 | 78 | 159 |
| Pseudo-labels (training) | 360 | 181 | 58 | 121 |

The confirmed slugs became 406 extra ground-truth tracks (102,350 points), only on frames that were already scored.
"Not a slug" and "unsure" items stay as false alarms, so precision is still a lower bound.

| | Original labels | **Corrected labels** |
|---|---|---|
| **Val, v2 (teacher)** | IDF1 0.211 · IDR 0.273 · P 0.37 · R 0.59 · MOTA −0.41 | IDF1 **0.460** · IDR 0.391 · P **0.86** · R 0.60 · MOTA **0.50** |
| **Val, self-trained** | IDF1 0.222 · IDR 0.366 · P 0.34 · R 0.78 · MOTA −0.75 | IDF1 **0.622** · IDR **0.625** · P **0.83** · R **0.84** · MOTA **0.66** |
| **Test, v2 (teacher)** | IDF1 0.193 · IDR 0.241 · P 0.33 · R 0.50 · MOTA −0.50 | IDF1 **0.437** · IDR 0.356 · P **0.81** · R 0.51 · MOTA **0.38** |
| **Test, self-trained** | IDF1 0.256 · IDR 0.430 · P 0.30 · R 0.71 · MOTA −0.96 | IDF1 **0.669** · IDR **0.669** · P **0.81** · R **0.81** · MOTA **0.62** |

- **About 4 in 5 detections are real slugs**, not 1 in 3. The models were being marked wrong for finding unlabelled slugs.
- **The self-trained model is clearly the better tracker** once the labels are fair: test IDF1 0.67 vs 0.44, recall 0.81 vs 0.51,
  at the same precision. Before, its gains looked like a precision trade-off; that trade-off was mostly the labels.
- **Caveats.** (1) AI review, spot-checked on 30 items (29 agreed), not checked item by item. (2) Added labels come from the two models' own tracks, so slugs that
  *neither* model found are still missing: recall is optimistic for both, and the comparison favours whichever model
  found more of them (the self-trained one), though every added slug is a real one. (3) ID switches rise (e.g. 362 → 609 on
  test) because the added tracks are scored too. (4) Click recall is unchanged by design: added points are never clicks.
- **Pseudo-labels:** 181 of 360 kept (50%), 58 rejected, 121 unsure (dropped). This matches the earlier 12-track check (50–67%).
- Decision files: `review_decisions/` (item ids only, no images); `python tritonia/review.py apply` reproduces the table.

## Retrain on reviewed pseudo-labels (15-16 Nov): worse than the first student

Kaggle run `sea-slug-selftrain-reviewed` (5.6 GPU h): the same self-training recipe, but only the 181 pseudo tracks marked
*slug* were kept (179 *not* / *unsure* dropped). It stopped early at 37 / 40 epochs; its best weights are from epoch 7.
Val only (the test split was not touched).

**A second review round made the comparison fair.** The first review only looked at the teacher's and the first
student's false alarms, so 38% of the new model's false alarms had never been looked at. Kaggle run
`sea-slug-label-review-2` (CPU, 4 min) offered its 104 new tracks (`review.py build --previous`: earlier items keep
their ids and decisions). They were reviewed the same way (AI from close-ups): 60 slug, 17 not, 27 unsure
(`review_decisions/review_decisions_val2.json`). All three models are rescored on the same labels: 406 + 60 added slugs.

| val, distance tracker | IDF1 | IDR | precision | recall | MOTA |
|---|---|---|---|---|---|
| teacher (v2), original labels | 0.211 | 0.273 | 0.372 | 0.590 | −0.41 |
| first student (360 pseudo tracks), original | 0.222 | 0.366 | 0.339 | 0.779 | −0.75 |
| reviewed student (181), original | 0.192 | 0.328 | 0.314 | 0.762 | −0.91 |
| teacher (v2), corrected (both rounds) | 0.443 | 0.365 | **0.864** | 0.560 | 0.46 |
| **first student, corrected** | **0.604** | **0.585** | 0.834 | **0.781** | **0.62** |
| reviewed student, corrected | 0.500 | 0.497 | 0.782 | 0.773 | 0.55 |

The share of each model's false alarms that nobody has reviewed is now 12% (teacher), 5% (first student) and 11%
(reviewed student), so no model is favoured much. The first student's corrected val scores fell slightly (IDF1 0.622 →
0.604), because the 60 new slugs are ones it missed.

**Verdict:** dropping the rejected and unsure pseudo tracks did **not** help. The reviewed student finds about as many slugs as the
first student (recall 0.77 vs 0.78), but it holds identities worse (IDR 0.50 vs 0.59) and makes more false alarms
(precision 0.78 vs 0.83). A likely reason: 121 of the 179 dropped tracks were "unsure", and the spot-check showed some
unsure items are slugs, so those slugs were taught as background again. Box mAP50-95 on the original
labels (0.242 vs 0.234) points the other way, but those labels miss slugs. **Keep the first student.**

## The 20 unlabelled videos (16 Nov): the model in use

Kaggle run `sea-slug-unlabelled-videos` (`Tritonia_Track_Unlabelled.ipynb`, `infer.py`): the first self-trained student
on every video with no `.mdf`, with the same detector settings and distance tracker as the scored runs. 20 videos, 176 h of
footage, 61 GPU minutes (about 32 frames/s at one frame in five). Files: `unlabelled_results/summary.csv`,
`timeline.csv` and `timeline.png`. The track files and preview frames stay local in `unlabelled_results/local/`
(not in git: the previews are footage).

**How far to trust the counts.** "Slugs visible" counts the distinct places with a track lasting at least 1 min on a
frame, so ID switches don't inflate it. On the 8 labelled val videos (corrected labels) it correlates 0.86 with the
labelled count per frame. It averages 3.5 against 3.8 labelled (about 8% under), and it is within one slug on 74% of
frames. It undercounts the busiest scenes (7 labelled, about 6 found).

| | value |
|---|---|
| tracks lasting ≥ 1 min / ≥ 10 min | 1,544 / 812 (tracks, not slugs: one slug often gets several ids) |
| slugs visible, mean per video | median 1.29, range 0.02 – 3.38 |
| busiest videos | 20240703_OHT_03_C2 (3.38, up to 10 at once), 20240621_OHT_06_C1 (3.07, a 2.6 h video), 20240705_OHT_03_B4 (2.55, up to 14) |
| quietest videos | 20240618_OHT_04_B1 (0.02), 20240619_OHT_03_C5 (0.05), 20240619_OHT_04_C1 (0.07) |

**Patterns in `timeline.png`** (observations to check with the lab, not conclusions):
- In most videos almost nothing is seen in the first 45 min (mean 0.27 visible). The count peaks around 1–2.5 h
  (median 2.5 h) and then slowly falls, as if slugs arrive or are placed and then disperse out of view.
- Several videos drop sharply to zero late on (e.g. 20240705_OHT_03_B4 at about 6 h, 20240618_OHT_03_B4 at about 7.3 h).
  That could be the slugs, the light or the camera. The footage should be checked before reading anything into it.
- Early-June videos (18–20 June) have far fewer slugs in view (mean 0.2–0.8) than July ones (1.2–3.4).

**Checked by eye** (preview frames): in busy videos the boxes sit on pale, tentacled slugs, and the fish is not boxed.
The low counts on 19–20 June look real (clear images, few slugs). One exception: **20240618_OHT_04_B1 is dark,
blurred and vignetted**, so its near-zero count probably reflects image quality, not an empty scene.

## Next experiment: YOLO26 (rule fixed 16 Nov, before any YOLO26 training)

**Question:** does the newer detector help, all else equal? The first student's recipe stays unchanged: the same real
labels, the same 360 pseudo-label tracks from the v2 teacher, 40 epochs, image size 960, distance tracker.
Only the detector changes, from `yolo11s.pt` to `yolo26s.pt`. The lab has no new videos, so validation is the judge and the
test split is touched at most once more.

**How much a gap moves by chance.** A paired bootstrap over the 8 val videos (5,000 resamples of which videos are
in val, both models scored on the same draw; corrected labels after both review rounds; `compare_models.py`):

| comparison (val IDF1) | gap | 95% interval | sd |
|---|---|---|---|
| first student − teacher | +0.161 | +0.010 to +0.272 | 0.063 |
| first student − reviewed retrain | +0.104 | +0.041 to +0.135 | 0.024 |
| reviewed retrain − teacher | +0.057 | −0.038 to +0.167 | 0.051 |

Closely related models (same recipe) move together, with an sd of about 0.02. Models that fail on different videos move apart, with an sd of about 0.06.
This misses training-seed noise, because each model was trained once. So a single YOLO26 run needs a clear margin.

**Decision rule** (val, raw tracks, corrected labels including a review round 3 of YOLO26's own new tracks):
1. **Fair first:** after round 3, at most 15% of YOLO26's unmatched points may sit where nobody has reviewed
   (the first student: 5%, the teacher: 12%). Otherwise review more before deciding.
2. **YOLO26 replaces the first student only if** its IDF1 is at least **+0.05** higher, the paired bootstrap gives
   P(gap ≤ 0) < 0.05, **and** its precision is no more than 0.03 lower.
3. A gain of 0 to 0.05 counts as **no clear difference**, and the first student stays, since it is already tested and calibrated.
4. Only a model that wins under rule 2 gets the test split, **once** (its third use, to be disclosed). Then the image-quality
   curves are run on whichever model is chosen.

### Result (17 Nov): YOLO26s does not replace the first student

Kaggle run `sea-slug-selftrain-yolo26` (YOLO26s, the first student's recipe, 7.6 GPU h), then review round 3
(`sea-slug-label-review-3`, CPU, 2.5 min): 59 new YOLO26s tracks, AI-reviewed from contact sheets as 20 slug / 20 not /
19 unsure (`review_decisions/review_decisions_val3.json`, not human-checked). Val, raw tracks, corrected labels after all three rounds:

| model (val) | IDF1 | IDR | precision | recall | MOTA |
|---|---|---|---|---|---|
| **first student (YOLO11s)** | **0.597** | **0.571** | 0.835 | **0.763** | **0.606** |
| YOLO26s student | 0.483 | 0.414 | **0.877** | 0.626 | 0.532 |
| teacher (YOLO11s v2) | 0.438 | 0.358 | 0.866 | 0.546 | 0.455 |

(The first student's 0.604 from round 2 is now 0.597: round 3 confirmed slugs that YOLO26s found and the first student missed.)

Against the rule:
1. **Fair:** 13% of YOLO26s's unmatched points were never reviewed (limit 15%). The first student is at 5% and the teacher at 11%.
2. **IDF1 gap −0.115** (95% interval −0.175 to +0.005, sd 0.045, P(YOLO26s not better) = 0.97). Precision is +0.042
   (−0.027 to +0.178). The required +0.05 gain is not there, so the decision is **no**.
3. The test split was **not** used (still used twice in total).

Where it loses: YOLO26s is more cautious. It has higher precision but finds fewer slugs (recall 0.63 vs 0.76). It does better on the
three 20 June videos (IDF1 0.214 / 0.570 / 0.682 vs 0.182 / 0.256 / 0.669) and worse on all five 26 June videos, which hold
90% of the labelled points (for example 0.522 vs 0.783 and 0.496 vs 0.650). The first student stays the model in use.
Caveat: one training run each, with no tuning for YOLO26 (same epochs and image size). A different confidence threshold
might recover some recall, but tuning it on val now would make the comparison unfair.

## Image quality: how much damage before tracking breaks (17 Nov)

Kaggle run `sea-slug-selftrain-degrade` (3.4 GPU h): the first student and the distance tracker, on the **first hour of each
val video** (`DEGRADE_MAX_FRAMES = 3600`), all 6 kinds of damage at 5 levels each plus the undamaged baseline (31 levels).
Scored on the **original clicks**, so absolute numbers are low (missed slugs count as false alarms). Read the shape of each curve, not the level.
Baseline (no damage): IDF1 0.658, MOTA 0.490, recall 0.840.

| damage | levels → recall (IDF1) | still fine up to | breaks at |
|---|---|---|---|
| blur (Gaussian σ, px) | 1: 0.78 (0.73) · 2: 0.54 (0.60) · 3: 0.40 (0.46) · 5: 0.25 (0.34) · 8: 0.09 (0.16) | σ 1 | σ 2–3 |
| noise (std, grey levels) | 5: 0.81 (0.75) · 10: 0.73 (0.70) · 20: 0.25 (0.35) · 40: 0 · 60: 0 | 10 | 20; nothing found from 40 |
| lower resolution (÷) | 1.5: 0.81 (0.71) · 2: 0.80 (0.77) · 3: 0.71 (0.74) · 4: 0.54 (0.58) · 6: 0.42 (0.45) | ÷3 (640×360) | ÷4 |
| contrast kept | 0.7: 0.81 (0.69) · 0.5: 0.81 (0.70) · 0.3: 0.33 (0.49) · 0.15: 0 · 0.08: 0 | 50% | 30%; nothing from 15% |
| JPEG quality | 50: 0.76 (0.69) · 30: 0.72 (0.62) · 15: 0.45 (0.53) · 8: 0.06 · 4: 0.03 | 30 | 15; at 8 mostly false alarms (MOTA −5.4) |
| time between tracked frames | 10 s: 0.77 (0.69) · 20 s: 0.57 (0.61) · 40 s: 0.30 (0.45) · 80 s: 0 · 160 s: 0 | 10 s | 20–40 s |

What this means for recording:
* **Resolution is the cheapest saving.** Recording at a third of the size (640×360) loses little. Sharpness, noise and contrast matter much more.
* **Focus and noise are the weak points.** A blur of 2 pixels already loses about a third of the slugs, and noise above 10 grey levels fails fast.
* **Compression:** JPEG-like quality 30 is fine, but 15 or lower is not.
* **Frame rate:** tracking every 10 s works almost as well as every 5 s. At 80 s it finds nothing, but that part is partly the tracker's
  settings (its maximum jump and memory are tuned for 5 s steps), so the 80–160 s points are a lower limit, not the model's limit.
* Caveats: one model, first hour only, synthetic damage (real murky water or a dirty lens may differ), original labels.

## Next steps

Done: IDR + fixed click recall; distance tracker + track filter by default; locked test; self-training; reviewed retrain + second review round; all 20 unlabelled videos tracked; YOLO26s tried (not better, test untouched); image-quality curves for the student.

1. **Use the first self-trained student as the best model** (confirmed against YOLO26s on 17 Nov) (`sea-slug-selftrain` output,
   `runs/slug_yolo11s_self/weights/best.pt`, distance tracker).
2. **Pseudo-label choice:** keep the unsure tracks (only drop clear "not" ones), or keep all 360 as before. The
   reviewed run suggests that dropping "unsure" costs more than the cleaning gains. Only worth another 6 GPU h if
   there is time; the first student is the model to report.
   Note: the 406 confirmed missed slugs are on val/test videos, so they fix scoring only. Missed slugs on the 50
   training videos are still taught as background (the kept pseudo-labels cover some of them).
3. **Report the corrected-label numbers as the headline** (spot-check: 29 / 30 agreement), with the caveats above. Optional:
   a person reviews the 378 "unsure" items; the spot-check suggests some are slugs, which would raise precision further.
4. ~~Degradation curves for the student~~ done 17 Nov (see "Image quality" above). Optional: rerun the frame-rate
   series with the tracker's jump/memory scaled to the step, and score on corrected labels.
5. **Fresh test videos:** the 6 test videos have now been used twice. For a final number, a few newly labelled videos
   that no model has seen.
