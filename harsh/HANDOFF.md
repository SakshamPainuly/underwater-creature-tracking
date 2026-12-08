# HANDOFF — Underwater Lobster Detection and Tracking

Written 15 Oct 2026 at the end of a Claude session (cloud workspace linked to this Mac folder).
Audience: the next Claude Code session and Harsh. Sections are marked **[DONE]** (implemented
and checked), **[NOT DONE]** (planned, not started) or **[SUGGESTION]** (recommended, not
decided). Measured facts are separated from hypotheses.

---

## 1. Goal and requirements

**Goal:** reliably detect (and later track) lobsters in underwater GoPro footage, especially
green-tinted, low-visibility and red-lit scenes where lobsters may be small or partly hidden.
Determine whether image enhancement and/or augmentation improves detection **compared with
training on raw images**.

**Requirements Harsh set (keep following them):**
- Preserve original images and labels. Never edit `AI Lobster Training Dataset/`. New data
  versions go in new folders under `artifacts/`.
- Prevent train/val/test leakage (split by deployment, never by frame or clip).
- Distinguish verified findings from hypotheses. Never claim an accuracy improvement without a
  measured result. Never assume a visually nicer image detects better.
- Rank recommendations by impact, effort and compute.
- Harsh trains on **Kaggle (free T4 GPU)**. Claude cannot run GPU jobs; it writes notebooks,
  Harsh runs them and returns `lobster_results.zip`.
- Harsh's style: terse messages; prefers visual/interactive deliverables; prefers full rebuilds
  over piecemeal patches.

---

## 2. Data facts (measured)

| Set | Images | Labels | Notes |
|---|---:|---:|---|
| Set 100 | 105 | 105 | **One** clip (`16_HERR_01_CW_20220509_GP141792`), 1–2 lobsters/frame |
| Set 2000 | 2,000 | 1,759 | 241 frames have no label file |
| zExtra Photos | 436 | 0 | One exact-duplicate pair inside (`16_HERR_06_…_GP080041_00001` = `…_GP090041_00001`). The former root `zExtra Photos/` was the unzipped fusion_mild export, not raw (removed 16 Oct). |
| Set 10000 | not here | 0 | Mentioned in the dataset notes; unannotated; held by the professor |

- Location: `AI Lobster Training Dataset/Image Data/{Set 100, Set 2000/batch_2 (2k - imgOnly), Set 2000/batch_2_2k_labels, zExtra Photos}`.
- Dataset notes: `AI Lobster Training Dataset/Lobster AI Training Data.docx` (LabelImg, YOLO
  format, "if no corresponding txt then no lobsters present") and `What's been done.xlsx`
  (per-deployment counts, substrate/visibility, red-light flags; lists zExtra as annotated and
  "sent", but no zExtra labels exist).
- **The professor confirmed (15 Oct) that no further labels exist** for Set 2000's missing
  files or for zExtra.
- Resolution 1920×1080 or 1920×1088. 6,522 boxes. Box size sqrt(area): min ~49 px, median ~165 px,
  95th percentile ~231 px. **No COCO-"small" boxes.** Frames within a clip are 450–900 frames apart.
- 45 deployment groups (prefix through the 8-digit date), 51 clips. Sites: HERR, MACK, SUB1/2/6,
  ALRA, ALHE, ALWH, BESU, SHRI, CHOR.
- **iCloud:** the folder is on an iCloud-synced Desktop. ~708 label `.txt` files were cloud-only
  placeholders and failed to read ("Resource deadlock avoided"). Set the folder to "Keep
  Downloaded" before running anything locally.

---

## 3. Decisions and why

| Decision | Reason |
|---|---|
| **Canonical split = canonical-v1** (group = prefix through date; sorted groups shuffled with `random.Random(42)`; first round(0.15n) test, next round(0.15n) val). | Identical to the split already used by `kaggle/prepare_dataset.py` and the raw-augmentation export (verified for all 2,105 images), so earlier work stays comparable. The older `underwater_lobster/dataset.py` split was by clip and leaked deployment `06_HERR_10_CW_20200905` across train/val. |
| **5 grouped CV folds** over train+val (test excluded), balanced on images/boxes/negatives. | Holdout val has 7 groups, **no red-lit frames** and only 6 crowded frames, and test is 42% one 2021 site. A single split is too noisy and unrepresentative. |
| **One evaluator** (`underwater_lobster/evaluation.py`) for every arm. | COCO-style AP matches pycocotools exactly; adds recall@FPPI, FP per negative image, condition slices, and group-bootstrap CIs plus a paired comparison. Ultralytics' val numbers differ slightly, so compare arms only with this evaluator. |
| **Test locked** (`--allow-test`); thresholds never chosen on test. | Prevents selecting a method on test. |
| **Pre-registered decision rule** (docs/EVALUATION.md): adopt a method only if the 5-fold ΔAP50-95 95% CI > 0, no condition slice drops by more than the raw arm's seed SD, and FP per negative image does not rise. | Written down before any results. |
| **Annotation audit before any training.** | Found the labels badly wrong (§5). Training first would have wasted GPU time. |
| **canonical-v2:** keep only audit-confirmed empty frames as negatives; exclude the 119 present/unsure "negatives" and 4 wrong-box frames; keep frames with missing boxes but mark them `positive_incomplete`. Same split/folds as v1. | Removes the worst label noise without inventing boxes. |
| **Do not train on `artifacts/raw_augmentation_v1`** (11.9 GB ZIP, deleted 16 Oct; `sources.json` kept). Regenerate after relabelling. | Built on the wrong negatives: 165 train "negatives" ×4 recipes = 660 images that teach "no lobster". Its comparison script also disables YOLO's built-in augmentation and uses batch 1, so it compares against no augmentation rather than normal practice. |
| **Pseudo-labelling plan** (Harsh agreed): baseline on v2 → pseudo-label zExtra + excluded *train* frames + likely missed boxes in labelled *train* frames → student → paired compare on validation. | Labels can't be recovered, so model-assisted labelling is the cheapest route. Val/test are never pseudo-labelled. |
| Pseudo thresholds HIGH 0.50 / LOW 0.20, new-box IoU < 0.30, skip empty unlabelled images. | **Initial choices, not tuned.** An image with any 0.20–0.50 box goes to human review, not training. |
| Ultralytics pinned to **8.4.177** in the Kaggle notebook (the version smoke-tested here). The old local env recorded 8.4.155. | Reproducibility. |

---

## 4. Current implementation

### 4.1 Completed this session **[DONE]**

| Item | Files | How it was verified |
|---|---|---|
| Canonical split + 5 folds | `underwater_lobster/canonical.py`, `artifacts/canonical_v1/{images.json,images.csv,groups.json,summary.json}` | `canonical verify` → passed: split and folds re-derived, groups disjoint, 0/2105 split or box mismatches vs `raw_augmentation_v1/sources.json`, 1,157 label hashes rechecked unchanged. 707 labels came from the 13 Oct audit copy (iCloud placeholders). |
| Condition tags | `underwater_lobster/conditions.py`, `artifacts/canonical_v1/conditions.json` | dark/low-contrast cut-offs from train+val 25th percentiles only; border_heavy fixed at 2%; red_lit = red mean > green mean. |
| Evaluator | `underwater_lobster/evaluation.py` | `tests/test_evaluation.py` 13/13 pass (exact pycocotools match, weighted bootstrap = duplication, paired compare, threshold choice, real-artifact checks). CLI smoke-tested. |
| Evaluation protocol doc | `docs/EVALUATION.md`, README section | — |
| Annotation audit (331 frames) | `underwater_lobster/annotation_audit.py`, `artifacts/annotation_audit_v1/{review_manifest.json,bundles/,decisions.json,Lobster_Label_Audit.xlsx}`, raw verdicts `artifacts/annotation_audit_v1/claude_verdicts_raw.json`, model hints `model_candidates_5ep.json` | Visual review by Claude (§5). Raw files unchanged: names/sizes/mtimes of 4,846 dataset files identical before and after; 150 sampled image SHA-256s match the 13 Oct audit. |
| Audit web page | claude.ai artifact "Lobster Label Audit": https://claude.ai/artifact/9gp44uxLdQygfdz2PfntgF (source `artifacts/annotation_audit_v1/page/`) | Shows Claude's verdicts (from `claude_review.json`); Harsh's overrides would save to the page database (currently empty). |
| canonical-v2 label overlay | `artifacts/canonical_v2/{images.json,excluded.json,summary.json,README.md}`, labels **inside `artifacts/canonical_v2_labels.zip` only** | All 1,982 labels match records; no excluded id leaks; evaluator loads v2; groups disjoint. |
| Label Studio pre-labels (162 frames) | `artifacts/label_studio_v1/{tasks.json,labeling_config.xml,README.md}` | 167 existing boxes + 64 model suggestions. Not opened in Label Studio by Claude. |
| Kaggle kit | `artifacts/lobster_kit.zip` (canonical_v2 + `underwater_lobster/{canonical,evaluation}.py`) | Used by the smoke test. |
| Pseudo-labelling notebook | `kaggle/Lobster_PseudoLabel_Training.ipynb` (built by `kaggle/build_pseudolabel_notebook.py`) | Run end to end on CPU with `SMOKE_TEST=True` (2 epochs, 320 px): every stage runs; zExtra and excluded-train branches exercised; forcing low thresholds confirmed pseudo images reach the student (48 → 66 train images); results ZIP written. **No GPU run yet, so no real metrics.** |
| Provenance scripts | `tools/` (see `tools/README.md`) | As-run scripts with sandbox paths. |

### 4.2 Pre-existing project code (before this session)
- `underwater_lobster/`: `dataset.py` (old clip split), `training.py`, `inference.py`,
  `tracking.py`, `preprocess.py`, `augmentation.py`, `compare_augmentation.py`, `api.py`, `cli.py`.
- `kaggle/`: enhancement notebooks and builders (Green Enhancement Lab, fusion 2012, ACCDF,
  Ancuti 2018, strongest-channel grayscale, U-Shape Transformer), `experiments.py`,
  `prepare_dataset.py`, `underwater_processing.py`, tests.
- **No notebook has saved outputs.** No enhancement or augmentation arm has ever been trained or
  evaluated. The only trained model (`artifacts/training/lobster_detector`) ran 5 of 50 epochs on
  the leaky v0 clip split (val mAP50-95 0.37 at epoch 5), so don't use it as a result.
- Tests: `tests/` (9 augmentation + 13 evaluation, all pass); `kaggle/test_*.py` pass except 2
  that need `ultralytics` installed.

---

## 5. Audit findings (Claude visual review, not expert annotation)

Method: 1,440-px review copies with contrast boosted (grey brightest channel for red-lit);
existing boxes and the 5-epoch model's detections (conf ≥ 0.15) drawn as hints; suspicious
regions zoomed; labelled lobsters from the same deployment used as references.

- **241 assumed negatives:** 86 contain lobsters (44 at high confidence), 33 unsure, 122 empty.
  **All 11 test-split "negatives" contain lobsters.** Worst deployments: `06_HERR_12` 24/28;
  `21_SUB6_07`, `18_ALHE_01`, `18_ALWH_03`, `19_SUB1_02`, `18_ALRA_08`, `19_SUB1_09` all frames.
- **90 labelled frames (2 per deployment):** 39 have unboxed lobsters (~63 lobsters), 4 have a
  wrong box (e.g. the box is on the camera rig, `19_SUB2_07…_23374`), 41 OK, 6 unsure (red-lit).
- **Least certain:** `06_HERR_02` shapes under the bait bag; red-lit `13_CHOR_03` "empty" frames.
- **Implication:** the labels are systematically incomplete. Absolute metrics are biased low.
  Paired comparisons on identical labels are still informative.

---

## 6. canonical-v2 numbers

| Split | Images | Boxes | Negatives | Known incomplete |
|---|---:|---:|---:|---:|
| train | 1,371 | 4,233 | 94 | 24 |
| val | 281 | 547 | 28 | 5 |
| test | 330 | 1,733 | **0** | 10 |

Excluded: 123 (71 train, 40 val, 12 test). Fold 2 has only 1 negative. Because test has no
negatives, report FP per image on test and measure FP per negative image on val/folds only.

---

## 7. Dependencies

- Local Mac: `.venv` (Python 3.13; numpy, opencv, torch, ultralytics 8.4.155). `requirements.txt`
  is unpinned (`ultralytics>=8.2` etc.).
- New modules use only the standard library + numpy (`conditions.py` also needs opencv). The
  evaluator tests optionally use `pycocotools`.
- Kaggle notebook: installs `ultralytics==8.4.177`; needs Internet on and GPU T4 ×1.

---

## 8. Commands

```sh
# from the project root, with the venv active
python -m unittest discover -s tests -v

# canonical split
python -m underwater_lobster.canonical build --from-reference artifacts/raw_augmentation_v1/sources.json
python -m underwater_lobster.canonical verify
python -m underwater_lobster.conditions

# v2 labels are only in the zip: extract once (creates artifacts/canonical_v2/labels/)
cd artifacts && unzip -n canonical_v2_labels.zip && cd ..

# evaluator (predictions JSONL: {"id":..., "boxes":[[x1,y1,x2,y2,score],...]} in original pixels)
python -m underwater_lobster.evaluation predict --canonical artifacts/canonical_v2 --weights best.pt \
    --images "AI Lobster Training Dataset/Image Data" --fold holdout --split val --out preds/x.jsonl
python -m underwater_lobster.evaluation report  --canonical artifacts/canonical_v2 --pred preds/x.jsonl --choose-threshold f1
python -m underwater_lobster.evaluation compare --canonical artifacts/canonical_v2 \
    --a holdout:preds/base_s42.jsonl --b holdout:preds/student_s42.jsonl

# YOLO dataset view (symlinks, refuses non-empty out dir)
python -m underwater_lobster.canonical yolo-view --canonical artifacts/canonical_v2 --fold holdout \
    --images "AI Lobster Training Dataset/Image Data" --labels artifacts/canonical_v2/labels --out /tmp/view_holdout

# rebuild the Kaggle notebook after editing the builder
python kaggle/build_pseudolabel_notebook.py   # writes Lobster_PseudoLabel_Training.ipynb in the CWD
```

**Kaggle run (Harsh):**
1. Upload `artifacts/lobster_kit.zip` as private dataset `lobster-kit`.
2. Attach it, the original image dataset (Set 100 + Set 2000 PNGs; existing `underwater-lobster-detection` should work), and zExtra (`lobster-zextra`).
3. GPU T4 ×1, Internet on.
4. Optionally run once with `SMOKE_TEST=True`.
5. Save Version → Save & Run All.
6. Download `lobster_results.zip`.

Expected time is about 2–4 h per model on a T4 (**estimate, not measured**); the log prints minutes per epoch. To split across sessions, run with `RUN_PSEUDO=False, RUN_STUDENT=False`, then attach that output and set `BASELINE_WEIGHTS`.

---

## 9. Known issues **[NOT FIXED]**

1. **[FIXED 16 Oct]** `config.py` `DATA_ROOT` now points at `Image Data/`. `dataset.py` reads the unpacked
   Set 2000 folders (falls back to ZIPs) and raises if Set 100 is missing. Discovery checked: 105 / 2,000 / 1,759 labels.
   `dataset.py` is marked legacy; `canonical.py` is the source of truth.
2. `training.py` never removes stale symlinks when splits change (possible leakage); it uses the old split.
3. `inference.py`:
   - `tracks.json` and `track_summary.json` are always written empty.
   - Exceptions on individual frames are swallowed.
   - `frame_stride` passes non-consecutive frames to ByteTrack.
   - Skipped frames are written out without boxes.
   - The model's training preprocessing profile is not applied.
4. `tracking.py`: `make_tracker` is unused, and the fallback tracker assigns new IDs every frame.
5. Three different preprocessing implementations (`preprocess.py`, `kaggle/underwater_processing.py`,
   `kaggle/enhancement_lab.py`), and "green balance" means something different in each. Training and
   inference must share one function (the evaluator's `--preprocess module:function` enforces this per arm).
6. **[FIXED 16 Oct]** The 13 root notebooks were moved to `archive/root_notebooks/` (see its README; none newer than `kaggle/`).
7. **[FIXED 16 Oct]** `git init` (branch `main`; `.gitignore` excludes the raw data, weights, large artifacts and PDFs; ~159 files / 8.6 MB,
   **not yet committed**). `requirements.txt` is pinned to the local venv. `__pycache__` folders removed. `__main__.py` is now downloaded.
8. U-Shape Transformer resizes to 256×256 (median lobster ~22 px wide). Detail loss is expected (**hypothesis, untested**).
9. `artifacts/raw_augmentation_v1` is superseded (§3); `compare_augmentation.py` disables YOLO augmentation and uses batch 1.
10. The local Mac shell from Claude's side intermittently failed ("listen EIO"). This doesn't affect local Claude Code.
11. `artifacts/canonical_v2/labels/` is not extracted on disk (only in the zip).
12. `artifacts/canonical_v1/images.json` has `label_sha256 = null` for 707 labels read from the audit copy. Re-running `canonical build` locally after "Keep Downloaded" fills them in.

---

## 10. Next steps (in order)

1. **[NOT DONE — waiting on Harsh]** Run `kaggle/Lobster_PseudoLabel_Training.ipynb` on Kaggle and
   bring back `lobster_results.zip`.
2. **[NOT DONE]** Analyse the results:
   - `reports/baseline_val.json`, `student_val.json`, `comparison_val.json`;
   - inspect `pseudo_labels/` on sample images;
   - check minutes/epoch;
   - sanity-check the HIGH/LOW thresholds against the review list.
3. **[NOT DONE]** Human review of `review/` (Label Studio tasks or sheets) plus `artifacts/label_studio_v1`
   (162 frames). Build **canonical-v3** in a new folder from the Label Studio export, then re-verify.
   Also consider relabelling val/test excluded frames (they can only be fixed by humans).
4. **[SUGGESTION]** Confirm any student gain with 2 more seeds and/or the 5 folds before adopting it.
5. **[SUGGESTION]** Then run the enhancement study on v3 (raw vs `underwater-v1` vs `fusion_mild`
   vs strongest-channel grayscale ×3 channels, plus enhancement-as-augmentation), same recipe,
   preprocessing applied identically at train/val/test/inference, screening on holdout then 5-fold
   confirmation, under the pre-registered rule.
6. **[SUGGESTION]** Online augmentation study (HSV/brightness strength, mosaic on/off, scale) instead
   of the offline 11.9 GB export; regenerate the offline export only if needed, from v3 labels.
   **25 Oct 2026:** augmentation literature reviewed in `research/lobster_augmentation_2026-10-25/` (30 sources).
   Ranked new arms: context-matched lobster box-crop pasting, then physics water-type colour augmentation
   (no notebook built yet; holdout val has no red-lit frames, so red-lit effects need the 5-fold CV).
7. **[SUGGESTION]** Model size (11n vs 11s/11m) and imgsz 960 vs 1280 for obscured lobsters; tiling
   only if relabelling reveals genuinely small lobsters.
8. **[SUGGESTION]** Fix tracking (§9.3–9.4), unify preprocessing into one module, annotate track IDs
   on 2–3 clips, measure HOTA/IDF1.
9. **[SUGGESTION]** Housekeeping: `git init`, pin requirements, archive duplicate notebooks, fix
   `DATA_ROOT`, retire `dataset.py`/`training.py` in favour of `canonical.py` + the notebook.
10. **[SUGGESTION]** Ask the professor for Set 10000 for semi-supervised rounds once the pipeline is proven.

---

## 11. Context that isn't in the code

- Claude.ai Project "Underwater Lobster Detection" holds two docs:
  `claude/evaluation-protocol-canonical-v1.md` and `claude/label-audit-and-canonical-v2.md`.
- An email to the professor was drafted; the reply was that no further labels exist.
- Harsh chose the pseudo-labelling route over manual relabelling first (15 Oct).
- Audit verdicts are Claude's. Harsh declined to do the manual audit himself, so treat
  medium/low-confidence verdicts as provisional.
- `previously_reviewed_images.json` lists 7 frames used to tune enhancement profiles (2 in val, 0 in test).
- **Cleanup 16 Oct** (moved to `~/.Trash/lobster_cleanup_2026-10-16/`, ~16 GB): `artifacts/cache/` (byte copy of Set 2000;
  `kaggle/verify_samples.py` and `verify_enhancement_lab.py` now read `Image Data/`), `raw_augmentation_v1/lobster_raw_augmented.zip`,
  root `zExtra Photos/` (= `zextra_green_fusion_mild_audited/*.zip` contents), 3 ZIPs that duplicated their unzipped folders,
  and the root preview images/screenshot (regenerate with the `visualize_*.py` scripts).
- `artifacts/zextra_green_fusion_mild_audited` and `saksham_D018_2026-10-12` are earlier enhancement exports (not reviewed this session).
