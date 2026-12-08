# Sea-slug detection and tracking

Trains a slug detector on the professor's videos and their MTrackJ click tracks, tracks every slug
through each video, scores the tracks, and measures how much the video can be degraded before tracking breaks.

## The data

The professor's data (StFX OneDrive, **My files → "Full Sea Slugs data 150 GB"**) is ***Hermissenda*** video:

| | |
|---|---|
| Videos | 84 `.mp4` files, 155 GB. **64 are tracked** (124 GB): each has `X.mp4.mdf` (MTrackJ) and `X_PT.csv` (the same clicks) |
| Picture | One camera per video, **1920×1080** |
| Time | **1 frame = 1 s of real time** (played back at 30 fps, so 30× time-lapse). Track frame *f* = the `F# f` label printed bottom-left = video frame *f − 1* |
| Labels | 312 tracks, 83,064 clicks, one click every 20 frames. Slugs are translucent and camouflaged, about 40–80 px |
| Recordings | 16 dates (June–July 2024), positions B1, B3, B4, C2, C5 |

(The "Sea slugs video" folder is a 16-video copy of the same files: ignore it. The pipeline also still reads the
older 2013 *Tritonia* TIF montages.)

Every threshold comes from a **profile** chosen by file type (`common.PROFILES`), measured on that data:

| | Hermissenda MP4 | Tritonia TIF |
|---|---|---|
| Box | 60 px | 20 px |
| Training frames | every 60th labelled frame | every 4th |
| Gap rule | gaps over 600 frames (10 min) are cut, unless the slug was resting | 240 frames (1 h) |
| Misplaced click | moves over 40 px, or 4 px per frame (99.9% of real moves are under 3.4) | 30 px / 11 px per frame |
| Image size | 960 | 640 |
| Match radius | 30 px | 10 px |
| Tracking | every 5th frame (5 s); lost slug kept 15 min | every frame |
| Split | by **recording date** (videos from one date stay together) | by day |

## The notebooks

| Notebook | What it is |
|---|---|
| [`Tritonia_OneDrive_to_Kaggle.ipynb`](Tritonia_OneDrive_to_Kaggle.ipynb) | Copies the labelled videos from OneDrive into private Kaggle datasets, on Kaggle |
| [`Tritonia_Slug_Tracking_v2.ipynb`](Tritonia_Slug_Tracking_v2.ipynb) | The pipeline with **YOLO11s**. `PIPELINE_MODE = "v2"` (with the review fixes) or `"v1"` (the original behaviour, for comparison) |
| [`Tritonia_Slug_Tracking_v2_large.ipynb`](Tritonia_Slug_Tracking_v2_large.ipynb) | The same pipeline with **YOLO11m** (20M vs 9.4M parameters). Run it after the YOLO11s v2 run, with that run's output attached: it reuses the split and prints YOLO11s vs YOLO11m. Writes `tritonia_work_v2_large` |
| [`Tritonia_Slug_Tracking_v2_selftrain.ipynb`](Tritonia_Slug_Tracking_v2_selftrain.ipynb) | **Self-training** (the current best model): the YOLO11s v2 model labels the slugs it is sure about on the training videos, then a fresh YOLO11s trains on real + pseudo labels. Attach the v2 run's output. With `REVIEW` it uses the label review's decisions |
| [`Tritonia_Label_Review.ipynb`](Tritonia_Label_Review.ipynb) | **Label review pages** (CPU only): missed slugs on val/test and the pseudo-labels, as browser pages you click through. See step 7 |
| [`Tritonia_Track_Unlabelled.ipynb`](Tritonia_Track_Unlabelled.ipynb) | **The model in use**: tracks every video with no `.mdf` and writes per-video slug counts, a 10-minute timeline and preview frames (`infer.py`). GPU T4, about 3.5 min per video |
| [`Tritonia_Slug_Tracking.ipynb`](Tritonia_Slug_Tracking.ipynb) | The original v1 notebook, unchanged. **TIF only: it can't read the videos.** For the videos use the v2 notebook in `"v1"` mode |

## Running on Kaggle

### 1. Make the dataset (once): OneDrive → Kaggle, without your laptop
`Tritonia_OneDrive_to_Kaggle.ipynb` runs **on Kaggle**. It copies the 64 tracked videos (with their `.mdf` and
`_PT.csv`) into **private** datasets `sea-slugs-part01`, `-part02`, … (about 9 parts of up to 15 GB).

You do the sign-ins (they're your accounts):
1. **rclone (laptop, small tool):** install [rclone](https://rclone.org/downloads/), run `rclone config`, and create a remote
   named `onedrive` (type `onedrive`, auto config, sign in with your StFX account, choose **OneDrive (business)**).
   Check it with `rclone lsf onedrive:` and you should see `Full Sea Slugs data 150 GB/`.
   *Admin approval required* means StFX blocks it: use the lab PC instead (download there, then `kaggle datasets create`).
2. **Kaggle Secrets** (in the transfer notebook: Add-ons → Secrets): `RCLONE_CONFIG` = the contents of the file that
   `rclone config file` points to; `KAGGLE_USERNAME`; `KAGGLE_KEY` (kaggle.com → Settings → API → Create New Token).
3. Notebook settings: **Internet ON**, accelerator **None**. `ONEDRIVE_FOLDER` is already `"onedrive:Full Sea Slugs data 150 GB"`.
4. **Run All with `DRY_RUN = True`**: it should list 64 labelled videos (about 124 GB), skip 20 unlabelled ones, and show the parts.
5. **`DRY_RUN = False` → Save & Run All.** If it stops (12 h limit or an error), run it again: finished parts are skipped.
6. Afterwards: delete the secrets, and remove rclone's access in your Microsoft account (My Apps) if you like.

### 2. Check the setup (optional, ~10 min)
Import `Tritonia_Slug_Tracking_v2.ipynb`, set **GPU** + **Internet ON**, set `TEST_MODE = True`, Run All.
It runs everything on small fake videos with realistic label flaws.

### 3. Run v1 mode
Same notebook, attach **every data part**, `PIPELINE_MODE = "v1"`, `TEST_MODE = False`, then **Save Version → Save & Run All**.
It writes `tritonia_work_v1`.

### 4. Run v2 mode
Same notebook, attach every data part **and the v1 run's output** (Add Input → Notebook Output),
`PIPELINE_MODE = "v2"`, the **same `EPOCHS`**, then Save & Run All. It reuses v1's split and its step 8 prints the
v1-vs-v2 table.

### 5. (Optional) Bigger model
Import `Tritonia_Slug_Tracking_v2_large.ipynb`, attach the data parts **and the YOLO11s v2 run's output**
(`tritonia_work_v2`), keep the same `EPOCHS`, Save & Run All. Its step 8 prints **YOLO11s vs YOLO11m** on the same
validation recordings. Check the YOLO11s `results.png` first: if training is high but validation much lower, the model
is overfitting the training dates and a bigger one will likely do worse. YOLO11m trains about 2–3× slower.

### 6. Self-training
Import `Tritonia_Slug_Tracking_v2_selftrain.ipynb`, attach the data and the v2 run's output, GPU, Save & Run All
(about 6–9 GPU h). Results so far: [RESULTS.md](RESULTS.md).

### 7. Label review (missed slugs and pseudo-labels)
Every visible slug was meant to be clicked, but some were missed: they count as false alarms on val/test and are
taught as background in training. The review lets a person fix that in about an hour of clicking.
1. Import `Tritonia_Label_Review.ipynb`, attach the data and the outputs of the runs to review (e.g. "Sea slug v2 test"
   and "Sea slug selftrain test"), Accelerator **None**, Save & Run All.
2. Download `slug_review/review_val.html`, `review_test.html`, `review_train.html` from the output and open them in a
   browser. **Y** slug, **N** not a slug, **U** unsure. Items are sorted by impact, so a partial review still helps.
   Work is kept in the browser; **Download decisions** saves `review_decisions_<page>.json`.
3. Rescore (laptop, seconds): unzip `slug_review_bundle.zip`, then
   `python tritonia/review.py apply --work slug_review --decisions review_decisions_*.json`.
   It prints every model on the original and the corrected labels.
4. Retrain: upload the decision files as a small Kaggle dataset, attach it and the review output to the self-training
   notebook (`REVIEW = "auto"`). Rejected pseudo tracks are dropped, and step 8 adds "corrected labels" rows.
5. A new model later: run the review notebook again with the earlier review's output attached as well (`PREVIOUS =
   "auto"`). Only the new model's tracks are offered (`review_val2.html`); earlier items keep their ids and decisions.
   Rescore with all decision files together (old ones + `review_decisions_val2.json`), otherwise the comparison
   favours the models that were reviewed first.

### Sessions
- The last cell prints **ALL STEPS DONE** or **NOT FINISHED**.
- Not finished: new version → **Add Input → this notebook's own output** → Save & Run All. It copies the previous
  output back and carries on; finished steps are never redone (checked by content, not file dates).
- Training pauses after an epoch before `SESSION_HOURS` (default 11 h) and resumes next session. The degradation
  step stops starting new levels near the limit.
- Download `results_bundle_v1.zip` and `results_bundle_v2.zip` from the outputs.
- **Only at the very end:** `RUN_TEST_SPLIT = True` in both modes for the locked test numbers.

GPU quota is about 30 h a week, and the videos are long (2–9 h each, 1 frame/s), so expect several sessions per mode.
`status.json` in the output says what's left. To get a first result sooner, lower `EPOCHS` (same in both modes) or set
`DEGRADE_MAX_FRAMES` (e.g. 3600 = the first hour of each video) for the degradation curves.

## What v2 fixes

| v1 problem (found in review) | v2 fix |
|---|---|
| Tracks starting late or ending early in mid-picture leave real slugs unlabelled, so they're taught as background and scored as false positives | **Unlabelled zones:** painted grey in training crops and ignored when scoring. The audit shows `zone_*.png` close-ups (left = before the track starts) to check |
| Changing BOX, STRIDE or MAX_GAP after training silently reused the old model | Retrains when the settings or split changed (dataset fingerprint). The old run is kept, renamed `_superseded_…` |
| Fewer than 3 labelled days meant no val set, and training crashed | Split by recording date, falling back to by-file or by-camera, with a clear error if impossible |
| Misplaced clicks became wrong boxes | Outlier clicks are dropped and tracks cut at impossible jumps (profile limits) |
| ByteTrack links by box overlap, so it breaks when a slug moves more than one box width | Adds a **distance tracker** (gate from measured speeds). Both run on val; the better one (by IDF1) is used after |
| Cached tracking and degradation results could be stale | Each result stores the weights' content hash and settings, and is redone if they differ |
| Val numbers could pass for final numbers | Val is labelled *development*; only the locked test is the result |
| False alarms on unlabelled frames weren't visible | `preds_per_unlabelled_frame` is reported |
| No version record | `environment.json` and `profile.json`: notebook version (git commit), package versions, GPU, settings |
| 16-bit flicker, open file handles, silent duplicate file names | One brightness range per stack, files closed, duplicate names reported |

## How the comparison works

Step 8 of the v2 run scores **v1's tracks and v2's tracks against the same v2 labels**, on the same recordings, twice:

- **v1-style (strict):** every detection that isn't a labelled slug counts as an error.
- **v2 (zones ignored):** detections in unlabelled zones aren't counted.

If v2 wins under strict scoring too, the training fixes helped. If it only wins with zones ignored, the gain comes
from the scoring rule, not the model.

## Running on a PC instead
Install Python + Jupyter (`pip install notebook`, then `jupyter notebook`), put the data in `~/tritonia_raw`
(or set `RCLONE_SOURCE`), and Run All. Work folders default to `~/tritonia_work_v1` / `~/tritonia_work_v2`.

## Live tracking demo on a Mac
`live/` is a small local web app that runs the best model (the self-trained YOLO11s student) on a video and
draws the tracks as it plays, with the same tracker and settings as the scored runs (one frame in five, conf 0.1,
image size 960). On an M2 it tracks about 20 frames a second on the GPU (MPS).

1. Put the model and clips in `unlabelled_results/local/live_demo/` (git-ignored: the footage is the lab's):
   `slug_student_yolo11s.pt` and `.mp4` clips. The Kaggle notebook `sea-slug-demo-clips` makes both (1-hour clips,
   about 100 MB each). A clip named `..._f<start>.mp4` with a matching `.labels.csv` (`clip_frame,x,y`) also shows
   the clicked slugs and how many the model finds.
2. Double-click `live/Start Live Tracker.command` (first run installs `ultralytics` into `.venv-live/`), or run
   `.venv-live/bin/python tritonia/live/app.py`, then open http://127.0.0.1:8600. It only listens on this Mac.

Controls: clip, play/pause/step/seek, how often to look (1, 5 or 10 s), confidence threshold, playback speed, and
what to draw (boxes, IDs, trails, all raw detections, clicked slugs). Keys: Space, →, F (full screen).
Tests: `python tritonia/tests/test_live.py` (stand-in detector, no model needed).

## For developers

The `.py` files are the source; `python tritonia/build_notebook.py` and `python tritonia/build_transfer_notebook.py`
rebuild the notebooks. The original v1 is commit `603be76`. Each module also runs from the command line (`--help`);
`tests/smoke_test.py` runs those on fake data, and `tests/make_synthetic.py --kind video --flaws` makes fake videos.
