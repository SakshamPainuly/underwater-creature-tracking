# Underwater Creature Video Tracking Software (CSCI 555)

DeepSight: detection-first pipeline for underwater creature footage. The first target class is
lobster (`0: lobster`), on a dataset provided by the biology department. Dataset-specific
paths, naming and label policies live in `src/dataset_audit/config.py`.

## Code listing

| Folder | What it contains |
|---|---|
| [`src/`](src) | Pipeline code: data audit and split, dataset building, training and evaluation, detection, reporting |
| [`scripts/`](scripts) | Commands that run each step, and the graphical interface (`gui_app.py`) |
| [`tests/`](tests) | Automated tests |
| [`configs/experiments/`](configs/experiments) | One settings file per training run |
| [`notebooks/`](notebooks) | Colab and Kaggle notebooks used for training and testing |
| [`experiments/`](experiments) | Recorded results of each registered run |
| [`harsh/`](harsh) | Harsh's lobster and Tritonia sea-slug work, including the live tracker |
| [`docs/`](docs) | Data card, decision log, experiment log, reports |

The raw data is not in this repository. The lobster models are on the
[Releases page](https://github.com/SakshamPainuly/underwater-creature-tracking/releases).

## Run the GUI

1. Download the repository (green **Code** button, then **Download ZIP**, and unzip it) or clone it.
2. Download the lobster models [E027_best.pt](https://github.com/SakshamPainuly/underwater-creature-tracking/releases/download/lobster-models-v1/E027_best.pt) (53 MB, final model) and
   [E001_best.pt](https://github.com/SakshamPainuly/underwater-creature-tracking/releases/download/lobster-models-v1/E001_best.pt) (20 MB, first baseline). Put both in a folder named `weights` at the top
   of the repository.
3. Install Python 3.10 or newer from python.org (on Windows, tick "Add python.exe to PATH").
4. Open `harsh/tritonia/live/` and double-click `Start Live Tracker.bat` (Windows) or
   `Start Live Tracker.command` (Mac). The first start installs what it needs and takes a few minutes.
5. The browser opens http://127.0.0.1:8600. If the page is not ready yet, wait a moment and reload it.
   Open the **Image detector** tab and upload an image.

The other tab, live sea-slug tracking, also needs Harsh's slug model and video clips (`harsh/README.md`).
There is also a lobster-only Streamlit interface, `scripts/gui_app.py` (see Dependencies).

Project rules for contributors and Claude Code: `CLAUDE.md`. Data card: `docs/DATASET.md`.
Decisions: `docs/DECISIONS.md`. Experiments: `docs/EXPERIMENTS.md`.

## Status

The lobster detector is trained, tuned and tested. Test scores on the six held-out sessions (v1 test split):

| Model | Data | mAP50 | mAP50-95 |
|---|---|---|---|
| E001: YOLO26s, first baseline | v1 | 0.8974 | 0.6832 |
| E004: YOLO26s, enhanced images | v2 | 0.8734 | 0.6555 |
| **E027: YOLO26l, final lobster model** | v4 | **0.9096** | **0.6966** |

On a Swedish site kept out of training (Zenodo "sk"), E027 scored mAP50 0.5663 and mAP50-95 0.3892.
The v1 test shares its sites, and mostly its dates, with the training data: it measures generalization
to new *sessions*, not new *sites*. Substrate and visibility metadata is mostly missing, and zExtra is
excluded (docs/DATASET.md).

RT-DETR (E003, E005) and the Tritonia sea-slug models are in docs/EXPERIMENTS.md. The lobster delivery
contains no video, so there are no lobster tracking results.

`data/raw/biology/` and `data/raw/enhanced_2026-09/` (D-017) are read-only and never written to by any script.

## Project layout

```
data/
  raw/biology/         read-only provided dataset (git-ignored, ~5.5 GB)
  processed/           dataset version v1 manifests (frozen, see FROZEN.json) + raw fingerprints
                       (raw_fingerprint.json = historical v1; raw_fingerprint_d011_post_cleanup.json = current)
  processed/<vX.Y>/    later dataset versions (drafts until frozen)
  yolo/                per-machine YOLO dataset views (git-ignored, rebuilt on each machine)
src/dataset_audit/     scan, xlsx metadata, split, image manifest, versioning (stdlib only)
src/yolo_prep/         YOLO dataset view builder (stdlib only); verify.py (Ultralytics, GPU only)
src/training/          experiment configs + run records (stdlib); train.py (GPU only)
src/detect/            model loading, prediction and settings for the interface; portable bundle
src/reporting/         result summaries and comparison reports
configs/experiments/   E###_<slug>.yaml experiment configs
experiments/           registry.csv (registered full runs), final_candidates.csv (declared test candidates)
  records/<E###>/      committed run metadata: run_record.json, results.csv, final_test_record.json (D-013)
notebooks/             Colab and Kaggle notebooks (call scripts only)
harsh/                 Harsh's own pipelines and experiments
scripts/               CLI entry points
tests/                 CPU unit tests (stdlib unittest)
docs/                  data card, decision log, experiment log
```

## Dependencies

- Local development PC: Python ≥ 3.10, standard library only (`requirements.txt` is empty on purpose).
- Colab / Kaggle GPU: `pip install -r requirements-gpu.txt` (pins `ultralytics==8.4.155`).
  Never install it on the local PC.

- Graphical interface (CPU, in a virtual environment): install as described in `requirements-gui.txt`,
  then `streamlit run scripts/gui_app.py`. It needs the lobster models in `weights/` (see Run the GUI).

## Dataset versions

Dataset **v1** (`data/processed/*.csv|json`) is frozen: its sha256 hashes are in
`data/processed/FROZEN.json`, and the generator scripts refuse to write to it (there is no
override). Corrections or new data create a new draft version from a frozen parent with a
recorded decision, e.g.:

```
python scripts/run_audit.py            --version v1.1 --from-version v1 --decision D-XXX
python scripts/run_split.py            --version v1.1
python scripts/build_image_manifest.py --version v1.1
python scripts/freeze_dataset_version.py v1.1      # only with explicit approval
```

A draft must keep every parent session's split and every parent image's label status
(unless listed in its `VERSION.json` as approved changes) before it can be frozen.

When only the images change (a delivered, processed copy of the same frames), the draft is an
exact copy of its parent plus an image source (D-017), e.g. **v2** = v1 with Harsh's enhanced images:

```
python scripts/create_dataset_version.py --version v2 --from-version v1 --decision D-017 \
    --image-source enhanced_2026-09
python scripts/prepare_yolo_dataset.py --version v2    # images: data/raw/enhanced_2026-09/ (UWCT_ENHANCED_ROOT)
```

## Building the YOLO dataset view (seconds, no training)

```
python scripts/prepare_yolo_dataset.py                 # v1 -> data/yolo/lobster_v1/
python scripts/verify_yolo_dataset.py                  # Colab/lab only: Ultralytics reads it correctly
```

`prepare_yolo_dataset.py` verifies the frozen v1 hashes first. The view holds `images/`
links to the raw PNGs (symlinks, or hardlinks on Windows without Developer Mode; linked
images share bytes with the raw files and must never be written to), `labels/` with copied
positive labels and empty files for confirmed negatives, and `data.yaml`.
`build_summary.json` records the dataset version, a dataset fingerprint, input manifest hashes
and the git commit. zExtra is never included. Set `UWCT_RAW_ROOT` if the raw data lives
elsewhere (the folder containing `Set 100`, `Set 2000`, `zExtra Photos`).

## Checks

```
python -m unittest discover tests                  # CPU unit tests, seconds
python scripts/check_raw_unchanged.py              # structural raw-data check
python scripts/check_raw_unchanged.py --subset training --root <copy>   # e.g. Colab copy
python scripts/env_report.py                       # OS/Python and, if present, GPU/CUDA/torch
```

The raw-data check is a **structural/completeness** check by default: every file's path and
size, plus sha256 of `.txt`/`.xlsx`/`.docx` contents. PNG contents are *not* hashed by default,
so it does not cryptographically prove PNG pixels are unchanged; `--full` hashes every file
(requires a fingerprint recorded with `--write --full`).

## Multi-file sessions

Nine sessions contain two GoPro recording files. VERIFIED: both files share one session code
and always stay in the same split. INFERRED: the file IDs look like sequential GoPro chapters
of one recording. UNKNOWN — requires confirmation: whether any were simultaneous cameras.
(The flag text `multi_camera_session` in the frozen v1 `split_manifest.csv` is a historical
name for "multi-file session".)
