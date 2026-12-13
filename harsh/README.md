# Harsh's work (lobster enhancement experiments, Tritonia tracking, live app for Mac and Windows)

This folder is Harsh's own pipeline, kept apart from the main repo layout. It has its own
evaluation (5 grouped CV folds on `artifacts/canonical_v1`, see `docs/EVALUATION.md`), so its
numbers are **not** E###/D-### results and are not comparable with `experiments/registry.csv`.
Run everything from inside this folder (`cd harsh`). Raw data, weights and videos are not here.

| Folder | What |
|---|---|
| `underwater_lobster/`, `tools/`, `tests/`, `docs/` | Lobster dataset checks, canonical split, evaluator, augmentation export |
| `kaggle/` | Kaggle notebooks (enhancement, augmentation, diffusion, preprocessing) and the scripts that build them |
| `research/` | Paper catalogues for the enhancement and augmentation screens (PDFs and extracted text not included) |
| `artifacts/` | Small split and label metadata the results depend on |
| `previously_reviewed_images.json` | The review list asked for in D-018 / D-022 |
| `tritonia/` | Sea-slug detection, tracking, self-training, label review; `RESULTS.md` has the numbers |
| `tritonia/live/` | Local web app for Mac and Windows: live tracking plus the image detector tab |

Not included: `artifacts/external_v1` (Zenodo KSO copy; download it from its Zenodo record) and
`tritonia/live/detector/`, which is the GUI bundle from `scripts/export_gui_bundle.py` (unchanged
`src/detect`). The live app starts without the bundle: the Image detector tab then uses this repository's
`src/detect` and `configs/gui_species.json` (lobster only; put the checkpoints in `weights/` at the
repository root, or the tab lists them as missing). For the sample images and the Tritonia model, export
the bundle into `harsh/tritonia/live/detector/` and add the Tritonia entry.

### Run the live app
- **Mac:** double-click `tritonia/live/Start Live Tracker.command` (uses Anaconda at `/opt/anaconda3` if it is there, else `python3`, which must be 3.10+).
- **Windows:** install Python 3.10+ from python.org (tick "Add python.exe to PATH"), then double-click
  `tritonia\live\Start Live Tracker.bat`. The first start creates `.venv-live` and installs
  `ultralytics`, `flask` and `scipy` (a few minutes); later starts open the browser at http://127.0.0.1:8600.
- The model and clips default to `tritonia/unlabelled_results/local/live_demo/` (not in git: get them
  from Harsh). Without the model the app still opens: the Image detector tab works and live tracking is off.
  You can also pass `--weights` and `--videos` from a command prompt.
- GPU: the app uses an NVIDIA GPU (CUDA) or the Mac GPU when PyTorch can see one, else the CPU. On
  Windows, pip installs the CPU build of PyTorch; for an NVIDIA GPU install the CUDA build into
  `.venv-live` with the command from pytorch.org.

---

# Underwater Lobster Detection and Tracking

Local-GPU research pipeline for validating the lobster dataset, preparing deployment-aware splits, running optional YOLO + ByteTrack inference, and reviewing exported artifacts.

## Quick start

```bash
python3 -m underwater_lobster.cli inspect
python3 -m underwater_lobster.cli prepare
python3 -m underwater_lobster.cli splits
python3 -m underwater_lobster.cli train --epochs 50
python3 -m underwater_lobster.cli dashboard
```

The first three commands use only the Python standard library plus NumPy. The dashboard and video inference require optional packages described in `requirements.txt`.

Raw images and Set 2000 ZIP archives are never modified. Prepared manifests, extracted archives, splits, and reports are written under `artifacts/`.

## Optional runtime

```bash
pip install -r requirements.txt
python3 -m underwater_lobster.cli infer --video input.mp4 --model models/lobster.pt
```

See `docs/ARCHITECTURE.md` for the implemented architecture and output contracts.

## Raw-image augmentation export

The audited offline augmentation workflow, Kaggle packaging, and matched-budget training instructions are in [docs/RAW_AUGMENTATION.md](docs/RAW_AUGMENTATION.md). The implementation is `underwater_lobster/augmentation.py`; generated results are under `artifacts/raw_augmentation_v1/`.

## Evaluation protocol

All detection experiments use the canonical split (`artifacts/canonical_v1`, 5 grouped CV folds) and one evaluator (`underwater_lobster/evaluation.py`). See [docs/EVALUATION.md](docs/EVALUATION.md). The older clip-level split in `underwater_lobster/dataset.py` is superseded.
