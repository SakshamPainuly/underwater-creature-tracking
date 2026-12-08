# Harsh's work (lobster enhancement experiments, Tritonia tracking, live Mac app)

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
| `tritonia/live/` | Local Mac web app: live tracking plus the image detector tab |

Not included: `artifacts/external_v1` (Zenodo KSO copy; download it from its Zenodo record) and
`tritonia/live/detector/`, which is the GUI bundle from `scripts/export_gui_bundle.py` (unchanged
`src/detect`). To run the live app, export the bundle into `harsh/tritonia/live/detector/` and add
the Tritonia entry as `docs/gui_bundle` describes.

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
