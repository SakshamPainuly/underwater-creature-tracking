# tools/ — scripts that were run from Claude's cloud workspace (15 Oct 2026)

These are kept for provenance. They were run as-is in a Linux sandbox, so they contain
hard-coded sandbox paths (`/tmp/claude-0/...`, `/mnt/user-data/...`, `/tmp/fake/...`).
Adjust paths before re-running locally.

| File | What it did |
|---|---|
| `build_canonical_v2.py` | Built `artifacts/canonical_v2` + `artifacts/label_studio_v1` from canonical_v1 + audit decisions + model candidates. |
| `audit_review/cands.py` | Ran the 5-epoch local model (`artifacts/training/lobster_detector/weights/best.pt`) on the 331 audit review copies at conf 0.05 -> `model_candidates_5ep.json`. Hints only. |
| `audit_review/sheets.py`, `mosaic.py`, `grid.py` | Boosted review sheets / zoom crops used for the visual audit. |
| `audit_review/log.py`, `plog.py` | Recorded verdicts into `claude_verdicts_raw.json`. |
| `audit_review/mkxlsx.py` | Built `artifacts/annotation_audit_v1/Lobster_Label_Audit.xlsx` from decisions.json. |
| `visualize/*.py` | Not from the cloud workspace: draw YOLO label boxes on the first image, the next 20, and the first 5 of Set 2000. Run from `harsh/` (e.g. `python tools/visualize/visualize_bounding_box.py --folder <images and labels>`); the other two read `AI Lobster Training Dataset/` there. |
| `kaggle_smoke/run_smoke.py`, `run_smoke2.py` | Executed `kaggle/Lobster_PseudoLabel_Training.ipynb` end to end on CPU with SMOKE_TEST=True against a fake /kaggle/input (331 review frames upscaled + 6 fake zExtra copies). `run_smoke2` forced HIGH/LOW_CONF=0.02 to exercise the pseudo-label -> student path. |
