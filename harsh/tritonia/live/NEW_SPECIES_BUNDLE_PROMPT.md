# Prompt: package your best model for the DeepSight app

Paste everything below the line into Claude Code, opened in your project folder.

---

I need to share my best trained detection model with a teammate. He will add it as a new species tab in his
local app ("DeepSight"), which already runs a lobster detector. **Do not build a GUI.** Your job is to collect
the right files, check them, and make one zip file. Work only from what is in this project: never invent a number.
If something is missing or unknown, write UNKNOWN and say why, rather than guessing.

## Step 1. Find the best model

1. Look through this project (training runs, `runs/`, notebooks, results files, experiment logs, README) and list
   every trained model you can find with its key validation score.
2. Pick the best model **by its validation score** (not by test score). Tell me which one you picked and why,
   and ask me to confirm before going on. If I have already named a final model somewhere in the project, use that one.
3. Check the file loads and runs: it must be an Ultralytics YOLO checkpoint (`.pt`) that works with
   `from ultralytics import YOLO; YOLO("best.pt").predict(image)`. If it is another framework (Detectron2,
   TensorFlow, a custom PyTorch model, etc.), stop and tell me, because the app can only run Ultralytics models.

## Step 2. Gather the facts (read them from files, do not estimate)

For the chosen model, find:
- species name (common + Latin), and what the model detects: class ids and class names (`model.names`)
- model architecture (e.g. YOLO11s, YOLOv8m, YOLO26l) and the Ultralytics version used to train it
- training image size (`imgsz`), epochs, batch, seed, and the base weights it started from
- the dataset: where the images came from, how many images and boxes are in train / val / test, and **how the
  split was made** (by image, by video, by site, by date?). Say if near-identical frames could be in two splits.
- validation scores: mAP50, mAP50-95, precision, recall
- the **confidence threshold to use** (operating point) and how it was chosen. Best: the threshold that gives
  max F1 on the **validation** set. If none was ever chosen, compute it now on val (from Ultralytics' val
  curves, or by sweeping 0.05 to 0.95) and record that you computed it today. Never choose it on test.
- test scores, only if a test evaluation was actually run (say how many times the test set was used)
- known weaknesses: lighting, murky water, small objects, other sites/cameras, classes that get confused

## Step 3. Make the bundle folder

Create a folder named `<species>_bundle/` (e.g. `seastar_bundle/`) with exactly this layout:

```
<species>_bundle/
  weights/<ID>_best.pt                      the chosen checkpoint (ID = a short run id, e.g. S012)
  experiments/records/<ID>/run_record.json  see format below
  experiments/records/<ID>/val_eval_record.json
  experiments/records/<ID>/final_test_record.json   only if a test evaluation exists
  samples/<species>/images/val/             8-10 val images with their labels
  samples/<species>/labels/val/             YOLO .txt, same file stem as each image
  samples/<species>/images/test/            8-10 test images with labels (only if a test split exists)
  samples/<species>/labels/test/
  samples/<species>/unlabelled/             up to 10 images the model never saw (if any exist)
  species_entry.json                        see format below
  REPORT.md                                 see below
  AUDIT.md                                  see below
  check_predictions.json                    see Step 4
  MANIFEST.json                             every file with its size and sha256
```

Sample images: pick a mix (easy, hard, dark, empty frames with an empty label file). Keep the zip under about
150 MB. Do not include the full dataset. Do not change any original file: copy, never move.

### run_record.json (these keys exactly; extra keys are fine)

```json
{
  "experiment": {"id": "<ID>", "species": "<species>", "date": "<YYYY-MM-DD>"},
  "outputs": {"best": {"path": "weights/<ID>_best.pt", "sha256": "<sha256 of that file>", "size_bytes": 0}},
  "train_args": {"model": "<base weights>", "imgsz": 640, "epochs": 0, "batch": 0, "seed": 0},
  "ultralytics_version": "<x.y.z>",
  "class_names": {"0": "<name>"},
  "dataset": {"source": "<where from>", "split_unit": "<image / video / site / ...>",
              "train": {"images": 0, "boxes": 0}, "val": {"images": 0, "boxes": 0}, "test": {"images": 0, "boxes": 0}},
  "val_metrics": {"map50": 0.0, "map50_95": 0.0, "precision": 0.0, "recall": 0.0}
}
```

### val_eval_record.json

```json
{"operating_conf": 0.0, "operating_conf_rule": "<e.g. max mean F1 on the val curves>", "imgsz": 640,
 "at_operating_conf": {"precision": 0.0, "recall": 0.0, "f1": 0.0}}
```

### final_test_record.json (only if a test evaluation was run)

```json
{"operating_conf": {"value": 0.0, "chosen_on": "val"},
 "metrics": {"ultralytics_reported": {"map50": 0.0, "map50_95": 0.0, "precision": 0.0, "recall": 0.0}},
 "times_test_set_used": 1}
```

### species_entry.json (how the app shows the model; keep text short and plain)

```json
{
  "key": "<species, lowercase, no spaces>",
  "label": "<Species name for the tab>",
  "animal": "<word used in sentences, e.g. sea star>",
  "icon": "<one emoji>",
  "models": [{
    "id": "<ID>",
    "label": "<ID> — <architecture>, <one-line summary>",
    "weights": "weights/<ID>_best.pt",
    "description": "<1-2 sentences: what it was trained on>",
    "declared_conf": 0.0,
    "declared_imgsz": 640,
    "declared_source": "<where declared_conf comes from, e.g. val_eval_record.json, max F1 on val>"
  }],
  "sources": [
    {"label": "val samples — used for tuning (labelled)", "kind": "folder", "path": "samples/<species>/images/val",
     "note": "<one sentence on what this set is>"},
    {"label": "test samples — held out (labelled)", "kind": "folder", "path": "samples/<species>/images/test",
     "held_out": true, "note": "<one sentence; say it was never used for tuning>"},
    {"label": "unseen samples (unlabelled)", "kind": "folder", "path": "samples/<species>/unlabelled",
     "note": "<one sentence>"}
  ],
  "limitations": ["<one short sentence per real limitation, 3-6 items>"]
}
```

Drop any source whose folder you did not create.

### REPORT.md (plain English, about 1-2 pages)

What the model detects, the data and how it was split, how it was trained, the validation (and test) scores in
one table, the chosen confidence threshold and why, what it is good and bad at (with 2-3 example sample images
by filename), and what is UNKNOWN. Mark each claim as OBSERVED (read from a file or run), INFERRED or UNKNOWN.

### AUDIT.md (honest checklist; one line each, PASS / FAIL / UNKNOWN with the evidence)

- the test set was never used to choose the model, epoch or threshold
- train/val/test do not share near-identical frames (same video, same minute, same site/day)
- every label file is valid YOLO format and its boxes sit inside the image
- confirmed-empty images have an empty label file (not a missing one)
- the class list in the labels matches `model.names`
- the scores in REPORT.md match the run's own result files
- the checkpoint's sha256 in run_record.json matches the file in the bundle
- the model loads and predicts on CPU with the Ultralytics version listed

## Step 4. Check the bundle before zipping

1. Run the model on every sample image **on CPU** at `declared_imgsz` and `declared_conf`, NMS IoU 0.7, and save
   `check_predictions.json`: `{"conf": ..., "imgsz": ..., "iou": 0.7, "ultralytics_version": "...",
   "images": {"<filename>": [[x1, y1, x2, y2, confidence, class_id], ...]}}` (pixels, 1 decimal place).
   Your teammate uses this to confirm the model gives the same boxes on his Mac.
2. Recompute every sha256 in MANIFEST.json and run_record.json from the files in the bundle.
3. Check every JSON file parses, and that every path in species_entry.json exists inside the bundle.
4. Print a short summary: model, val mAP50-95, operating confidence, number of sample images per folder,
   bundle size, and any FAIL or UNKNOWN from AUDIT.md.

## Step 5. Zip it

Create `<species>_bundle.zip` next to the folder (`zip -r`, no `__pycache__`, no `.DS_Store`, no virtual
environments, no raw dataset). Tell me the zip's path and size so I can send it.
