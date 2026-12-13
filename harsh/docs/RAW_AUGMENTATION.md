# Raw lobster augmentation export

This dataset contains original raw frames and three gentle training variants per source.
It does not apply green enhancement. Validation/test contain only original frames.
No detector training has been run to establish an accuracy improvement.

## Use on Kaggle

Extract `lobster_raw_augmented.zip` to a writable dataset directory. All images and
labels are inside; no local symlinks are required. PNG pixels are lossless, but
original image metadata is not preserved. Labels use class 0 (lobster) and
normalized YOLO center-x, center-y, width, height. Empty label files represent
verified negative frames. Set each dataset YAML's `path` to the extracted root,
or use the comparison helper, which resolves it automatically.

`lobster.yaml` includes four training examples per source. `lobster_originals.yaml`
references originals only, sharing exactly the same validation and test frames.
The existing project's old split is not used: deployments through the date token
are grouped before deterministic 70/15/15 group splitting (seed 42). Image fractions
can differ from group fractions. See `audit.json` for overlap in old splits and
previously reviewed sources; the historical review list is not exhaustive.

## Recipes

- Original: original pixel grid, re-encoded losslessly as PNG.
- A: horizontal flip; bounding boxes mirrored.
- B: one exposure (0.85–1.15), gamma (0.9–1.1), or contrast (0.9–1.1)
  operation, then independent RGB gains (0.95–1.05).
- C: same-aspect-ratio crop retaining 85–100% of each dimension and all boxes;
  resize to original dimensions, optionally flip (50%), then one lighting operation.
  Retry invalid crops up to 20 times, then retain the full frame.

Lighting preserves the input values of edge-connected near-black pixels (all
channels <= 8). Contrast uses mean luminance outside this mask. Exactly one
lighting operation is selected in B/C. Each source/recipe has a stable seed.
Geometric changes move the border with the image; interpolation can affect its edge.
Rotation, vertical flip, blur, noise, haze, cutout and image-mixing methods are disabled.

`manifest.json` records output checksums, decoded-pixel checksums, sampled parameters,
source ID, deployment, split and object count. `sources.json` records original file
checksums and labels. Absolute source paths document provenance only and are not
required to train. The exported split does not reverse historical test exposure.

## Matched comparison (optional, not yet executed)

Use the same Ultralytics version for both arms; the helper is compatible with the
tested version, 8.4.155. Preview configurations:

```sh
python compare_training.py --root /path/to/extracted --arm baseline
python compare_training.py --root /path/to/extracted --arm augmented
```

Add `--run` on a GPU to execute each arm. Defaults: YOLO11n, 960 pixels, batch 1,
AdamW, no gradient accumulation, no warmup, no early stopping, 40 baseline epochs
versus 10 augmented epochs, seed 42. Both arms see the same number of batches and
optimizer steps. Additional random YOLO transforms, including optional built-in
Albumentations, are explicitly disabled. Versions that reject these options should
be upgraded to the recorded version; do not silently remove augmentation controls.
The learning-rate schedule follows each arm's epoch boundaries, so step counts match
but the schedule's discretization differs. Use seeds 42, 43, and 44 for confirmation.
Compare fixed-budget last checkpoints on validation, not best checkpoints selected
from differing numbers of epochs. `comparison.json` captures validation metrics.

Select by validation mAP50–95, recall and false positives on negative images. For
negative-image FP reporting, use a common confidence threshold selected on validation
and report detections per negative image and fraction of negative images with a
false positive. Separately report recall for dark, low-contrast, small-object,
crowded and border-heavy validation subsets. These categories are descriptive;
low contrast alone does not establish physical haze. Reserve test evaluation until
a single configuration has been chosen. Do not choose methods using test results.

## Reproduce in the source project

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m underwater_lobster.augmentation --phase preview
.venv/bin/python -m underwater_lobster.augmentation --phase export
.venv/bin/python -m underwater_lobster.augmentation --phase verify
```

The export refuses to overwrite an existing ZIP or partial ZIP. Use `--out` with a
new directory for a new run. The CLI copies this README and `compare_training.py`
there automatically. Audit errors stop the run; unverified unlabelled sources are excluded.
The exporter writes directly to ZIP to avoid keeping a second large expanded copy.
Review previews have drawn boxes and JPEG compression; training files do not.

Export runtime: Python 3.13.5, NumPy 2.5.3, opencv-python 5.0.0.93.
PNG compression level 3 changes file size only; the encoded pixels remain lossless.

Annotation boundary checks allow a normalized tolerance of 1e-6 for six-decimal
source-label rounding. In this dataset, 215 corner-coordinate components exceed
the image boundary by at most 5e-7 (less than 0.001 pixel at source resolution).
These are preserved rather than silently relabelling the source annotations.
