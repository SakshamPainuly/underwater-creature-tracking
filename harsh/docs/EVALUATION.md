# Evaluation protocol (canonical-v1)

Every detection experiment (raw, enhanced or augmented) is trained on the same
split and scored by the same evaluator. That way a difference between arms reflects
the method, not the split or the scoring code. Raw images and labels are only read.

## Files

| Path | What it is |
|---|---|
| `underwater_lobster/canonical.py` | Canonical split + 5 grouped CV folds, dataset views for YOLO |
| `underwater_lobster/conditions.py` | Label-free image condition tags (dark, low contrast, red-lit, border, crowded) and box-size bins |
| `underwater_lobster/evaluation.py` | Evaluator, group bootstrap, paired comparison, prediction helper |
| `underwater_lobster/annotation_audit.py` | Review-set builder for the annotation audit; decisions layer |
| `artifacts/canonical_v1/` | `images.json` (every image: group, split, fold, boxes, label status), `groups.json`, `summary.json`, `conditions.json`, `images.csv` |
| `artifacts/annotation_audit_v1/` | Review manifest and JPEG bundles for the audit page (review copies only) |
| `tests/test_evaluation.py` | 13 tests, including an exact AP match with pycocotools |

## The split

- **Group** = filename prefix through the 8-digit date (station + deployment day), 45 groups.
- **Holdout split** = the assignment already used by `kaggle/prepare_dataset.py` and the
  raw-augmentation export (verified identical for all 2,105 images): train 31 groups / 1,442
  images, val 7 / 321, test 7 / 342.
- **Folds 0–4** = the 38 train+val groups re-partitioned so each fold has about 350 images,
  960 boxes and 46 negative frames. Test groups never enter a fold.
- The old `underwater_lobster/dataset.py` split (by camera clip) is superseded. It put
  deployment `06_HERR_10_CW_20200905` in both train and val.

Why folds matter here: the holdout val split contains **no red-lit frames** and only
6 crowded frames, and all 72 red-lit test frames come from a single deployment. A single
validation split cannot tell you whether a method helps under red light.

| Condition tag | Train | Val | Test |
|---|---:|---:|---:|
| dark | 320 | 121 | 116 |
| low_contrast | 336 | 105 | 0 |
| red_lit | 115 | 0 | 72 |
| border_heavy | 141 | 0 | 72 |
| crowded (6+) | 178 | 6 | 163 |

`dark` and `low_contrast` cut-offs are train+val 25th percentiles (luma < 104.0,
RMS contrast < 6.13), so test pixels never shape the definitions. Box sizes use
sqrt(area) in original pixels: small < 100, medium 100–200, large ≥ 200. The
dataset has no COCO-"small" boxes; the smallest is about 49 px.

## Metrics

- **AP50, AP75, AP50-95**: COCO-style (greedy score-ordered matching, 101-point
  interpolation, max 100 detections per image). Matches pycocotools exactly in
  the tests. Expect small differences from Ultralytics' own `val` numbers, so
  compare arms only with this evaluator.
- **recall@0.1fppi, recall@0.5fppi**: recall at IoU 0.5 while false positives per
  image stay at or below the target. No threshold needed. Also reported by box size.
- **Operating point**: one confidence threshold chosen on validation (`--choose-threshold f1`
  or `fppi=0.1`), then reused unchanged on test. Reports precision, recall, F1,
  FP/image, **FP per negative image**, and **fraction of negative images with any FP**.
- **Slices**: all of the above per condition tag, plus per deployment group.
- **Uncertainty**: deployment groups are resampled with replacement (frames within a
  deployment are not independent). `compare` applies identical resamples to both
  arms and reports the difference B − A, its 95% interval, P(B better), the
  seed-to-seed SD of each arm, and how many groups each arm wins.

## Workflow for one arm

```sh
# 1. Dataset view (symlinks; refuses a non-empty folder so stale links cannot leak)
python -m underwater_lobster.canonical yolo-view --fold holdout \
    --images "<raw or enhanced image folder>" --labels "<label folder>" --out /kaggle/working/view_holdout

# 2. Train with Ultralytics on view_holdout/data.yaml (same recipe for every arm)

# 3. Predict on RAW validation images, applying the arm's preprocessing at inference
python -m underwater_lobster.evaluation predict --weights best.pt --images "<raw images>" \
    --fold holdout --split val --out preds/raw_s42.jsonl [--preprocess my_module:enhance]

# 4. Score
python -m underwater_lobster.evaluation report --pred preds/raw_s42.jsonl --choose-threshold f1 --out reports/raw_s42.json

# 5. Compare arms (repeat --a/--b once per seed and fold)
python -m underwater_lobster.evaluation compare \
    --a holdout:preds/raw_s42.jsonl --a holdout:preds/raw_s43.jsonl \
    --b holdout:preds/fusion_s42.jsonl --b holdout:preds/fusion_s43.jsonl --out reports/fusion_vs_raw.json
```

For an enhanced arm, `--preprocess` must be the exact function used to build its
training images, so training and inference cannot drift apart. Images missing from
a predictions file count as "no detections".

Test evaluation is locked: `--split test` needs `--allow-test`, and thresholds
can never be chosen on test. Use it once, for the configuration chosen on validation.

## Decision rule (set before any runs)

Adopt an enhancement or augmentation over raw only if, on the 5-fold CV with at
least 2 seeds per fold:

1. the 95% interval for ΔAP50-95 (B − A) lies above 0, **and**
2. recall@0.5fppi does not fall on any condition slice by more than the raw arm's
   seed-to-seed SD, **and**
3. FP per negative image does not rise at the shared threshold.

A visually better image is not evidence. Only these measured differences count.

## Rebuilding

```sh
python -m underwater_lobster.canonical build      # re-reads raw labels (read-only)
python -m underwater_lobster.canonical verify     # re-derives split/folds, re-hashes labels
python -m underwater_lobster.conditions           # reuses pixel stats; recomputes tags
python -m unittest discover -s tests
```

Note: 707 label files were iCloud placeholders when canonical-v1 was first built from
the cloud workspace. Their boxes came from the 13 Oct audit (`sources.json`), and
`verify` confirmed that all 2,105 boxes and splits match it. Running `build` on the Mac,
where iCloud downloads them on demand, adds hashes for those files. The content
fingerprint stays the same.

## Annotation audit

`python -m underwater_lobster.annotation_audit build` selects the review set: all 241
assumed negatives plus 2 labelled frames per deployment (90), preferring hard
conditions. Verdicts are recorded on the Lobster Label Audit page and exported into
`artifacts/annotation_audit_v1/decisions.json` as a separate correction layer.
Original label files are never edited. A corrected label set, if needed, is built in
a new folder and used as a new dataset version, with the label change recorded.
