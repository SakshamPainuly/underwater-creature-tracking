# Architecture

The project is split into five subsystems:

```text
dataset -> training -> inference -> api -> dashboard
```

`dataset` discovers Set 100 and Set 2000, extracts archives into an artifact-only cache, validates YOLO labels, preserves deployment metadata, and writes JSONL manifests. Missing labels are classified as `unlabeled` unless a dataset source explicitly marks the image as negative.

`inference` supports configurable green-cast correction, circular-border masking, contrast enhancement, optional tiled inference, YOLO prediction, and a ByteTrack-compatible adapter. If the optional ML packages are absent, it fails with an actionable message instead of silently producing fake predictions.

`api` exposes local run creation/status/artifacts and `dashboard` is a small browser UI served by the API. Runs contain `run_config.json`, `processing_log.json`, detections, tracks, summaries, metrics, previews, and annotated video.

Splits are deployment-aware: the deployment key is derived from the filename prefix before the frame suffix, so adjacent frames cannot cross train/validation/test boundaries.
