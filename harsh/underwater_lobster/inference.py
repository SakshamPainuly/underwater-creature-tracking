"""Video inference and artifact export."""
from pathlib import Path
from time import perf_counter
import csv, json
from .config import PreprocessConfig, ARTIFACT_ROOT, write_json
from .preprocess import preprocess
from .tracking import make_tracker

def run_video(video, model_path, run_id=None, preprocess_config=None, confidence=0.25, frame_stride=1):
    try: import cv2
    except ImportError: raise RuntimeError("OpenCV is required for video inference; install requirements.txt")
    try: from ultralytics import YOLO
    except ImportError: raise RuntimeError("Ultralytics is required for YOLO inference; install requirements.txt")
    video, model_path = Path(video), Path(model_path)
    run_id = run_id or f"run-{video.stem}"
    out = ARTIFACT_ROOT / "runs" / run_id; out.mkdir(parents=True, exist_ok=True)
    cfg = preprocess_config or PreprocessConfig()
    model = YOLO(str(model_path))
    cap = cv2.VideoCapture(str(video)); fps = cap.get(cv2.CAP_PROP_FPS) or 30; width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out / "annotated_video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    detections, tracks, frame_idx, failures, started = [], [], 0, 0, perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok: break
        if frame_idx % frame_stride: frame_idx += 1; writer.write(frame); continue
        try:
            processed = preprocess(frame, cfg)
            result = model.track(processed, conf=confidence, persist=True, tracker="bytetrack.yaml", verbose=False)[0]
            boxes = result.boxes.xyxy.cpu().numpy() if result.boxes is not None else []
            scores = result.boxes.conf.cpu().numpy() if result.boxes is not None else []
            ids = result.boxes.id.cpu().numpy().astype(int).tolist() if result.boxes is not None and result.boxes.id is not None else [None] * len(boxes)
            for b,s,track_id in zip(boxes,scores,ids): detections.append({"frame_index": frame_idx, "timestamp_seconds": frame_idx/fps, "track_id":track_id, "class_name":"lobster", "confidence":float(s), "x1":float(b[0]), "y1":float(b[1]), "x2":float(b[2]), "y2":float(b[3]), "preprocessing_profile":json.dumps(cfg.to_dict(), sort_keys=True)})
            for i,b in enumerate(boxes):
                cv2.rectangle(frame, (int(b[0]),int(b[1])), (int(b[2]),int(b[3])), (0,220,255), 2); cv2.putText(frame, f"lobster {float(scores[i]):.2f}", (int(b[0]), max(20,int(b[1])-5)), cv2.FONT_HERSHEY_SIMPLEX, .6, (0,220,255), 2)
        except Exception: failures += 1
        writer.write(frame); frame_idx += 1
    cap.release(); writer.release()
    _write_rows(out / "detections.jsonl", detections); write_json(out / "tracks.json", tracks)
    write_json(out / "track_summary.json", [])
    write_json(out / "metrics.json", {"frames": frame_idx, "detections": len(detections), "failed_frames": failures, "fps_processed": frame_idx/max(perf_counter()-started, .001), "note":"Ground-truth tracking metrics require annotated tracks."})
    write_json(out / "run_config.json", {"video":str(video), "model":str(model_path), "confidence":confidence, "frame_stride":frame_stride, "preprocess":cfg.to_dict()})
    return out

def _write_rows(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows: f.write(json.dumps(row) + "\n")
