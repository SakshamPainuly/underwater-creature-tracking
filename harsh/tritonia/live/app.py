"""DeepSight on the Mac or Windows: live sea-slug tracking plus the image detector (lobster, Tritonia), in one local web app.

    .venv-live/bin/python tritonia/live/app.py            # then open http://127.0.0.1:8600
    .venv-live/Scripts/python.exe tritonia/live/app.py    # the same on Windows

Defaults: model and clips in tritonia/unlabelled_results/local/live_demo/ (git-ignored; the footage is the
lab's). Only listens on 127.0.0.1, so nobody else on the network can see the stream.
"""
from __future__ import annotations

import argparse
import logging
import threading
import time
from dataclasses import asdict
from pathlib import Path

from flask import Flask, Response, jsonify, request, send_from_directory

from engine import Engine, Settings
from detector_api import MAX_UPLOAD_BYTES, bp as detector_bp

HERE = Path(__file__).resolve().parent
DEMO = HERE.parent / "unlabelled_results" / "local" / "live_demo"
DEFAULT_WEIGHTS = DEMO / "slug_student_yolo11s.pt"  # not in git
STREAM_PERIOD = 1 / 30
BOOLS = {k for k, f in Settings.__dataclass_fields__.items() if f.type in ("bool", bool)}
LIMITS = {"frame_step": (1, 30), "conf": (0.01, 0.95), "imgsz": (320, 1920), "max_fps": (0.5, 60.0)}


def clean(payload: dict, videos: list[str]) -> dict:
    """Validate a control request; unknown keys and out-of-range values are rejected."""
    out = {}
    for key, value in payload.items():
        if key in BOOLS:
            out[key] = bool(value)
        elif key in LIMITS:
            lo, hi = LIMITS[key]
            v = float(value)
            if not lo <= v <= hi:
                raise ValueError(f"{key} must be between {lo} and {hi}")
            out[key] = int(v) if key in ("frame_step", "imgsz") else v
        elif key == "video":
            if value not in videos:
                raise ValueError("unknown video")
            out[key] = value
        else:
            raise ValueError(f"unknown setting {key}")
    return out


def start_engine(engine: Engine) -> bool:
    """Start live tracking if its model is there. Without it the page still opens and says what is missing."""
    if not engine.weights.exists():
        engine.stats.error = (f"Live tracking is off: no slug model at {engine.weights}. "
                              "The Image detector tab works without it.")
        return False
    threading.Thread(target=engine.run, daemon=True).start()
    return True


def port_in_use(port: int) -> bool:
    """True when something already listens on 127.0.0.1:port (checked before the model loads)."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def create_app(engine: Engine) -> Flask:
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES + 1024 * 1024
    app.register_blueprint(detector_bp)  # Image detector tab: lobster + Tritonia models (detector_api.py)

    @app.get("/")
    def index():
        return send_from_directory(HERE / "static", "index.html")

    @app.get("/static/<path:name>")
    def static_file(name):
        return send_from_directory(HERE / "static", name)  # send_from_directory refuses paths outside

    @app.get("/stream")
    def stream():
        def frames():
            last = None
            while True:
                jpg = engine.latest_jpeg
                if jpg and jpg is not last:
                    last = jpg
                    yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                time.sleep(STREAM_PERIOD)
        return Response(frames(), mimetype="multipart/x-mixed-replace; boundary=f")

    @app.get("/frame.jpg")
    def frame():
        jpg, n = engine.latest_jpeg, engine.frame_no
        if not jpg or request.args.get("after") == str(n):
            return Response(status=204)  # nothing new since the frame the browser already shows
        return Response(jpg, mimetype="image/jpeg", headers={"Cache-Control": "no-store", "X-Frame-No": str(engine.frame_no)})

    @app.get("/api/state")
    def state():
        return jsonify(settings=asdict(engine.settings), stats=asdict(engine.stats), videos=engine.videos(),
                       device=engine.device, weights=engine.weights.name)

    @app.post("/api/control")
    def control():
        try:
            changes = clean(request.get_json(force=True) or {}, engine.videos())
        except (ValueError, TypeError) as exc:
            return jsonify(error=str(exc)), 400
        return jsonify(settings=asdict(engine.update(**changes)))

    @app.post("/api/seek")
    def seek():
        try:
            engine.seek(int((request.get_json(force=True) or {})["frame"]))
        except (KeyError, ValueError, TypeError):
            return jsonify(error="send {\"frame\": <number>}"), 400
        return jsonify(ok=True)

    @app.post("/api/step")
    def step():
        engine.step_once()
        return jsonify(ok=True)

    @app.post("/api/snapshot")
    def snapshot():
        p = engine.snapshot(DEMO / "snapshots")
        return (jsonify(path=str(p)), 200) if p else (jsonify(error="nothing on screen yet"), 409)

    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--videos", type=Path, default=DEMO, help="folder of .mp4 clips")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: the GPU when available)")
    ap.add_argument("--port", type=int, default=8600)
    args = ap.parse_args()
    if args.weights != DEFAULT_WEIGHTS and not args.weights.exists():
        raise SystemExit(f"Model not found: {args.weights}")
    if port_in_use(args.port):
        raise SystemExit(f"Port {args.port} is busy: the tracker is probably already running. Open "
                         f"http://127.0.0.1:{args.port}, or stop the other copy (Ctrl+C in its window), "
                         f"or start this one with --port {args.port + 1}.")
    engine = Engine(args.weights, args.videos, args.device)
    if not start_engine(engine):
        print(engine.stats.error)
    logging.getLogger("werkzeug").setLevel(logging.WARNING)  # no line per frame request
    print(f"Live tracker on http://127.0.0.1:{args.port}  (model {args.weights.name}, device {engine.device})")
    create_app(engine).run(host="127.0.0.1", port=args.port, threaded=True)


if __name__ == "__main__":
    main()
