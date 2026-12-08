"""Step 3: train the slug detector (YOLO) on the crops prepare.py wrote.

    python tritonia/train.py --work D:/tritonia_work --model yolo11s.pt --epochs 100

Weights end up in <work>/runs/<name>/weights/best.pt. If the lab PC kicks you off,
rerun with --resume and the same --name.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from common import load_json, save_json


class TrainingPaused(Exception):
    """Raised after an epoch is saved when the next epoch would not finish before the deadline."""


def pause_callback(deadline: float):
    """ultralytics callback: after each epoch (last.pt already saved), stop if the next epoch
    would run past `deadline`. The run stays resumable (unlike ultralytics' own `time`
    option, which also changes the number of epochs and so breaks like-for-like comparisons)."""
    import time
    state = {"t": time.time()}

    def cb(trainer):
        now = time.time()
        epoch_s, state["t"] = now - state["t"], now
        if now + 1.2 * epoch_s > deadline and trainer.epoch + 1 < trainer.epochs and not trainer.stop:
            raise TrainingPaused(f"paused after epoch {trainer.epoch + 1}/{trainer.epochs} (session time)")
    return cb


def run_train(work, model="yolo11s.pt", name="slug_yolo11s", epochs=100, imgsz=None, batch=-1, device="0", workers=8,
              patience=30, seed=0, resume=False, deadline=None):
    """Train (or resume) the detector. Returns best.pt, or None if paused at `deadline`
    (a time.time() value: on Kaggle, the end of the usable session). Run again to resume.
    The run folder is stamped with the dataset signature from prepare.py, so a later change
    of BOX/STRIDE/MAX_GAP/split is detected even though crops are rebuilt each session."""
    from ultralytics import YOLO

    work = Path(work)
    meta = load_json(work / "meta.json", {})
    imgsz = imgsz or (meta.get("profile") or {}).get("imgsz", 640)
    run_dir = work / "runs" / name
    if resume:
        last = run_dir / "weights" / "last.pt"
        if not last.exists():
            raise SystemExit(f"Nothing to resume: {last} missing")
        m = YOLO(str(last))
        if deadline:
            m.add_callback("on_fit_epoch_end", pause_callback(deadline))
        try:
            m.train(resume=True)
        except TrainingPaused as e:
            print(f"Training {e}. Run again to resume from {last}.")
            return None
    else:
        data = Path(meta.get("crops_dir", work / "yolo")) / "data.yaml"
        if not data.exists():
            raise SystemExit(f"{data} missing. Run prepare.py first.")
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "dataset_signature.txt").write_text(meta.get("signature", "unknown"))
        m = YOLO(model)
        if deadline:
            m.add_callback("on_fit_epoch_end", pause_callback(deadline))
        try:
            m.train(
            data=str(data), epochs=epochs, imgsz=imgsz, batch=batch, device=device,
            workers=workers, patience=patience, seed=seed, deterministic=True,
            project=str((work / "runs").resolve()), name=name, exist_ok=True,
            single_cls=True,
            # Cameras look down at a tank floor: up/down flips are as valid as left/right.
            fliplr=0.5, flipud=0.5,
            # Grey IR-like footage: colour jitter beyond brightness is meaningless.
            hsv_h=0.0, hsv_s=0.0, hsv_v=0.4,
            )
        except TrainingPaused as e:
            print(f"Training {e}. Run again to resume from {run_dir / 'weights' / 'last.pt'}.")
            return None
    best = run_dir / "weights" / "best.pt"
    meta = load_json(work / "meta.json", {})
    meta.setdefault("trained", {})[name] = {"model": model, "epochs": epochs,
                                            "imgsz": imgsz, "weights": str(best)}
    save_json(work / "meta.json", meta)
    print(f"Best weights: {best}")
    return best


def run_signature(work: Path, name: str) -> str | None:
    f = Path(work) / "runs" / name / "dataset_signature.txt"
    return f.read_text().strip() if f.exists() else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--model", default="yolo11s.pt", help="starting weights (downloaded automatically)")
    ap.add_argument("--name", default="slug_yolo11s")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, help="default: the profile's (640 for TIF crops, 960 for HD video)")
    ap.add_argument("--batch", type=int, default=-1, help="-1 = pick the largest that fits in GPU memory")
    ap.add_argument("--device", default="0", help="GPU index, or 'cpu'")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--hours", type=float, help="pause (resumably) before this many hours have passed")
    a = ap.parse_args()
    import time
    hours = vars(a).pop("hours")
    run_train(**vars(a), deadline=time.time() + hours * 3600 if hours else None)


if __name__ == "__main__":
    main()
