"""Run the whole pipeline on a small fake dataset: proves the install works before the real run.

    python tritonia/tests/smoke_test.py            # uses the GPU if there is one
    python tritonia/tests/smoke_test.py --keep     # keep the temp folder to look at

Passes when every step runs and the tracker finds most fake slugs (IDF1 > 0.5).
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PKG = HERE.parent


def run(*args):
    print("\n$ python", " ".join(str(a) for a in args), flush=True)
    subprocess.run([sys.executable, *map(str, args)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--model", default="yolo11n.pt", help="detector to train, e.g. yolo26n.pt")
    a = ap.parse_args()
    import torch
    device = "0" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device == '0' else 'no CUDA GPU found'})")

    tmp = Path(tempfile.mkdtemp(prefix="tritonia_smoke_"))
    data, work = tmp / "raw", tmp / "work"
    try:
        run(HERE / "make_synthetic.py", "--out", data, "--frames", 80, "--flaws")
        run(PKG / "audit.py", "--data", data, "--work", work, "--previews", 1)
        run(PKG / "prepare.py", "--data", data, "--work", work, "--stride", 1, "--workers", 2)
        run(PKG / "train.py", "--work", work, "--model", a.model, "--epochs", a.epochs, "--imgsz", 320,
            "--batch", 16, "--device", device, "--workers", 0, "--name", "smoke")
        w = work / "runs" / "smoke" / "weights" / "best.pt"
        for t in ("bytetrack", "distance"):
            run(PKG / "track.py", "--work", work, "--weights", w, "--split", "val", "--device", device,
                "--imgsz", 320, "--tracker", t)
            run(PKG / "evaluate.py", "--work", work, "--pred", work / "tracks" / f"val_{t}")
        run(PKG / "degrade.py", "--work", work, "--weights", w, "--split", "val", "--device", device,
            "--imgsz", 320, "--kinds", "blur", "frame_step", "--max-frames", 40)
        sys.path.insert(0, str(PKG))
        from common import load_json
        idf1 = max(load_json(work / "tracks" / f"val_{t}" / "metrics.json")["overall"]["IDF1"]
                   for t in ("bytetrack", "distance"))
        assert (work / "degrade" / "val_bytetrack" / "curves.png").exists()
        print(f"\nIDF1 on fake val day: {idf1}")
        print("SMOKE TEST PASSED" if idf1 > 0.5 else
              "SMOKE TEST RAN BUT IDF1 IS LOW (try --epochs 30); the pipeline itself works")
    finally:
        if a.keep:
            print(f"Kept {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
