import argparse, json
from .dataset import inspect_dataset, build_manifest, make_splits

def main():
    p=argparse.ArgumentParser(description="Underwater lobster pipeline")
    sub=p.add_subparsers(dest="command", required=True)
    sub.add_parser("inspect"); sub.add_parser("prepare"); sub.add_parser("splits"); sub.add_parser("dashboard")
    t=sub.add_parser("train"); t.add_argument("--model", default="yolo11n.pt"); t.add_argument("--epochs", type=int, default=50); t.add_argument("--imgsz", type=int, default=960); t.add_argument("--batch", type=int, default=2); t.add_argument("--device", default="auto"); t.add_argument("--dry-run", action="store_true")
    i=sub.add_parser("infer"); i.add_argument("--video", required=True); i.add_argument("--model", required=True); i.add_argument("--confidence", type=float, default=.25); i.add_argument("--frame-stride", type=int, default=1)
    a=p.parse_args()
    if a.command=="inspect": print(json.dumps(inspect_dataset(), indent=2))
    elif a.command=="prepare": print(build_manifest())
    elif a.command=="splits": print(json.dumps({k:len(v) for k,v in make_splits().items()}, indent=2))
    elif a.command=="infer":
        from .inference import run_video; print(run_video(a.video,a.model,confidence=a.confidence,frame_stride=a.frame_stride))
    elif a.command=="train":
        from .training import train
        best, _ = train(a.model, a.epochs, a.imgsz, a.batch, a.device, a.dry_run)
        print(json.dumps({"configuration" if a.dry_run else "best_model":str(best)}, indent=2))
    elif a.command=="dashboard":
        try: import uvicorn
        except ImportError: raise SystemExit("Install dashboard dependencies with: pip install -r requirements.txt")
        from .api import create_app; uvicorn.run(create_app(), host="127.0.0.1", port=8000)

if __name__ == "__main__":
    main()
