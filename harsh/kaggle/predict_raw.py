"""Predict raw images with the model's saved preprocessing and operating threshold."""
from pathlib import Path
import argparse
import hashlib
import json
import cv2
from ultralytics import YOLO
from underwater_processing import ProcessingConfig, preprocess_bgr

def predict(image, output, device=None):
    root=Path(__file__).resolve().parent
    settings=json.loads((root/"inference_config.json").read_text())
    config=ProcessingConfig(**json.loads((root/"preprocessing.json").read_text()))
    with (root/"best.pt").open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=settings["model_sha256"]:
            raise ValueError("Checkpoint does not match the evaluated model.")
    raw=cv2.imread(str(image))
    if raw is None: raise ValueError("Cannot decode input image.")
    output=Path(output)
    if output.resolve()==Path(image).resolve(): raise ValueError("Choose an output distinct from the source.")
    if output.exists(): raise FileExistsError(output)
    result=YOLO(str(root/"best.pt")).predict(preprocess_bgr(raw,config),
        imgsz=settings["imgsz"],conf=settings["confidence"],iou=settings["iou"],
        device=device,verbose=False)[0]
    output.parent.mkdir(parents=True,exist_ok=True)
    if not cv2.imwrite(str(output),result.plot()): raise IOError(output)
    print("Saved:",output)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--image",required=True)
    parser.add_argument("--output",required=True)
    parser.add_argument("--device",default=None)
    args=parser.parse_args()
    predict(args.image,args.output,args.device)
