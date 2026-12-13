import json, sys
sys.path.insert(0, '.')
from sheets import M, raw
from ultralytics import YOLO
model = YOLO('/mnt/user-data/uploads/Underwater Creature Detection/artifacts/training/lobster_detector/weights/best.pt')
out = {}
for i in range(0, len(M), 8):
    chunk = M[i:i+8]
    ims = [raw(m['id']) for m in chunk]
    res = model.predict(ims, imgsz=960, conf=0.05, iou=0.6, device='cpu', verbose=False)
    for m, r in zip(chunk, res):
        f = m['w'] / ims[0].shape[1]
        out[m['id']] = [[*(b * f).round(1).tolist(), round(float(s), 3)] for b, s in zip(r.boxes.xyxy.numpy(), r.boxes.conf.numpy())]
json.dump(out, open('cands.json', 'w'))
