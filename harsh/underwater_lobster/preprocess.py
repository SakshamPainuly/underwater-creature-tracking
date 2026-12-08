"""Optional image preprocessing; raw inputs are never overwritten."""
import numpy as np

def preprocess(frame, config):
    try:
        import cv2
    except ImportError:
        if any((config.green_balance, config.local_contrast, config.denoise, config.mask_vignette)):
            raise RuntimeError("OpenCV is required for image preprocessing; install requirements.txt")
        return frame
    out = frame.copy()
    h, w = out.shape[:2]
    if config.mask_vignette:
        mask = np.zeros((h, w), np.uint8); cv2.circle(mask, (w//2, h//2), int(min(h,w)*0.49), 255, -1)
        out[mask == 0] = 0
    if config.green_balance:
        means = out.reshape(-1, 3).mean(axis=0); target = means.mean()
        for c in range(3): out[:,:,c] = np.clip(out[:,:,c].astype(np.float32) * target / max(means[c], 1), 0, 255)
    if config.local_contrast:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB); l,a,b = cv2.split(lab); l = cv2.createCLAHE(2.0, (8,8)).apply(l); out = cv2.cvtColor(cv2.merge((l,a,b)), cv2.COLOR_LAB2BGR)
    if config.denoise: out = cv2.GaussianBlur(out, (3,3), 0)
    return out.astype(np.uint8)
