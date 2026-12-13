"""Deterministic underwater preprocessing, shared by preparation and inference."""
from dataclasses import dataclass, asdict
import numpy as np
import cv2

@dataclass(frozen=True)
class ProcessingConfig:
    version: str = "underwater-v1"
    mask_border: bool = True
    white_balance: bool = True
    clahe: bool = True
    denoise: bool = True
    black_threshold: int = 8
    max_gain: float = 2.0
    clahe_clip: float = 2.0
    clahe_grid: int = 8
    bilateral_diameter: int = 5
    bilateral_sigma_color: float = 15.0
    bilateral_sigma_space: float = 3.0

    def to_dict(self):
        return asdict(self)

def preprocess_bgr(frame, config=None):
    config = config or ProcessingConfig()
    if frame is None or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("Expected an 8-bit, three-channel BGR image.")
    if config.version != "underwater-v1":
        raise ValueError("Unsupported processing version.")
    if not 0 <= config.black_threshold <= 32 or config.max_gain < 1:
        raise ValueError("Invalid border threshold or white-balance gain.")
    out = frame.copy()
    if not any((config.mask_border, config.white_balance, config.clahe, config.denoise)):
        return out

    # Detect near-black pixels connected to the edge. Never impose a circle
    # or crop: actual field of view and box coordinates remain unchanged.
    dark = (frame.max(axis=2) <= config.black_threshold).astype(np.uint8)
    border = np.zeros(frame.shape[:2], dtype=bool)
    if config.mask_border:
        _, components = cv2.connectedComponents(dark, connectivity=8)
        edge_ids = np.unique(np.concatenate((
            components[0], components[-1], components[:, 0], components[:, -1]
        )))
        edge_ids = edge_ids[edge_ids != 0]
        border = (dark != 0) & np.isin(components, edge_ids)
    valid = (~border) & (frame.max(axis=2) > config.black_threshold)
    if not valid.any():
        return frame.copy()
    if config.white_balance:
        # Gray-world estimate from visible pixels; cap gains to avoid severe
        # amplification in the weak red channel. This is not color calibration.
        means = frame[valid].mean(axis=0)
        gains = np.clip(means.mean() / np.maximum(means, 1), 1 / config.max_gain, config.max_gain)
        out = np.clip(out.astype(np.float32) * gains, 0, 255).astype(np.uint8)
    if config.denoise:
        # Small bilateral filter reduces noise while tending to preserve edges.
        out = cv2.bilateralFilter(out, config.bilateral_diameter,
                                  config.bilateral_sigma_color, config.bilateral_sigma_space)
    if config.clahe:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(
            clipLimit=config.clahe_clip,
            tileGridSize=(config.clahe_grid, config.clahe_grid)
        ).apply(lab[:, :, 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    out[border] = 0
    return out

