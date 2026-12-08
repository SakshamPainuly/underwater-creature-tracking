from dataclasses import dataclass, asdict
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
# Set 100, Set 2000 and zExtra live under "Image Data/" (matches canonical.IMAGE_DATA).
DATA_ROOT = ROOT / "AI Lobster Training Dataset" / "Image Data"
ARTIFACT_ROOT = ROOT / "artifacts"

@dataclass
class PreprocessConfig:
    mask_vignette: bool = False
    green_balance: bool = False
    local_contrast: bool = False
    denoise: bool = False
    tile_size: int = 1280
    tile_overlap: float = 0.20

    def to_dict(self): return asdict(self)

def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
