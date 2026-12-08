"""Build a standalone, readable notebook. Emit an apply_patch patch to stdout."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).parent
cells = []


def add(kind, source):
    cell = dict(cell_type=kind, metadata={}, source=source.strip().splitlines(keepends=True),
                id=f"green-lab-{len(cells):03d}")
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)


add("markdown", """
# Green underwater image enhancement laboratory

Run this notebook **by itself** in Kaggle with the extracted lobster dataset attached.
All algorithms below are ordinary, editable Python cells. No helper `.py` uploads,
YOLO checkpoint, or model training are needed. This notebook compares preprocessing;
it does not predict lobsters. Yellow rectangles are existing human annotations.

1. Run imports and definitions in order (definitions produce no image output).
2. Check `DATA_ROOT` in **Choose images**, or set `CUSTOM_IMAGE` to one original image.
3. Run **Compare images** to display five methods and identical enlarged crops.
4. Run **Inspect each stage** and inspect the diagnostics.
5. Optionally adjust settings and rerun comparison; each run gets a new output folder.
6. Optionally export one profile for future training, after reviewing it.

These NumPy/OpenCV methods run on **CPU**. GPU utilization should be zero here;
enable a GPU for YOLO training in the training notebook. Installing CUDA alone does
not accelerate these algorithms. Full-resolution operations may take several seconds
per image. Start with six images; do not process the entire dataset for every setting.

This is a research adaptation of color compensation and multiscale fusion, not a
reproduction of published metrics or an implementation of Water-Net/FUnIE-GAN/CPDM.
It can reveal existing contrast but cannot reliably recover missing scene detail.
Original PNGs are never modified. Saved enhancements have the same dimensions.
""")
add("code", """
# Kaggle normally includes these packages. If an import fails, install the
# missing package, then restart the session if requested by pip.
# %pip install numpy opencv-python-headless matplotlib pandas pyyaml tqdm

from dataclasses import dataclass, asdict
from pathlib import Path
from collections import Counter
import ast
import inspect
import hashlib
import json
import platform
import tempfile
import time
import math
import re
import random
import shutil

import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import yaml
from tqdm.auto import tqdm
from IPython.display import display, FileLink

print('Preprocessing backend: CPU / OpenCV', cv2.__version__)
""")
add("markdown", """
## Current preprocessing baseline

These two definitions are the exact current processor, included for comparison.
Its default denoising is retained for this baseline. The new profiles below default
to no denoising so you can inspect fine details before deciding whether to smooth them.
""")
for filename, names in [
    ("underwater_processing.py", {"ProcessingConfig", "preprocess_bgr"}),
    ("prepare_dataset.py", {"parse_labels", "discover", "assign_splits"}),
    ("enhancement_lab.py", None),
]:
    source = (ROOT / filename).read_text()
    if filename == "prepare_dataset.py":
        add("markdown", """
## Dataset checks and fixed deployment splits

The dataset mode expects the already-extracted 2,105 images and 1,864 label files.
It applies the documented Set 2000 negative-frame rule only to this expected dataset.
Incomplete or duplicated uploads stop with an error. Images from a deployment stay
together (seed 42, matching the full experiment notebook). Test images are excluded
from automatic preview selection. Custom images without labels are marked unlabeled.
""")
        add("code", 'PATTERN = re.compile(r"^(.+_\\d{8})_GP\\d+(?:scene|_)(\\d+)$")')
    if filename == "enhancement_lab.py":
        add("markdown", """
## Experimental enhancement algorithms

`balanced_contrast`: bounded weak-channel compensation → capped channel balance →
partial luminance stretch and CLAHE → gamma adjustment.

`fusion_mild` / `fusion_stronger`: the same corrected base feeds two parallel
branches (brightness and mild detail enhancement), combined with Laplacian pyramids.
Our weights use contrast, saturation and well-exposedness. These choices, gain caps,
and tone controls are adaptations, not the exact Ancuti formulation.

The border mask only recognizes near-black pixels connected to an edge. It never
assumes a circular field of view or crops the frame. It does not correct gradual
vignetting. Color balance is an estimate, not calibrated true-color reconstruction.
""")
    for node in ast.parse(source).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and (names is None or node.name in names):
            if filename == "enhancement_lab.py":
                description = ast.get_docstring(node)
                if description:
                    add("markdown", f"**{node.name.replace('_', ' ')}** — {description.splitlines()[0]}")
            start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
            add("code", "\n".join(source.splitlines()[start-1:node.end_lineno]))

add("markdown", """
## Choose images

Keep `CUSTOM_IMAGE = ""` to use the dataset. If the root path differs in your Kaggle
notebook, copy its path from the input panel into `DATA_ROOT`. Use the extracted raw
dataset only, not an entire project containing duplicate copies and generated images.

For a single external image, set `CUSTOM_IMAGE` and optionally `CUSTOM_LABEL`.
`MANUAL_ROI` is optional `(x1, y1, x2, y2)` in original image pixels for its crop.
The custom-image mode does not assign a training/test split or declare missing labels
to mean negative. Do not use held-out test images to select enhancement settings.
""")
add("code", """
DATA_ROOT = Path('/kaggle/input/datasets/harsh2035/underwater-lobster-detection')
CUSTOM_IMAGE = ''
CUSTOM_LABEL = ''
MANUAL_ROI = None
REVIEW_COUNT = 6
SEED = 42
PREFERRED_STEM = '06_HERR_08_CW_20200903_GP120003_00001'

if CUSTOM_IMAGE:
    source = Path(CUSTOM_IMAGE)
    if not source.is_file():
        raise FileNotFoundError(source)
    label_text = Path(CUSTOM_LABEL).read_text() if CUSTOM_LABEL else ''
    boxes = parse_labels(label_text, source.name) if CUSTOM_LABEL else []
    ROWS = []
    REVIEW_ROWS = [dict(image_id=source.stem, source=str(source), boxes=boxes,
                       split='external', label_text=label_text,
                       annotation_status='labeled' if CUSTOM_LABEL else 'unlabeled')]
else:
    if not DATA_ROOT.is_dir():
        raise FileNotFoundError(f'Edit DATA_ROOT to your extracted dataset path: {DATA_ROOT}')
    ROWS = discover(DATA_ROOT)
    SPLIT_ASSIGNMENT = assign_splits(ROWS, seed=SEED)
    REVIEW_ROWS = select_review_rows(ROWS, count=REVIEW_COUNT, preferred_stem=PREFERRED_STEM)
    print('Images:', len(ROWS), '| Deployments:', len(SPLIT_ASSIGNMENT))
    print('Split counts:', dict(Counter(r['split'] for r in ROWS)))
    print('Confirmed negative images:', sum(r['background'] for r in ROWS))
    if not any(r['image_id'] == PREFERRED_STEM for r in REVIEW_ROWS):
        print('Preferred image absent or held out: using training/validation examples.')

display(pd.DataFrame([{'image': r['image_id'], 'split': r['split'],
                      'annotation_boxes': len(r['boxes'])} for r in REVIEW_ROWS]))
""")
add("markdown", """
## Compare images

The top row shows the full frame, with human annotation boxes. The bottom row
shows the **same crop coordinates** for every method, using the smallest annotated
lobster when available. A negative/unlabeled frame uses a center crop unless you
provide a manual ROI. Saved method PNGs contain no rectangles or labels.

Try the defaults first. You may edit a profile below, then rerun this cell and the
comparison cell. Settings are experimental controls, not tuned model hyperparameters.
""")
add("code", """
PROFILES = enhancement_profiles()
# Example adjustment (optional):
# PROFILES['fusion_custom'] = EnhancementConfig(
#     method='fusion', compensation=0.5, max_gain=4.0,
#     stretch=0.4, gamma=0.9, clahe_mix=0.2, sharpen=0.1)

display(pd.DataFrame({name: asdict(config) for name, config in PROFILES.items()}).T)
""")
add("code", """
OUTPUT_PARENT = Path('/kaggle/working/enhancement_reviews')
OUTPUT_PARENT.mkdir(parents=True, exist_ok=True)
REVIEW_DIR = Path(tempfile.mkdtemp(prefix='review-', dir=OUTPUT_PARENT))
all_diagnostics = []
for row in tqdm(REVIEW_ROWS, desc='Compare profiles', unit='image'):
    fig, records = compare_image(
        row, PROFILES, REVIEW_DIR, manual_roi=MANUAL_ROI if CUSTOM_IMAGE else None)
    display(fig)
    plt.close(fig)
    all_diagnostics.extend(records)

DIAGNOSTICS = pd.DataFrame(all_diagnostics)
DIAGNOSTICS.to_csv(REVIEW_DIR / 'diagnostics.csv', index=False)
archive_processor(REVIEW_DIR / 'enhancement_processor.py')
(REVIEW_DIR / 'run_config.json').write_text(json.dumps({
    'seed': SEED, 'backend': 'CPU', 'opencv': cv2.__version__, 'numpy': np.__version__,
    'profiles': {name: asdict(config) for name, config in PROFILES.items()},
    'processor_sha256': hashlib.sha256((REVIEW_DIR / 'enhancement_processor.py').read_bytes()).hexdigest(),
    'interpretation': 'Image quality proxies; no detector accuracy measured'
}, indent=2))
print('Saved full-resolution outputs and comparison figures to:', REVIEW_DIR)
""")
add("markdown", """
## Inspect each stage

Choose the displayed image index and profile. The two fusion branches start from
the same corrected base; the stage figure labels them accordingly. This cell only
previews the selected image. It does not preprocess already-enhanced outputs.
""")
add("code", """
STAGE_IMAGE_INDEX = 0
STAGE_PROFILE = 'fusion_mild'
stage_raw = cv2.imread(REVIEW_ROWS[STAGE_IMAGE_INDEX]['source'])
stage_fig = show_enhancement_stages(stage_raw, PROFILES[STAGE_PROFILE])
display(stage_fig)
stage_fig.savefig(REVIEW_DIR / 'processing_stages.jpg', dpi=120)
plt.close(stage_fig)
""")
add("markdown", """
## Diagnostics and review notes

Brightness and contrast use normalized grayscale values. `green_ratio` is mean G
divided by mean (R+B)/2; moving toward 1 is not proof of correct colors (algae can
really be green). `clipped_pct` counts pixels with any channel at least 254;
`dark_pct` counts grayscale values at most 8. The **same original valid-pixel mask**
is used for every method. These are descriptive checks, not restoration accuracy,
PSNR/SSIM against a clean reference, or YOLO mAP. There is no automatic winner.

Inspect lobster outlines, antennae, seabed texture, equipment, negative frames,
halos and bright clipped patches. Enhanced edges can also be amplified noise.
Select final settings using detection performance on validation deployments, not
these proxies alone. The existing weak predictions do not establish their cause.
""")
add("code", """
display(DIAGNOSTICS.round(4))
display(DIAGNOSTICS.groupby('profile').mean(numeric_only=True).round(4))
notes = []
for row in REVIEW_ROWS:
    for profile in PROFILES:
        notes.append(dict(image_id=row['image_id'], profile=profile,
                          lobster_detail='', color_cast='', halos_or_noise='',
                          missing_or_altered_features='', equipment_confusion='', notes=''))
pd.DataFrame(notes).to_csv(REVIEW_DIR / 'manual_review_template.csv', index=False)
review_zip = shutil.make_archive(str(REVIEW_DIR), 'zip', root_dir=REVIEW_DIR)
display(FileLink(review_zip))
print('Download the ZIP or save Kaggle version outputs before ending the session.')
""")
add("markdown", """
## Optional: export one selected profile for future detector training

Leave this disabled until review is complete. Exporting all 2,105 full-resolution
images costs CPU time and disk space. One profile is applied once to raw images
in all three fixed splits. No test previews or test-based tuning are performed.
The export preserves labels and writes a manifest, YAML, exact profile, processor,
checksums and completion status. Duplicate image contents fail validation.

This dataset is a **separate experiment input**. The current full-training notebook's
preparation cell would recreate its old preprocessing; do not point it at these
already-processed PNGs or combine the notebooks end to end. Future training must
use the exported `dataset/lobster.yaml` directly and archive the enhancement profile
with its checkpoint. Future raw-image inference must call `enhance_bgr` with that
same profile once. Merely changing preprocessing at inference is not a fair test.
""")
add("code", """
EXPORT_DATASET = False
SELECTED_PROFILE = 'fusion_mild'  # Initial candidate, NOT a validated winner.

if EXPORT_DATASET:
    if not ROWS:
        raise ValueError('Dataset export requires dataset mode, not a custom image.')
    # Freeze the settings for this export; editing PROFILES later does not change it.
    EXPORT_DIR = export_enhanced_dataset(
        ROWS, '/kaggle/working/enhancement_datasets', SELECTED_PROFILE,
        PROFILES[SELECTED_PROFILE])
    print('Ready dataset:', EXPORT_DIR / 'dataset' / 'lobster.yaml')
    print('Keep enhancement_profile.json and enhancement_processor.py for inference.')
else:
    print('Preview complete. Full dataset export remains disabled.')
""")
add("markdown", """
## Research basis and limitations

- [Ancuti et al., Color Balance and Fusion for Underwater Image Enhancement, TIP 2018](https://research.dial.uclouvain.be/entities/publication/a36d0652-c8d0-4b14-8c67-7b136c4e12ba):
  motivates compensation, balance and fusion. Our implementation is an adaptation.
- [Water-Net / UIEB](https://li-chongyi.github.io/proj_benchmark.html): useful future
  learned baseline; not implemented or benchmarked here.
- [FUnIE-GAN](https://arxiv.org/abs/1903.09766): future learned baseline with
  downstream perception experiments. Its example 256×256 resizing needs special
  scrutiny for tiny lobsters; no pretrained model is downloaded here.
- [CPDM](https://www.nature.com/articles/s41598-024-82803-y) and
  [LOBSTgER-enhance](https://arxiv.org/html/2602.05163v1): diffusion candidates for a
  separate study requiring fidelity checks. These methods are not used here.

Preserving pixel coordinates does not guarantee preservation of every visual cue.
Green illumination, scattering and missing red-channel signal cannot be completely
undone by a simple color transform. Video temporal consistency and detection gains
remain to be evaluated. Do not describe these results as true-color recovery,
deblurring, super-resolution, or proven detection improvement.
""")

book = dict(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.11"}}, nbformat=4, nbformat_minor=5)
destination = ROOT / "Lobster_Green_Enhancement_Lab.ipynb"
content = json.dumps(book, indent=2, ensure_ascii=False) + "\n"
print("*** Begin Patch")
if destination.exists():
    print(f"*** Delete File: {destination}")
print(f"*** Add File: {destination}")
print("\n".join("+" + line for line in content.splitlines()))
print("*** End Patch")
