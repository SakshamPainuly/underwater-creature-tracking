import nbformat as nbf
from pathlib import Path

cells = []
cells.append(nbf.v4.new_markdown_cell("""# U-Shape Transformer underwater enhancement for lobster images

This notebook reproduces the inference path used by the Kaggle notebook [underwater-image-enhancement](https://www.kaggle.com/code/ohmahler91/underwater-image-enhancement): the official U-Shape Transformer generator with the released `generator_795.pth` checkpoint. It randomly samples images, runs enhancement, and displays **original → model-native output → output resized to the original size**.

## Kaggle setup

1. Add your lobster image dataset with **Add Input**.
2. Add the model/checkpoint input used by the source notebook if it is available in your account. This notebook searches all of `/kaggle/input` for `generator_795.pth`.
3. Turn on **Internet** if the official GitHub repository must be cloned. If the checkpoint is missing, the notebook stops with an explicit message instead of silently using another model.
4. Run all cells. The final ZIP is written to `/kaggle/working/ushape_lobster_outputs.zip`.

The model was trained for general underwater enhancement, not lobster detection. Treat the enhanced images as candidates and check detector/segmentation performance on your own validation split before replacing the raw images."""))
cells.append(nbf.v4.new_markdown_cell("""## Audit of the linked model

- **Architecture:** U-Shape Transformer, combining channel-wise multi-scale feature fusion (CMSFFT) and spatial-wise global feature modeling (SGFMT).
- **Training:** the official implementation uses paired LSUI underwater images and a combined RGB/LAB/LCH loss. The source Kaggle notebook also references UIEB/EUVP data.
- **Inference behavior copied here:** every image is resized to 256×256, converted BGR→RGB, scaled to `[0,1]`, passed through the generator, and the fourth output (`output[3]`) is saved.
- **Practical limitation:** the 256×256 resize changes aspect ratio and can remove small lobster detail. The notebook therefore also saves a copy resized back to the original dimensions; this restores canvas size but cannot recover information lost by the model resize.
- **Evaluation:** without a clean reference image, PSNR/SSIM are unavailable. No-reference scores such as UCIQE/UIQM can be used as diagnostics, but they are not reliable enough to select the best enhancement by themselves. For detection, compare validation mAP/recall on raw versus enhanced images.

Sources: [official U-Shape Transformer repository](https://github.com/LintaoPeng/U-shape_Transformer_for_Underwater_Image_Enhancement), [paper](https://arxiv.org/abs/2111.11843), [linked Kaggle notebook](https://www.kaggle.com/code/ohmahler91/underwater-image-enhancement)."""))
cells.append(nbf.v4.new_code_cell("""from pathlib import Path
import os, sys, subprocess, json, random, zipfile
import numpy as np
import cv2
import matplotlib.pyplot as plt
from PIL import Image

INPUT_ROOT = Path('/kaggle/input')
WORK_ROOT = Path('/kaggle/working/ushape_lobster_outputs')
MODEL_NATIVE_DIR = WORK_ROOT / 'model_native_256'
RESTORED_DIR = WORK_ROOT / 'restored_original_size'
SHEET_PATH = WORK_ROOT / 'comparison_sheet.jpg'
MAX_IMAGES = 20                 # change to 100 after the small preview looks good
PREVIEW_COUNT = 6
RANDOM_SEED = 42
REPO_DIR = Path('/kaggle/working/U-shape_Transformer_for_Underwater_Image_Enhancement')
MODEL_NAME = 'generator_795.pth'

for d in (WORK_ROOT, MODEL_NATIVE_DIR, RESTORED_DIR): d.mkdir(parents=True, exist_ok=True)
random.seed(RANDOM_SEED)
print('GPU requested:', True)
print('Working folder:', WORK_ROOT)"""))
cells.append(nbf.v4.new_code_cell("""def find_first(root, name):
    hits = list(root.rglob(name)) if root.exists() else []
    return hits[0] if hits else None

checkpoint = find_first(INPUT_ROOT, MODEL_NAME)
if checkpoint is None:
    # Kaggle Model inputs sometimes rename or wrap the checkpoint inside a
    # version directory (for example output_2209_v30). Accept that layout.
    candidates = sorted(list(INPUT_ROOT.rglob('*.pth')) + list(INPUT_ROOT.rglob('*.pt')) + list(INPUT_ROOT.rglob('*.pth.tar')))
    preferred = [p for p in candidates if 'generator' in p.name.lower() or p.name.lower().startswith('g_')]
    if len(preferred) == 1:
        checkpoint = preferred[0]
    elif len(candidates) == 1:
        checkpoint = candidates[0]
repo_from_input = None
if INPUT_ROOT.exists():
    for p in INPUT_ROOT.rglob('Ushape_Trans.py'):
        repo_from_input = p.parent.parent; break

if repo_from_input:
    REPO_DIR = repo_from_input
elif not (REPO_DIR / 'net' / 'Ushape_Trans.py').exists():
    print('Cloning the official U-Shape Transformer implementation...')
    result = subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/LintaoPeng/U-shape_Transformer_for_Underwater_Image_Enhancement.git', str(REPO_DIR)], capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError('Could not clone the official repository. Enable Kaggle Internet or attach the repository as a Kaggle Dataset.\\n' + result.stderr)

if checkpoint is None:
    candidates = sorted(list(INPUT_ROOT.rglob('*.pth')) + list(INPUT_ROOT.rglob('*.pt')) + list(INPUT_ROOT.rglob('*.pth.tar')))
    if candidates:
        raise RuntimeError('The attached model input contains PyTorch files, but not the official U-Shape checkpoint generator_795.pth. The detected files (such as best_model.pth under latent_/physical_ folders) belong to a different HeniathV4 model and cannot be loaded by the U-Shape Generator class. Use the source Kaggle notebook directly for that model, or attach a checkpoint named generator_795.pth from the official U-Shape implementation. Detected files: ' + ', '.join(str(p) for p in candidates[:20]))
    raise FileNotFoundError('No PyTorch checkpoint was found under /kaggle/input. Expand the model version in the Input panel and attach its files, or upload a checkpoint.')

sys.path.insert(0, str(REPO_DIR))
import torch
from net.Ushape_Trans import Generator
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Repository:', REPO_DIR); print('Checkpoint:', checkpoint); print('Device:', device)"""))
cells.append(nbf.v4.new_code_cell("""def load_generator(path):
    model = Generator().to(device)
    state = torch.load(path, map_location='cpu')
    if isinstance(state, dict) and 'state_dict' in state: state = state['state_dict']
    if isinstance(state, dict) and 'model' in state and isinstance(state['model'], dict): state = state['model']
    clean = {k.replace('module.', '', 1) if k.startswith('module.') else k: v for k, v in state.items()}
    model.load_state_dict(clean, strict=True); model.eval(); return model

generator = load_generator(checkpoint)
print('Loaded U-Shape Transformer generator successfully.')"""))
cells.append(nbf.v4.new_code_cell("""IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
all_images = sorted(p for p in INPUT_ROOT.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
if not all_images: raise FileNotFoundError('No image files found under /kaggle/input. Attach your lobster image dataset and rerun this cell.')
sample = all_images if len(all_images) <= MAX_IMAGES else random.sample(all_images, MAX_IMAGES)
print(f'Found {len(all_images)} images; selected {len(sample)} with seed {RANDOM_SEED}.')

def read_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None: raise ValueError(f'OpenCV could not read {path}')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

def tensor_256(rgb):
    resized = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(resized.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
    return x.to(device)

def output_rgb(output):
    if isinstance(output, (list, tuple)): output = output[3]
    return output.detach().float().clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()

records = []
with torch.inference_mode():
    for path in sample:
        original = read_rgb(path); x = tensor_256(original)
        enhanced_native = (output_rgb(generator(x)) * 255.0).round().astype(np.uint8)
        enhanced_restored = cv2.resize(enhanced_native, (original.shape[1], original.shape[0]), interpolation=cv2.INTER_CUBIC)
        out_name = path.stem + '.png'
        Image.fromarray(enhanced_native).save(MODEL_NATIVE_DIR / out_name)
        Image.fromarray(enhanced_restored).save(RESTORED_DIR / out_name)
        records.append({'input': str(path), 'native_output': str(MODEL_NATIVE_DIR / out_name), 'restored_output': str(RESTORED_DIR / out_name), 'original_shape': list(original.shape)})
with open(WORK_ROOT / 'manifest.json', 'w') as f: json.dump(records, f, indent=2)
print(f'Enhanced {len(records)} images.')"""))
cells.append(nbf.v4.new_code_cell("""n = min(PREVIEW_COUNT, len(records))
fig, axes = plt.subplots(n, 3, figsize=(15, 4.5 * n))
if n == 1: axes = np.array([axes])
for row, rec in enumerate(records[:n]):
    original = read_rgb(Path(rec['input']))
    native = np.asarray(Image.open(rec['native_output']).convert('RGB'))
    restored = np.asarray(Image.open(rec['restored_output']).convert('RGB'))
    for col, (img, title) in enumerate([(original, 'Original'), (native, 'U-Shape output (256×256)'), (restored, 'Output resized to original')]):
        axes[row, col].imshow(img); axes[row, col].set_title(title); axes[row, col].axis('off')
fig.tight_layout(); fig.savefig(SHEET_PATH, dpi=140, bbox_inches='tight'); plt.show()
print('Saved comparison sheet:', SHEET_PATH)"""))
cells.append(nbf.v4.new_code_cell("""zip_path = Path('/kaggle/working/ushape_lobster_outputs.zip')
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
    for p in WORK_ROOT.rglob('*'):
        if p.is_file(): z.write(p, p.relative_to(WORK_ROOT.parent))
print('Download this file from the Kaggle Output panel:', zip_path)"""))
cells.append(nbf.v4.new_markdown_cell("""## How to judge the result for lobster detection

Use the restored images only after checking that lobster edges and small appendages remain visible. The decisive test is downstream: run the same detector/segmenter with identical train/validation splits and compare validation mAP, recall, and false positives on raw versus enhanced images. A visually pleasing result or a higher UCIQE/UIQM score alone is not evidence that detection will improve."""))

nb = nbf.v4.new_notebook(cells=cells)
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python', 'version': '3.x'}}
out = Path(__file__).with_name('Lobster_UShape_Transformer_Enhancement.ipynb')
nbf.write(nb, out)
print(out)
