from pathlib import Path
import copy
import nbformat as nbf
root = Path(__file__).resolve().parent
old = nbf.read(root / 'Lobster_Green_Enhancement_Lab.ipynb', 4)
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [md('''# Green enhancement — preserve your dataset folders

1. Attach your **extracted dataset** to Kaggle. Nested folders are supported.
2. Set `DATA_ROOT` below to the dataset's folder (copy its path from Kaggle Input).
3. Run All. Download the ZIP shown by the last cell.

Every supported image beneath DATA_ROOT is enhanced, including images in nested folders. Paths inside the ZIP exactly match paths relative to DATA_ROOT; original filenames and extensions are retained. Labels, metadata, and other non-image files are copied byte-for-byte. Empty folders are retained. Inputs remain unchanged.

Uses the existing Green Enhancement Lab functions and defaults to `fusion_mild`. CPU is sufficient; no checkpoint, GPU, or Internet is needed. You can select `balanced_contrast` or `fusion_stronger` in the settings cell.

Supported image extensions: PNG, JPG/JPEG, BMP, TIF/TIFF, WEBP. Ordinary 8-bit single-frame images are supported. Alpha transparency is retained; grayscale inputs are enhanced as three-channel images. Unsupported bit depths or multi-frame images stop the run rather than silently losing content. Nested ZIP/archive files are copied, not unpacked: extract image archives before attaching the dataset.

Output resolution is unchanged. JPEG outputs are re-encoded at quality 95. Image metadata such as EXIF may not be retained. The ZIP contains only your dataset; the processing manifest and previews are saved separately. Enhancement is not proof of improved detector accuracy.
'''),copy.deepcopy(old.cells[1])]
for i in [3,4,11,13,15,17,19,21,23,25,27]:cells.append(copy.deepcopy(old.cells[i]))
cells.append(code('''# REQUIRED: copy the dataset folder path from Kaggle's Input panel.
DATA_ROOT = Path('/kaggle/input/your-dataset-folder')
OUTPUT_PARENT = Path('/kaggle/working')
SELECTED_PROFILE = 'fusion_mild'
PREVIEW_COUNT = 6

CONFIG = enhancement_profiles()[SELECTED_PROFILE]
CONFIG.validate()
'''))
cells.append(code('''from PIL import Image
import zipfile

IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}

def inspect_dataset(source):
    source = Path(source).resolve()
    if not source.is_dir():
        raise FileNotFoundError(f'Set DATA_ROOT to your extracted dataset folder. Not found: {source}')
    entries = sorted(source.rglob('*'))
    if any(p.is_symlink() for p in entries):
        raise ValueError('Dataset contains symbolic links. Attach ordinary files/folders instead.')
    images = [p for p in entries if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    if not images:
        raise ValueError('No supported images found. Extract image archives before attaching the dataset.')
    return source, entries, images

DATA_ROOT, ENTRIES, IMAGES = inspect_dataset(DATA_ROOT)
print('Input root:', DATA_ROOT)
print('Images to enhance:', len(IMAGES))
print('Other files to copy:', sum(p.is_file() for p in ENTRIES) - len(IMAGES))
print('Example relative paths:')
for p in IMAGES[:10]:
    print(' ', p.relative_to(DATA_ROOT))
'''))
cells.append(code('''def enhance_file(source, destination, config):
    with Image.open(source) as meta:
        if getattr(meta, 'n_frames', 1) != 1:
            raise ValueError(f'Multi-frame image requires explicit handling: {source}')
    frame = cv2.imread(str(source), cv2.IMREAD_UNCHANGED)
    if frame is None or frame.dtype != np.uint8:
        raise ValueError(f'Expected a readable 8-bit image: {source}')
    alpha = None
    if frame.ndim == 2:
        raw = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif frame.ndim == 3 and frame.shape[2] == 4:
        raw, alpha = frame[:, :, :3], frame[:, :, 3].copy()
    elif frame.ndim == 3 and frame.shape[2] == 3:
        raw = frame
    else:
        raise ValueError(f'Unsupported image shape {frame.shape}: {source}')
    enhanced = enhance_bgr(raw, config)
    assert enhanced.shape == raw.shape
    saved = np.dstack([enhanced, alpha]) if alpha is not None else enhanced
    destination.parent.mkdir(parents=True, exist_ok=True)
    options = [cv2.IMWRITE_JPEG_QUALITY, 95] if source.suffix.lower() in {'.jpg', '.jpeg'} else []
    if not cv2.imwrite(str(destination), saved, options):
        raise IOError(f'Could not save {destination}')
    return raw, enhanced

OUTPUT_PARENT.mkdir(parents=True, exist_ok=True)
if OUTPUT_PARENT.resolve().is_relative_to(DATA_ROOT):
    raise ValueError('OUTPUT_PARENT must be outside DATA_ROOT.')
RUN_DIR = Path(tempfile.mkdtemp(prefix='green_nested_', dir=OUTPUT_PARENT))
DATASET_OUTPUT = RUN_DIR / 'enhanced_dataset'
DATASET_OUTPUT.mkdir()
records, failures, previewed = [], [], 0
preview_dir = RUN_DIR / 'previews'
preview_dir.mkdir()
for path in tqdm(ENTRIES, desc='Enhance images / copy other files'):
    relative = path.relative_to(DATA_ROOT)
    target = DATASET_OUTPUT / relative
    try:
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix.lower() in IMAGE_EXTS:
            raw, enhanced = enhance_file(path, target, CONFIG)
            records.append({'path': relative.as_posix(), 'action': 'enhanced', 'shape': list(raw.shape)})
            if previewed < PREVIEW_COUNT:
                fig, axes = plt.subplots(1, 2, figsize=(14, 6))
                for ax, image, title in zip(axes, [raw, enhanced], ['Original', SELECTED_PROFILE]):
                    ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)); ax.set_title(title); ax.axis('off')
                fig.suptitle(relative.as_posix()); fig.tight_layout()
                fig.savefig(preview_dir / f'{previewed + 1:02d}.jpg', dpi=120)
                plt.show(); plt.close(fig)
                previewed += 1
        else:
            shutil.copyfile(path, target)
            records.append({'path': relative.as_posix(), 'action': 'copied'})
    except Exception as exc:
        failures.append({'path': relative.as_posix(), 'error': str(exc)})
        print('Failed:', relative, exc)
(RUN_DIR / 'manifest.json').write_text(json.dumps(records, indent=2))
(RUN_DIR / 'settings.json').write_text(json.dumps(asdict(CONFIG), indent=2))
(RUN_DIR / 'failures.json').write_text(json.dumps(failures, indent=2))
if failures:
    raise RuntimeError(f'{len(failures)} files failed. No complete ZIP will be produced. Inspect {RUN_DIR / "failures.json"}.')
expected = {p.relative_to(DATA_ROOT).as_posix() for p in ENTRIES}
actual = {p.relative_to(DATASET_OUTPUT).as_posix() for p in DATASET_OUTPUT.rglob('*')}
assert actual == expected, 'Output folder structure differs from input.'
print('Complete: enhanced', len(IMAGES), 'images. Folder structure verified.')
'''))
cells.append(code('''if failures:
    raise RuntimeError('Resolve failed files and rerun before creating the ZIP.')
ZIP_PATH = RUN_DIR / 'enhanced_dataset.zip'
with zipfile.ZipFile(ZIP_PATH, 'w', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as archive:
    for path in sorted(DATASET_OUTPUT.rglob('*')):
        archive.write(path, arcname=path.relative_to(DATASET_OUTPUT).as_posix())
print('Download your enhanced dataset ZIP:', ZIP_PATH)
display(FileLink(str(ZIP_PATH)))
print('Processing report (outside dataset ZIP):', RUN_DIR / 'manifest.json')
'''))
nb=nbf.v4.new_notebook(cells=cells, metadata=copy.deepcopy(old.metadata))
for c in nb.cells:
    if c.cell_type=='code':
        c.outputs=[];c.execution_count=None
        compile(c.source,'<cell>','exec')
nbf.validate(nb)
p=root/'Lobster_Green_Enhance_Nested_Dataset.ipynb'
nbf.write(nb,p)
print(p)
