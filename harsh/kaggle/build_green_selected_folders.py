from pathlib import Path
import copy
import nbformat as nbf

root = Path(__file__).resolve().parent
source = nbf.read(root / 'Lobster_Green_Enhancement_Lab.ipynb', 4)
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [md('''# Green enhancement — Set 100 and zExtra Photos

Upload this notebook to Kaggle, attach the extracted dataset with **Set 100** and **zExtra Photos** folders intact, and Run All. CPU is sufficient; no checkpoint or Internet is needed.

Uses the exact enhancement functions from our Green Enhancement Lab. The default is its `fusion_mild` export profile. Change SELECTED_PROFILE below if you previously chose `balanced_contrast` or `fusion_stronger`.

All images in these two folders are processed at their original resolution. Set 2000 is excluded. Existing same-name TXT annotations are copied unchanged; images without annotations remain unlabeled (they are not assumed to be negative examples). No train/validation/test split is created. Outputs and a manifest are packaged in a downloadable ZIP.
'''), copy.deepcopy(source.cells[1])]
for i in [3,4,11,13,15,17,19,21,23,25,27]:
    cells.append(copy.deepcopy(source.cells[i]))
cells.append(code('''DATA_ROOT = Path('/kaggle/input')
OUTPUT_PARENT = Path('/kaggle/working')
SELECTED_PROFILE = 'fusion_mild'
PREVIEW_PER_FOLDER = 3
PROFILES = enhancement_profiles()
CONFIG = PROFILES[SELECTED_PROFILE]
CONFIG.validate()
print('Selected profile:', SELECTED_PROFILE, asdict(CONFIG))
'''))
cells.append(code('''def folder_key(name):
    return ''.join(c for c in name.lower() if c.isalnum())

folders = sorted(p for p in DATA_ROOT.rglob('*') if p.is_dir()
                 and folder_key(p.name) in {'set100', 'zextra', 'zextraphotos'})
found = {folder_key(p.name) for p in folders}
if 'set100' not in found or not (found & {'zextra', 'zextraphotos'}):
    raise FileNotFoundError('Attach the extracted Set 100 and zExtra Photos folders. Found: ' + str(folders))
IMAGE_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff', '.webp'}
paths = sorted({p for folder in folders for p in folder.rglob('*')
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS
                and '__MACOSX' not in p.parts and not p.name.startswith('._')})
if not paths:
    raise ValueError('No supported images in the selected folders.')
for folder in folders:
    print(folder, sum(p.is_relative_to(folder) for p in paths), 'images')
print('Total images:', len(paths))
'''))
cells.append(code('''OUTPUT_PARENT.mkdir(parents=True, exist_ok=True)
RUN_DIR = Path(tempfile.mkdtemp(prefix='green_set100_zextra_', dir=OUTPUT_PARENT))
records, failures = [], []
preview_counts = Counter()
for path in tqdm(paths, desc='Green enhancement'):
    relative = path.relative_to(DATA_ROOT)
    # Include the source extension to prevent PNG/JPEG stem collisions.
    output = RUN_DIR / 'images' / relative.parent / (path.name + '.png')
    label = path.with_suffix('.txt')
    try:
        raw = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if raw is None:
            raise ValueError('Image could not be read')
        enhanced = enhance_bgr(raw, CONFIG)
        assert enhanced.shape == raw.shape and enhanced.dtype == np.uint8
        output.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(output), enhanced):
            raise IOError('Could not save image')
        label_output = output.with_suffix('.txt')
        if label.is_file():
            shutil.copyfile(label, label_output)
        records.append(dict(source=str(path), output=str(output.relative_to(RUN_DIR)),
                            shape=list(raw.shape), profile=SELECTED_PROFILE,
                            annotation_status='provided' if label.is_file() else 'unlabeled',
                            label=str(label_output.relative_to(RUN_DIR)) if label.is_file() else None))
        folder = next(f for f in folders if path.is_relative_to(f))
        if preview_counts[str(folder)] < PREVIEW_PER_FOLDER:
            fig, axes = plt.subplots(1, 2, figsize=(14, 6))
            for ax, image, title in zip(axes, [raw, enhanced], ['Original', SELECTED_PROFILE]):
                ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)); ax.set_title(title); ax.axis('off')
            fig.suptitle(folder.name + ' / ' + path.name)
            fig.tight_layout()
            previews = RUN_DIR / 'previews'
            previews.mkdir(exist_ok=True)
            fig.savefig(previews / (hashlib.sha256(str(relative).encode()).hexdigest()[:16] + '.jpg'), dpi=120)
            plt.show(); plt.close(fig)
            preview_counts[str(folder)] += 1
    except Exception as exc:
        failures.append(dict(source=str(path), error=str(exc)))
        print('Failed:', path.name, exc)
(RUN_DIR / 'manifest.json').write_text(json.dumps(records, indent=2))
(RUN_DIR / 'failures.json').write_text(json.dumps(failures, indent=2))
(RUN_DIR / 'settings.json').write_text(json.dumps(asdict(CONFIG), indent=2))
print('Saved images:', len(records), '| Failures:', len(failures), '| Folder:', RUN_DIR)
'''))
cells.append(code('''zip_path = shutil.make_archive(str(RUN_DIR), 'zip', root_dir=RUN_DIR)
print('Download the ZIP from Kaggle Output:', zip_path)
display(FileLink(zip_path))
'''))
cells.append(copy.deepcopy(source.cells[55]))
nb = nbf.v4.new_notebook(cells=cells, metadata=copy.deepcopy(source.metadata))
for c in nb.cells:
    if c.cell_type == 'code':
        c.outputs=[]; c.execution_count=None
        compile(c.source, '<cell>', 'exec')
nbf.validate(nb)
p = root / 'Lobster_Green_Set100_zExtra.ipynb'
nbf.write(nb, p)
print(p)
