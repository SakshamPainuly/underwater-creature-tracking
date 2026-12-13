"""Execute both notebooks with real review images and exercise edge cases."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile
import cv2
import numpy as np
import nbformat
from nbclient import NotebookClient
from jupyter_client.kernelspec import KernelSpecManager

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'artifacts/paper_notebook_review'
INPUT = OUT / 'input'
INPUT.mkdir(parents=True, exist_ok=True)
raw_paths = sorted((ROOT / 'artifacts/enhancement_review/dataset-review-aypch0ny').glob('*/raw.png'))
assert len(raw_paths) == 7
checksums = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in raw_paths}
for p in raw_paths:
    shutil.copyfile(p, INPUT / (p.parent.name+'.png'))
# Exercise ZIP reading without extraction and malformed-image error logging.
with zipfile.ZipFile(INPUT/'archive.zip', 'w') as z:
    z.writestr('nested/odd.png', cv2.imencode('.png', np.random.default_rng(0).integers(0, 256, (65, 97, 3), dtype=np.uint8))[1].tobytes())
    z.writestr('__MACOSX/._ignored.png', b'ignored')
(INPUT/'broken.png').write_bytes(b'not an image')

kernel_root = OUT / 'kernels'
kernel = kernel_root / 'paper-review'
kernel.mkdir(parents=True, exist_ok=True)
(kernel/'kernel.json').write_text(json.dumps({'argv': ['/opt/anaconda3/bin/python', '-m', 'ipykernel_launcher', '-f', '{connection_file}'], 'display_name': 'Paper review', 'language': 'python'}))
manager = KernelSpecManager(kernel_dirs=[str(kernel_root)])
reports = {}
comparison = []
for filename in ('Lobster_Paper_01_Fusion_2012.ipynb', 'Lobster_Paper_17_ACCDF.ipynb'):
    notebook_path = ROOT/'kaggle'/filename
    nb = nbformat.read(notebook_path, as_version=4)
    nbformat.validate(nb)
    output_root = OUT/notebook_path.stem
    nb.cells[2].source = nb.cells[2].source.replace("Path('/kaggle/input')", repr(INPUT).__str__().replace('PosixPath(', 'Path('))
    # Replace just OUTPUT_ROOT in the config, preserving all algorithm parameters.
    nb.cells[2].source = '\n'.join('OUTPUT_ROOT = Path('+repr(str(output_root))+')' if line.startswith('OUTPUT_ROOT =') else line for line in nb.cells[2].source.splitlines())
    nb.cells[2].source = nb.cells[2].source.replace('PREVIEW_COUNT = 6', 'PREVIEW_COUNT = 2')
    client = NotebookClient(nb, timeout=600, kernel_name='paper-review', resources={'metadata': {'path': str(ROOT)}})
    from jupyter_client import KernelManager
    client.km = KernelManager(kernel_name='paper-review', kernel_spec_manager=manager)
    try:
        client.execute()
    finally:
        if client.km is not None and client.km.has_kernel:
            client.km.shutdown_kernel(now=True)
    nbformat.write(nb, OUT/(notebook_path.stem+'.executed.ipynb'))
    image_outputs = sum('image/png' in o.get('data', {}) for cell in nb.cells for o in cell.get('outputs', []))
    assert image_outputs >= 2
    run = sorted(output_root.iterdir())[-1]
    records = [json.loads(line) for line in (run/'manifest.jsonl').read_text().splitlines()]
    assert len(records) == 9, len(records)
    assert sum(r['success'] for r in records) == 8
    assert any(not r['success'] and r['source']=='broken.png' for r in records)
    # Check notebook definitions directly for numerical and geometric invariants.
    scope = {}
    for i in (1, 2, 5, 6):
        exec(nb.cells[i].source, scope)
    rng = np.random.default_rng(123)
    fixtures = [np.zeros((32, 33, 3), np.uint8), np.full((32, 33, 3), 128, np.uint8),
                rng.integers(0, 256, (65, 97, 3), dtype=np.uint8),
                rng.integers(0, 256, (3, 5, 3), dtype=np.uint8)]
    depleted = fixtures[2].copy(); depleted[..., 0] = 0; depleted[..., 2] = 0
    fixtures.append(depleted)
    bordered = fixtures[2].copy(); bordered[:5] = 0; bordered[:, :5] = 0
    fixtures.append(bordered)
    fixtures.append(np.full((1080, 1920, 3), 128, np.uint8))
    for image in fixtures:
        original = image.copy()
        out, _, _ = scope['enhance'](image)
        assert out.shape == image.shape and out.dtype == np.uint8
        assert np.array_equal(image, original)
        assert np.array_equal(out, scope['enhance'](image)[0])
        mask = scope['scene_mask'](image.astype(np.float32)/255)
        assert np.array_equal(out[~mask], image[~mask])
    for image in fixtures[:2]:
        assert np.array_equal(scope['enhance'](image)[0], image)
    assert np.array_equal(scope['enhance'](fixtures[-1])[0], fixtures[-1])
    identity = dict(scope['PARAMS'], output_blend=0)
    assert np.array_equal(scope['enhance'](fixtures[2], identity)[0], fixtures[2])
    if 'hsv_stretch' in scope['PARAMS']:
        hsv = scope['enhance'](fixtures[2], dict(scope['PARAMS'], hsv_stretch=True))[0]
        assert hsv.shape == fixtures[2].shape
    # Fusion must reconstruct identical inputs, including odd pyramid dimensions.
    f = fixtures[2].astype(np.float32)/255
    fused, w = scope['fuse'](f, f, np.ones(f.shape[:2], bool), 5)
    assert np.max(np.abs(fused-f)) < 1e-5
    assert np.allclose(w, .5)
    # Read all saved outputs; verify full-resolution shape and matching source.
    output_map = {}
    for r in records:
        if r['success']:
            image = cv2.imread(str(run/r['output']))
            assert list(image.shape) == r['shape']
            output_map[r['source']] = run/r['output']
    comparison.append(output_map)
    reports[filename] = {'executed_all_cells': True, 'displayed_png_outputs': image_outputs,
                         'real_images': 7, 'zip_images': 1, 'expected_decode_errors': 1,
                         'edge_fixtures': len(fixtures), 'run': str(run)}
    print(filename, 'PASS', flush=True)

# A compact review sheet with all seven real inputs and both outputs.
from PIL import Image, ImageDraw
sheet = Image.new('RGB', (1200, 7*251+35), 'white')
draw = ImageDraw.Draw(sheet)
for i, title in enumerate(('Original', 'Paper 1: bounded fusion', 'Paper 17: ACCDF')):
    draw.text((i*400+10, 10), title, fill='black')
for row, p in enumerate(raw_paths):
    name = p.parent.name+'.png'
    for col, q in enumerate((p, comparison[0][name], comparison[1][name])):
        image = Image.open(q).convert('RGB'); image.thumbnail((400, 225))
        sheet.paste(image, (col*400, 35+row*251))
    draw.text((5, 35+row*251+226), p.parent.name, fill='black')
sheet.save(OUT/'comparison.jpg', quality=93)
assert checksums == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in raw_paths}
(OUT/'verification.json').write_text(json.dumps(reports, indent=2))
print('All checks passed. Originals unchanged.')
