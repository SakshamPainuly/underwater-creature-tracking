"""Execute the grayscale notebook on 100 images and verify approved-preview parity."""
from pathlib import Path
import json
import zipfile
import hashlib
import nbformat
import cv2
import numpy as np
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'artifacts/grayscale_notebook_review'
OUT.mkdir(parents=True,exist_ok=True)
nb=nbformat.read(ROOT/'kaggle/Lobster_Strongest_Channel_Grayscale.ipynb',4)
nbformat.validate(nb)
nb.cells[2].source='\n'.join(
    'INPUT_ROOT = Path('+repr(str(ROOT/'AI Lobster Training Dataset'))+')' if l.startswith('INPUT_ROOT =') else
    'OUTPUT_ROOT = Path('+repr(str(OUT/'runs'))+')' if l.startswith('OUTPUT_ROOT =') else
    'PREVIEW_COUNT = 2' if l.startswith('PREVIEW_COUNT =') else l
    for l in nb.cells[2].source.splitlines())
kernel_root=OUT/'kernels';kernel=kernel_root/'grayscale-review'
kernel.mkdir(parents=True,exist_ok=True)
(kernel/'kernel.json').write_text(json.dumps({'argv':['/opt/anaconda3/bin/python','-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'Grayscale review','language':'python'}))
client=NotebookClient(nb,timeout=900,kernel_name='grayscale-review')
client.km=KernelManager(kernel_name='grayscale-review',kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel_root)]))
try:client.execute()
finally:
    if client.km is not None and client.km.has_kernel:client.km.shutdown_kernel(now=True)
nbformat.write(nb,OUT/'Lobster_Strongest_Channel_Grayscale.executed.ipynb')
run=sorted(p for p in (OUT/'runs').iterdir() if p.is_dir())[-1]
records=[json.loads(l) for l in (run/'manifest.jsonl').read_text().splitlines()]
assert len(records)==100 and len({r['decoded_sha256'] for r in records})==100
archive=Path(str(run)+'_grayscale.zip')
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert len([s for s in z.namelist() if s.startswith('images/')])==100
    assert 'gallery.html' in z.namelist() and 'settings.json' in z.namelist()
scope={}
for i in (1,2,4,5):exec(nb.cells[i].source,scope)
prior=ROOT/'artifacts/alternative_enhancement_review'
for i in (1,2,3):
    original=cv2.cvtColor(cv2.imread(str(prior/f'case_{i}/original.png')),cv2.COLOR_BGR2RGB)
    expected=cv2.cvtColor(cv2.imread(str(prior/f'case_{i}/strongest_channel_gray.png')),cv2.COLOR_BGR2RGB)
    actual,_=scope['enhance_grayscale'](original)
    assert np.array_equal(actual,expected),f'Preview parity failed for case {i}'
for record in records:
    source_path=scope['INPUT_ROOT']/record['source']
    if source_path.is_file():
        original=scope['read_rgb'](dict(path=str(source_path),member=None))
        assert hashlib.sha256(str(original.shape).encode()+original.tobytes()).hexdigest()==record['decoded_sha256']
        mask=scope['scene_mask'](original)
        enhanced=cv2.cvtColor(cv2.imread(str(run/record['output'])),cv2.COLOR_BGR2RGB)
        assert enhanced.shape==original.shape
        assert np.array_equal(enhanced[~mask],original[~mask])
        assert np.array_equal(enhanced[...,0][mask],enhanced[...,1][mask])
        assert np.array_equal(enhanced[...,1][mask],enhanced[...,2][mask])

# Exercise full-dataset mode on a small isolated fixture set, not the real dataset.
fixtures=OUT/'fixtures';fixtures.mkdir(exist_ok=True)
image=np.random.default_rng(8).integers(0,256,(65,97,3),dtype=np.uint8)
image[:4]=0
cv2.imwrite(str(fixtures/'odd.png'),image)
cv2.imwrite(str(fixtures/'duplicate.png'),image)
cv2.imwrite(str(fixtures/'black.png'),np.zeros((32,33,3),np.uint8))
cv2.imwrite(str(fixtures/'flat.png'),np.full((32,33,3),128,np.uint8))
(fixtures/'corrupt.png').write_bytes(b'bad image')
with zipfile.ZipFile(fixtures/'test.zip','w') as z:
    z.writestr('gray16.png',cv2.imencode('.png',np.arange(1024,dtype=np.uint16).reshape(32,32)*64)[1].tobytes())
scope.update(INPUT_ROOT=fixtures,OUTPUT_ROOT=OUT/'fixture_runs',SAMPLE_SIZE=None,PREVIEW_COUNT=0)
exec(nb.cells[7].source,scope)
assert len(scope['records'])==4
assert len(scope['skipped'])==2
assert any(r['reason']=='duplicate decoded image' for r in scope['skipped'])
result=dict(executed_all_cells=True,real_images=100,enhanced_pngs=100,
            zip_integrity=True,approved_previews_pixel_identical=3,
            grayscale_scene_channels=True,borders_and_geometry_preserved=True,
            full_dataset_mode_fixture_test=True,run=str(run),download_zip=str(archive))
(OUT/'verification.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2));print('PASS')
