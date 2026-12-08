"""Execute the priority notebook and render comparisons from real lobster frames."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile
import cv2
import numpy as np
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT/'artifacts/priority_ancuti_2018_review'
INPUT = OUT/'input'
INPUT.mkdir(parents=True, exist_ok=True)
raw = sorted((ROOT/'artifacts/enhancement_review/dataset-review-aypch0ny').glob('*/raw.png'))
assert len(raw) == 7
hashes = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in raw}
for p in raw:
    shutil.copyfile(p, INPUT/(p.parent.name+'.png'))
with zipfile.ZipFile(INPUT/'archive.zip', 'w') as z:
    z.writestr('odd.png', cv2.imencode('.png', np.random.default_rng(0).integers(0,256,(65,97,3),dtype=np.uint8))[1].tobytes())
(INPUT/'broken.png').write_bytes(b'intentionally invalid')
kernel_root = OUT/'kernels'
kernel = kernel_root/'priority-review'
kernel.mkdir(parents=True, exist_ok=True)
(kernel/'kernel.json').write_text(json.dumps({'argv':['/opt/anaconda3/bin/python','-m','ipykernel_launcher','-f','{connection_file}'], 'display_name':'Priority review','language':'python'}))
nb = nbformat.read(ROOT/'kaggle/Lobster_Priority_Ancuti_2018.ipynb',4)
nbformat.validate(nb)
nb.cells[2].source = '\n'.join(
    'INPUT_ROOT = Path('+repr(str(INPUT))+')' if line.startswith('INPUT_ROOT =') else
    'OUTPUT_ROOT = Path('+repr(str(OUT/'runs'))+')' if line.startswith('OUTPUT_ROOT =') else
    'PREVIEW_COUNT = 2' if line.startswith('PREVIEW_COUNT =') else line
    for line in nb.cells[2].source.splitlines())
client = NotebookClient(nb, timeout=600, kernel_name='priority-review')
client.km = KernelManager(kernel_name='priority-review',kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel_root)]))
try:
    client.execute()
finally:
    if client.km is not None and client.km.has_kernel:
        client.km.shutdown_kernel(now=True)
nbformat.write(nb, OUT/'Lobster_Priority_Ancuti_2018.executed.ipynb')
pngs = sum('image/png' in o.get('data',{}) for c in nb.cells for o in c.get('outputs',[]))
assert pngs >= 3
run = sorted((OUT/'runs').iterdir())[-1]
records = [json.loads(s) for s in (run/'manifest.jsonl').read_text().splitlines()]
assert len(records)==9 and sum(r['success'] for r in records)==8
outputs = {r['source']: run/r['output'] for r in records if r['success']}
scope = {}
for i in (1,2,5,6):
    exec(nb.cells[i].source,scope)
rng = np.random.default_rng(321)
random = rng.integers(0,256,(65,97,3),dtype=np.uint8)
depleted = random.copy(); depleted[...,(0,2)] = 0
bordered = random.copy(); bordered[:6] = 0; bordered[:,:5] = 0
fixtures = [random, depleted, bordered, np.zeros((32,33,3),np.uint8),
            np.full((1080,1920,3),128,np.uint8), rng.integers(0,256,(3,5,3),dtype=np.uint8)]
for x in fixtures:
    before = x.copy()
    result, _, _ = scope['enhance'](x)
    assert result.shape == x.shape and result.dtype==np.uint8
    assert np.array_equal(x,before)
    assert np.array_equal(result,scope['enhance'](x)[0])
    mask = scope['scene_mask'](x.astype(np.float32)/255)
    assert np.array_equal(result[~mask],x[~mask])
for x in fixtures[3:]:
    assert np.array_equal(x,scope['enhance'](x)[0])
assert np.array_equal(scope['enhance'](random,dict(scope['PARAMS'],output_blend=0))[0],random)
for mode in ('on','off','auto'):
    out,_,info = scope['enhance'](depleted,dict(scope['PARAMS'],blue_compensation=mode))
    assert info['blue_compensation_used'] == (mode!='off')
f = random.astype(np.float32)/255
fused, w = scope['fuse'](f,f,np.ones(f.shape[:2],bool),5)
assert np.max(np.abs(fused-f)) < 1e-5 and np.allclose(w,.5)

sheet = Image.new('RGB',(1280,7*390+40),'white')
draw = ImageDraw.Draw(sheet)
draw.text((10,10),'Original',fill='black')
draw.text((650,10),'Ancuti 2018 implementation',fill='black')
for row,p in enumerate(raw):
    original = cv2.imread(str(p)); output = cv2.imread(str(outputs[p.parent.name+'.png']))
    assert original.shape == output.shape
    for col,q in enumerate((p,outputs[p.parent.name+'.png'])):
        im = Image.open(q).convert('RGB'); im.thumbnail((640,360))
        sheet.paste(im,(col*640,40+row*390))
    draw.text((10,405+row*390),p.parent.name,fill='black')
sheet.save(OUT/'all_seven_comparison.jpg',quality=94)
# Full frame and fixed matched crop for the clearest multi-lobster example.
chosen = next(p for p in raw if p.parent.name=='18_ALRA_07_CW_20220613_GP050284_29667')
source = Image.open(chosen).convert('RGB')
enhanced = Image.open(outputs[chosen.parent.name+'.png']).convert('RGB')
preview = Image.new('RGB',(1600,980),'white')
draw = ImageDraw.Draw(preview)
for col,(im,title) in enumerate(((source,'Original'),(enhanced,'Ancuti 2018 enhancement'))):
    draw.text((col*800+12,10),title,fill='black')
    full = im.copy(); full.thumbnail((800,450)); preview.paste(full,(col*800,35))
    crop = im.crop((850,250,1650,700)); preview.paste(crop,(col*800,520))
    draw.text((col*800+12,498),'Same crop at native pixel scale',fill='black')
preview.save(OUT/'final_result_preview.jpg',quality=95)
assert hashes == {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in raw}
report = dict(executed_all_cells=True,displayed_png_outputs=pngs,real_images=7,zip_images=1,
              expected_decode_errors=1,edge_fixtures=len(fixtures),originals_unchanged=True,
              blue_modes_tested=['on','off','auto'],run=str(run))
(OUT/'verification.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
print('PASS')
