"""Run the complete comparison notebook on 100 real images, then check invariants."""
from pathlib import Path
import json
import nbformat
import numpy as np
import pandas as pd
import cv2
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'artifacts/three_paper_comparison_review'
OUT.mkdir(parents=True,exist_ok=True)
path=ROOT/'kaggle/Lobster_Compare_Three_Papers_100_Images.ipynb'
nb=nbformat.read(path,4)
nbformat.validate(nb)
nb.cells[2].source='\n'.join(
    'INPUT_ROOT = Path('+repr(str(ROOT/'AI Lobster Training Dataset'))+')' if l.startswith('INPUT_ROOT =') else
    'OUTPUT_ROOT = Path('+repr(str(OUT/'runs'))+')' if l.startswith('OUTPUT_ROOT =') else
    'PREVIEW_COUNT = 2' if l.startswith('PREVIEW_COUNT =') else l
    for l in nb.cells[2].source.splitlines())
kernel_root=OUT/'kernels'
kernel=kernel_root/'comparison-review'
kernel.mkdir(parents=True,exist_ok=True)
(kernel/'kernel.json').write_text(json.dumps({'argv':['/opt/anaconda3/bin/python','-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'Comparison review','language':'python'}))
client=NotebookClient(nb,timeout=1200,kernel_name='comparison-review')
client.km=KernelManager(kernel_name='comparison-review',kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernel_root)]))
try:
    client.execute()
finally:
    if client.km is not None and client.km.has_kernel: client.km.shutdown_kernel(now=True)
nbformat.write(nb,OUT/'Lobster_Compare_Three_Papers_100_Images.executed.ipynb')
run=sorted((OUT/'runs').iterdir())[-1]
sample=json.loads((run/'sample_manifest.json').read_text())
assert len(sample)==100 and len({s['decoded_sha256'] for s in sample})==100
metrics=pd.read_csv(run/'metrics.csv',dtype={'sample_id':str})
assert len(metrics)==400
assert metrics.groupby('sample_id').method.nunique().eq(4).all()
assert np.isfinite(metrics.select_dtypes('number').values).all()
assert len(list((run/'comparisons').glob('*.jpg')))==100
for method in ('original','fusion_2012','accdf','ancuti_2018'):
    assert len(list((run/'images'/method).glob('*.png')))==100
assert json.loads((run/'errors.json').read_text())==[]
summary=pd.read_csv(run/'method_summary.csv',index_col=0)
assert summary.n.eq(100).all()
assert np.isclose(summary.win_share_including_raw.sum(),1)
assert metrics[metrics.method=='original'].delta_uciqe.eq(0).all()

# Verify the combined functions reproduce the three previously delivered versions.
scope={}
for i in (1,2,8,9,10,12): exec(nb.cells[i].source,scope)
fixtures=[np.zeros((64,65,3),np.uint8),np.full((100,101,3),128,np.uint8),
          np.random.default_rng(4).integers(0,256,(65,97,3),dtype=np.uint8)]
fixtures[-1][:4]=0
references={'fusion_2012':'Lobster_Paper_01_Fusion_2012.ipynb',
            'accdf':'Lobster_Paper_17_ACCDF.ipynb','ancuti_2018':'Lobster_Priority_Ancuti_2018.ipynb'}
for method,filename in references.items():
    ref={}
    old=nbformat.read(ROOT/'kaggle'/filename,4)
    for i in (1,2,5,6): exec(old.cells[i].source,ref)
    for image in fixtures:
        assert np.array_equal(scope['enhance'](image,method)[0],ref['enhance'](image)[0])
# Metric check: black and neutral gray have zero chroma/contrast under this definition.
for image in fixtures[:2]:
    scores=scope['image_scores'](image,np.ones(image.shape[:2],bool))
    assert abs(scores['uciqe'])<1e-5,scores
# Sampling is deterministic for unchanged candidate listing and seed.
candidates=scope['discover_images'](scope['INPUT_ROOT'])
first_order=np.random.default_rng(42).permutation(len(candidates))
assert np.array_equal(first_order,np.random.default_rng(42).permutation(len(candidates)))
assert not np.array_equal(first_order,np.random.default_rng(43).permutation(len(candidates)))

# Check every output's geometry and exact raw-border preservation.
for s in sample:
    original=cv2.cvtColor(cv2.imread(str(run/s['original'])),cv2.COLOR_BGR2RGB)
    mask=scope['scene_mask'](original.astype(np.float32)/255)
    for method in references:
        result=cv2.cvtColor(cv2.imread(str(run/'images'/method/s['filename'])),cv2.COLOR_BGR2RGB)
        assert result.shape==original.shape
        assert np.array_equal(result[~mask],original[~mask])
report=dict(executed_all_cells=True,real_sample_images=100,unique_decoded_images=100,
            metric_rows=400,enhanced_files=300,comparison_sheets=100,
            enhancement_errors=0,standalone_method_parity=True,borders_and_geometry_preserved=True,
            run=str(run),proxy_summary=summary.reset_index().to_dict(orient='records'))
(OUT/'verification.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2)); print('PASS')
