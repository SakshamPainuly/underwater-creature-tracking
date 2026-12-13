from pathlib import Path
import json, hashlib, zipfile, time, platform
from dataclasses import dataclass, asdict
import cv2
import numpy as np

root=Path(__file__).resolve().parents[1]
notebook=root/'Lobster_Green_Enhancement_Lab.ipynb'
nb=json.loads(notebook.read_text())
# Execute unchanged algorithm definitions from the notebook, not a reimplementation.
definitions='\n\n'.join(''.join(nb['cells'][i]['source']) for i in [3,4,11,13,15,17,19,21,23,25,27])
exec(definitions)
config=enhancement_profiles()['fusion_mild']
source=root/'AI Lobster Training Dataset/Image Data/zExtra Photos'
run=root/'artifacts/zextra_green_fusion_mild_audited'
run.mkdir(parents=True,exist_ok=True)
(run/'processor.py').write_text('from dataclasses import dataclass\nimport cv2\nimport numpy as np\n\n'+definitions)
paths=sorted(source.rglob('*.png'))
assert source.is_dir() and len(paths)==436, (source,len(paths))
manifest=[]
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
start=time.time()
with zipfile.ZipFile(run/'zExtra_Photos_green_fusion_mild.zip','w',zipfile.ZIP_DEFLATED) as archive:
 for i,p in enumerate(paths,1):
  data=p.read_bytes()
  raw=cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_UNCHANGED)
  assert raw.dtype==np.uint8 and raw.ndim==3 and raw.shape[2]==3, (p,raw.shape,raw.dtype)
  enhanced=enhance_bgr(raw,config)
  assert enhanced.shape==raw.shape and enhanced.dtype==np.uint8
  repeated=enhance_bgr(raw,config)
  assert np.array_equal(enhanced,repeated),p
  ok,encoded=cv2.imencode('.png',enhanced,[cv2.IMWRITE_PNG_COMPRESSION,3]);assert ok
  decoded=cv2.imdecode(encoded,cv2.IMREAD_UNCHANGED)
  assert np.array_equal(enhanced,decoded)
  name=(Path('zExtra Photos')/p.relative_to(source)).as_posix()
  archive.writestr(name,encoded.tobytes())
  manifest.append(dict(source=str(p),archive_path=name,shape=list(raw.shape),source_sha256=hashlib.sha256(data).hexdigest(),output_sha256=hashlib.sha256(encoded.tobytes()).hexdigest(),repeat_pixels_equal=True))
  if i%25==0 or i==len(paths):print(f'{i}/{len(paths)} complete, {time.time()-start:.1f}s',flush=True)
(run/'manifest.json').write_text(json.dumps(manifest,indent=2))
(run/'settings.json').write_text(json.dumps(dict(profile='fusion_mild',config=asdict(config),opencv=cv2.__version__,numpy=np.__version__,python=platform.python_version(),threads=1,opencl=False,processor_sha256=hashlib.sha256((run/'processor.py').read_bytes()).hexdigest()),indent=2))
with zipfile.ZipFile(run/'zExtra_Photos_green_fusion_mild.zip') as z:
 assert len(z.namelist())==len(paths) and z.testzip() is None
assert all(hashlib.sha256(Path(r['source']).read_bytes()).hexdigest()==r['source_sha256'] for r in manifest)
(run/'verification.json').write_text(json.dumps(dict(images=len(paths),all_repeated_outputs_pixel_identical=True,all_shapes_preserved=True,all_uint8_three_channel=True,all_source_hashes_unchanged=True,zip_crc_valid=True,elapsed_seconds=time.time()-start),indent=2))
print('VERIFIED',run,flush=True)
