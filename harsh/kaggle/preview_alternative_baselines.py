"""Exploratory contrast-only alternatives; no learned model or colour reconstruction."""
from pathlib import Path
import json
import hashlib
import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'artifacts/alternative_enhancement_review'
OUT.mkdir(parents=True,exist_ok=True)
paths=[ROOT/'artifacts/enhancement_review/dataset-review-aypch0ny'/name/'raw.png' for name in (
    '18_ALRA_07_CW_20220613_GP050284_29667',
    '06_HERR_10_CW_20200905_GP123167_04951')]
run=ROOT/'artifacts/three_paper_comparison_review/runs/20260923T145826_580365Z'
sample=json.loads((run/'sample_manifest.json').read_text())[0]
paths.append(run/sample['original'])
titles=['Original','Local contrast only (colour)','Strongest-channel contrast (grayscale)']
records=[]
sheet=Image.new('RGB',(1800,3*380),'white')
draw=ImageDraw.Draw(sheet)
for row,path in enumerate(paths):
    checksum=hashlib.sha256(path.read_bytes()).hexdigest()
    bgr=cv2.imread(str(path)); rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    dark=(rgb.max(axis=2)<=8).astype(np.uint8)
    _,labels=cv2.connectedComponents(dark,connectivity=8)
    edge=np.unique(np.concatenate([labels[0],labels[-1],labels[:,0],labels[:,-1]]))
    mask=~np.isin(labels,edge[edge!=0])
    clahe=cv2.createCLAHE(clipLimit=1.5,tileGridSize=(8,8))
    lab=cv2.cvtColor(rgb,cv2.COLOR_RGB2LAB)
    light=lab[...,0].copy()
    lab[...,0]=np.rint(.5*light+.5*clahe.apply(light)).astype(np.uint8)
    color=cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)
    # Simple diagnostic rule: use the highest-mean channel, not an inferred true colour.
    channel=int(np.argmax(rgb[mask].mean(axis=0)))
    mono=rgb[...,channel].astype(np.float32)
    lo,hi=np.percentile(mono[mask],[1,99])
    stretched=np.rint(np.clip((mono-lo)/max(float(hi-lo),1),0,1)*255).astype(np.uint8)
    mono=np.rint(.5*stretched+.5*clahe.apply(stretched)).astype(np.uint8)
    gray=np.repeat(mono[...,None],3,axis=2)
    for variant in (color,gray): variant[~mask]=rgb[~mask]
    case=OUT/f'case_{row+1}'
    case.mkdir(exist_ok=True)
    for col,(name,im) in enumerate(zip(('original','local_contrast_color','strongest_channel_gray'),(rgb,color,gray))):
        Image.fromarray(im).save(case/(name+'.png'))
        thumb=Image.fromarray(im);thumb.thumbnail((600,338))
        sheet.paste(thumb,(col*600,row*380+30))
        draw.text((col*600+8,row*380+8),titles[col],fill='black')
    draw.text((8,row*380+367),f"Case {row+1} | grayscale uses {'RGB'[channel]} channel",fill='black')
    if row==0:
        crop_sheet=Image.new('RGB',(1800,368),'white')
        d=ImageDraw.Draw(crop_sheet)
        for col,im in enumerate((rgb,color,gray)):
            crop=Image.fromarray(im[250:700,850:1650]);crop.thumbnail((600,338))
            crop_sheet.paste(crop,(col*600,30));d.text((col*600+8,8),titles[col],fill='black')
        crop_sheet.save(OUT/'lobster_crop_comparison.jpg',quality=95)
    assert checksum==hashlib.sha256(path.read_bytes()).hexdigest()
    for v in (color,gray):
        assert v.shape==rgb.shape and v.dtype==np.uint8
        assert np.array_equal(v[~mask],rgb[~mask])
    records.append(dict(source=str(path),source_sha256=checksum,grayscale_channel='RGB'[channel]))
sheet.save(OUT/'three_scene_comparison.jpg',quality=94)
(OUT/'review.json').write_text(json.dumps(records,indent=2))
print(OUT)
