"""Matched-budget YOLO experiments; defaults to dry-run. Run after extracting ZIP.

python compare_training.py --root /path/to/extracted --arm baseline
Add --run to train. Test evaluation is intentionally separate from training.
"""
import argparse
import json
from pathlib import Path


def configuration(root, arm, cycles, seed, device):
    root = Path(root).resolve()
    manifest = json.loads((root/'manifest.json').read_text())
    n = sum(e['split']=='train' and e['parameters']['recipe']=='original' for e in manifest)
    total = sum(e['split']=='train' for e in manifest)
    if not n or total != 4*n:
        raise ValueError('Expected exactly four training images per original')
    # batch=nbs=1 makes accumulation exactly one and avoids partial-batch budget differences.
    config = dict(model='yolo11n.pt', epochs=cycles*(4 if arm=='baseline' else 1),
        batch=1, nbs=1, imgsz=960, seed=seed, device=device, workers=0,
        optimizer='AdamW', lr0=.001, lrf=.01, warmup_epochs=0,
        patience=0, pretrained=True, deterministic=True, amp=False,
        mosaic=0., mixup=0., cutmix=0., copy_paste=0., close_mosaic=0,
        hsv_h=0., hsv_s=0., hsv_v=0., degrees=0., translate=0., scale=0.,
        shear=0., perspective=0., flipud=0., fliplr=0., bgr=0., multi_scale=False,
        augmentations=[], erasing=0., auto_augment=None,
        project=str(root/'comparison_runs'), name=f'{arm}_seed{seed}', exist_ok=False,
        data=str(root/('lobster_originals.yaml' if arm=='baseline' else 'lobster.yaml')))
    return config, n*4*cycles


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--arm',choices=['baseline','augmented'],required=True)
    p.add_argument('--cycles',type=int,default=10)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--device',default='0')
    p.add_argument('--run',action='store_true')
    a=p.parse_args()
    if a.cycles<1: p.error('--cycles must be positive')
    config,steps=configuration(a.root,a.arm,a.cycles,a.seed,a.device)
    print(json.dumps({'optimizer_steps':steps,'configuration':config},indent=2))
    if not a.run: return
    import yaml
    from ultralytics import YOLO
    # Absolute dataset root avoids relying on Kaggle's current working directory.
    data=yaml.safe_load(Path(config['data']).read_text())
    data['path']=str(a.root.resolve())
    resolved=a.root/f'{a.arm}_resolved.yaml'
    resolved.write_text(yaml.safe_dump(data))
    config['data']=str(resolved)
    model=config.pop('model')
    result=YOLO(model).train(**config)
    # Compare the fixed-budget final checkpoint, not differing numbers of best-epoch searches.
    last=Path(result.save_dir)/'weights/last.pt'
    metrics=YOLO(str(last)).val(data=str(resolved),split='val',imgsz=960,batch=1,device=a.device,
                              augment=False,conf=.001,plots=True)
    report={'arm':a.arm,'optimizer_steps':steps,'checkpoint':str(last),'validation':metrics.results_dict,
            'test_evaluated':False}
    (Path(result.save_dir)/'comparison.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__': main()
