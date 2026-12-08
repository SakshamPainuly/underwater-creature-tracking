import json, hashlib, zipfile, collections, sys
from pathlib import Path
sys.path.insert(0, '.')
from underwater_lobster.canonical import partition
from underwater_lobster.evaluation import iou_matrix, gt_xyxy
import numpy as np

V1 = json.load(open('artifacts/canonical_v1/images.json'))
DEC = {d['id']: d for d in json.load(open('/mnt/user-data/outputs/decisions.json'))['decisions']}
CAND = json.load(open('../review/cands.json'))
OUT = Path('out/canonical_v2'); (OUT / 'labels').mkdir(parents=True, exist_ok=True)

included, excluded = [], []
for r in V1:
    d = DEC.get(r['id']); r = dict(r); r['audit'] = None
    if d: r['audit'] = dict(verdict=d['verdict'], confidence=d['confidence'], points=d['points'], note=d['note'])
    if r['label_status'] == 'assumed_negative':
        if d['verdict'] == 'none':
            r['label_status'] = 'audit_negative'; included.append(r)
        else:
            r['exclusion'] = f"assumed negative; audit verdict '{d['verdict']}' - needs boxes"; excluded.append(r)
    elif d and d['verdict'] == 'box':
        r['exclusion'] = 'audit found a wrong box - needs relabel'; excluded.append(r)
    else:
        if d and d['verdict'] == 'missing': r['label_status'] = 'positive_incomplete'
        included.append(r)

for r in included:
    txt = ''.join(f"0 {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for x, y, w, h in r['boxes'])
    (OUT / 'labels' / f"{r['id']}.txt").write_text(txt)
    r['label_sha256'] = hashlib.sha256(txt.encode()).hexdigest()
    r['label'] = f"labels/{r['id']}.txt"

def tally(rows):
    return dict(images=len(rows), groups=len({r['group'] for r in rows}), boxes=sum(len(r['boxes']) for r in rows),
                negatives=sum(not r['boxes'] for r in rows),
                known_incomplete=sum(r['label_status'] == 'positive_incomplete' for r in rows))
summary = dict(version='canonical-v2', derived_from='canonical-v1 + annotation-audit-v1 (Claude visual review)',
    group_split_and_folds='unchanged from canonical-v1 (same group -> split/fold assignment)',
    rules=['Assumed negatives kept only where the audit saw no lobster (verdict none).',
           'Assumed negatives with verdict present/unsure are excluded until boxed.',
           'Labelled frames with a wrong box (verdict box) are excluded until relabelled.',
           'Labelled frames with missing boxes (verdict missing) are kept but marked positive_incomplete.',
           'Unsampled labelled frames are unchanged; the audit suggests many of them are also under-annotated.'],
    splits={s: tally([r for r in included if r['split'] == s]) for s in ('train', 'val', 'test')},
    folds={f: tally([r for r in included if r['fold'] == f]) for f in range(5)},
    excluded=dict(total=len(excluded), by_reason=dict(collections.Counter(r['exclusion'] for r in excluded)),
                  by_split=dict(collections.Counter(r['split'] for r in excluded))),
    content_fingerprint=hashlib.sha256(json.dumps([(r['id'], r['split'], r['fold'], r['boxes']) for r in included]).encode()).hexdigest())
(OUT / 'images.json').write_text(json.dumps(included, indent=1))
(OUT / 'excluded.json').write_text(json.dumps(excluded, indent=1))
(OUT / 'summary.json').write_text(json.dumps(summary, indent=2))
for name in ('conditions.json',):
    (OUT / name).write_text(open(f'artifacts/canonical_v1/{name}').read())
print(json.dumps(summary, indent=1))

# ---------- Label Studio pre-label package
LS = Path('out/label_studio'); LS.mkdir(parents=True, exist_ok=True)
tasks = []
todo = excluded + [r for r in included if r['label_status'] == 'positive_incomplete']
def rect(x1, y1, x2, y2, W, H, score=None, src='model'):
    v = dict(x=100*x1/W, y=100*y1/H, width=100*(x2-x1)/W, height=100*(y2-y1)/H, rotation=0, rectanglelabels=['lobster'])
    out = dict(type='rectanglelabels', from_name='label', to_name='image', original_width=W, original_height=H, value=v)
    if score is not None: out['score'] = round(score, 3)
    return out
n_model = n_gt = 0
for r in todo:
    W, H = r['width'], r['height']
    gt = gt_xyxy(r); res = [rect(*b, W, H, None, 'gt') for b in gt]; n_gt += len(gt)
    c = np.array([x for x in CAND.get(r['id'], []) if x[4] >= 0.15]).reshape(-1, 5)
    if len(c) and len(gt):
        c = c[iou_matrix(c[:, :4], gt).max(axis=1) < 0.3]
    for x in c:
        res.append(rect(*np.clip(x[:4], 0, [W, H, W, H]), W, H, float(x[4]))); n_model += 1
    tasks.append(dict(data=dict(image=f"/data/local-files/?d={r['image']}", id=r['id'], split=r['split'],
                                audit_verdict=r['audit']['verdict'], audit_note=r['audit']['note']),
                      predictions=[dict(model_version='yolo11n-5ep-local+existing-labels', result=res)]))
(LS / 'tasks.json').write_text(json.dumps(tasks, indent=1))
(LS / 'labeling_config.xml').write_text('''<View>
  <Header value="$id  ($split) - audit: $audit_verdict"/>
  <Text name="note" value="$audit_note"/>
  <Image name="image" value="$image" zoom="true" brightnessControl="true" contrastControl="true"/>
  <RectangleLabels name="label" toName="image">
    <Label value="lobster" background="#ff8a3d"/>
  </RectangleLabels>
</View>
''')
print('tasks', len(tasks), 'existing boxes', n_gt, 'model suggestions', n_model)
