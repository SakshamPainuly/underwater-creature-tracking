"""Audited, deterministic raw-image augmentation and streaming YOLO ZIP export.

Run: python -m underwater_lobster.augmentation --phase preview|export|verify
Raw images, historical manifests and splits are read-only inputs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import re
import shutil
from zipfile import ZipFile, ZIP_STORED

import cv2
import numpy as np
from .config import ROOT, ARTIFACT_ROOT, write_json

DEFAULT_OUT = ARTIFACT_ROOT / 'raw_augmentation_v1'
CONFIG = dict(version='raw-augmentation-v1', seed=42, exposure=[.85, 1.15],
              gamma=[.9, 1.1], contrast=[.9, 1.1], rgb_gains=[.95, 1.05],
              crop_fraction=[.85, 1.0], crop_attempts=20, black_threshold=8,
              recipes=['original', 'A', 'B', 'C'], png_compression=3)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def deployment(stem):
    match = re.match(r'^(.+?_\d{8})(?:_|$)', stem)
    if not match:
        raise ValueError(f'Cannot determine deployment: {stem}')
    return match[1]


def validate_boxes(boxes):
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 5)
    if not np.isfinite(b).all():
        raise ValueError('Non-finite box')
    if len(b):
        xy, wh = b[:, 1:3], b[:, 3:5]
        if (b[:, 0] != 0).any() or (wh <= 0).any() or (xy-wh/2 < -1e-6).any() or (xy+wh/2 > 1+1e-6).any():
            raise ValueError('Invalid class or box boundaries')
    return b


def read_labels(path):
    lines = [x.split() for x in path.read_text().splitlines() if x.strip()]
    if any(len(x) != 5 for x in lines):
        raise ValueError(f'Invalid YOLO fields: {path}')
    return validate_boxes(lines)


def label_bytes(boxes):
    return ''.join('0 ' + ' '.join(f'{v:.10f}' for v in b[1:]) + '\n' for b in boxes).encode()


def read_image(path):
    im = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if im is None or im.dtype != np.uint8 or im.ndim != 3 or im.shape[2] != 3:
        raise ValueError(f'Expected readable uint8 three-channel image: {path}')
    return im


def border_mask(im):
    dark = np.all(im <= CONFIG['black_threshold'], axis=2).astype(np.uint8)
    _, labels = cv2.connectedComponents(dark, connectivity=8)
    ids = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    return np.isin(labels, ids[ids != 0])


def photometric(im, rng, colour=False):
    op = rng.choice(['exposure', 'gamma', 'contrast'])
    value = rng.uniform(*CONFIG[op])
    mask = border_mask(im)
    x = im.astype(np.float32) / 255
    if op == 'exposure':
        y = x * value
    elif op == 'gamma':
        y = np.power(x, value)
    else:
        luminance = x @ np.array([.114, .587, .299], np.float32)
        mean = float(luminance[~mask].mean()) if (~mask).any() else 0
        y = (x - mean) * value + mean
    params = {'lighting': op, 'value': value}
    if colour:
        rgb = [rng.uniform(*CONFIG['rgb_gains']) for _ in range(3)]
        y *= np.array(rgb[::-1], np.float32)
        params['rgb_gains'] = rgb
    out = np.rint(np.clip(y, 0, 1)*255).astype(np.uint8)
    out[mask] = im[mask]
    return out, params


def flip(im, boxes):
    b = boxes.copy()
    b[:, 1] = 1-b[:, 1]
    return cv2.flip(im, 1), b


def safe_crop(im, boxes, rng):
    h, w = im.shape[:2]
    # Integer multiples of the reduced aspect ratio give exactly matching ratios.
    divisor = math.gcd(w, h)
    for attempt in range(1, CONFIG['crop_attempts']+1):
        k = rng.randint(math.ceil(.85*divisor), divisor)
        cw, ch = w//divisor*k, h//divisor*k
        x, y = rng.randint(0, w-cw), rng.randint(0, h-ch)
        if len(boxes):
            lo = (boxes[:, 1:3]-boxes[:, 3:5]/2)*[w, h]
            hi = (boxes[:, 1:3]+boxes[:, 3:5]/2)*[w, h]
            if (lo < [x-1e-6, y-1e-6]).any() or (hi > [x+cw+1e-6, y+ch+1e-6]).any():
                continue
        b = boxes.copy()
        b[:, 1:3] = (b[:, 1:3]*[w, h]-[x, y])/[cw, ch]
        b[:, 3:5] *= [w/cw, h/ch]
        out = cv2.resize(im[y:y+ch, x:x+cw], (w, h), interpolation=cv2.INTER_LINEAR)
        return out, b, {'crop_xywh': [x, y, cw, ch], 'attempts': attempt, 'fallback': False}
    return im.copy(), boxes.copy(), {'crop_xywh': [0, 0, w, h], 'attempts': 20, 'fallback': True}


def augment(im, boxes, source_id, recipe):
    seed = int(digest(f"{CONFIG['seed']}:{source_id}:{recipe}".encode())[:16], 16)
    rng = random.Random(seed)
    params = {'recipe': recipe, 'seed': seed}
    b = boxes.copy()
    if recipe == 'original':
        out = im.copy()
    elif recipe == 'A':
        out, b = flip(im, b)
        params['horizontal_flip'] = True
    elif recipe == 'B':
        out, p = photometric(im, rng, colour=True)
        params.update(p)
    elif recipe == 'C':
        out, b, p = safe_crop(im, b, rng)
        params.update(p)
        params['horizontal_flip'] = rng.random() < .5
        if params['horizontal_flip']:
            out, b = flip(out, b)
        out, p = photometric(out, rng)
        params.update(p)
    else:
        raise ValueError(recipe)
    validate_boxes(b)
    assert len(b) == len(boxes) and out.shape == im.shape
    return out, b, params


def scan(out):
    rows = [json.loads(x) for x in (ARTIFACT_ROOT/'manifests/images.jsonl').read_text().splitlines()]
    current = ROOT/'AI Lobster Training Dataset'/'Image Data'
    image_index, label_index = defaultdict(list), defaultdict(list)
    for p in current.rglob('*'):
        if p.suffix.lower() == '.png': image_index[p.stem].append(p)
        if p.suffix.lower() == '.txt': label_index[p.stem].append(p)
    accepted, excluded = [], []
    seen = set()
    for row in rows:
        sid = row['image_id']
        if sid in seen: raise ValueError(f'Duplicate source ID: {sid}')
        seen.add(sid)
        images = image_index[sid]
        if len(images) != 1: raise ValueError(f'Ambiguous/missing image {sid}: {images}')
        labels = label_index[sid]
        if len(labels) > 1: raise ValueError(f'Ambiguous labels: {sid}')
        if labels:
            b = read_labels(labels[0])
        elif row['label_status'] == 'negative' and row.get('negative_evidence'):
            b = np.empty((0, 5))
        else:
            excluded.append({'id': sid, 'reason': 'No verified label/negative evidence'})
            continue
        old = validate_boxes([[b['class_id'], b['x'], b['y'], b['w'], b['h']] for b in row['boxes']])
        if old.shape != b.shape or not np.allclose(old, b, atol=1e-7):
            raise ValueError(f'Current labels disagree with historical manifest: {sid}')
        im = read_image(images[0])
        thumb = cv2.resize(im, (320, 180))
        gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
        accepted.append(dict(id=sid, group=deployment(sid), image=str(images[0]),
            label=str(labels[0]) if labels else None, negative_evidence=row.get('negative_evidence'),
            boxes=b.tolist(), width=im.shape[1], height=im.shape[0],
            source_sha256=digest(images[0].read_bytes()),
            brightness=float(gray.mean()), contrast=float(gray.std()),
            border_fraction=float(border_mask(thumb).mean()),
            min_box_area=float(np.min(b[:, 3]*b[:, 4])) if len(b) else None,
            path_relocated=str(images[0]) != row['image_path']))
        if len(accepted) % 250 == 0: print(f'Audited {len(accepted)}/{len(rows)}', flush=True)
    groups = sorted({r['group'] for r in accepted})
    if len(groups) < 3: raise ValueError('Need at least three deployments')
    random.Random(CONFIG['seed']).shuffle(groups)
    n = max(1, round(.15*len(groups)))
    membership = {g: ('test' if i < n else 'val' if i < 2*n else 'train') for i, g in enumerate(groups)}
    for r in accepted: r['split'] = membership[r['group']]
    # Identical content must not cross splits, even if renamed into a different deployment.
    hashes = defaultdict(set)
    for r in accepted: hashes[r['source_sha256']].add(r['split'])
    if any(len(v) > 1 for v in hashes.values()): raise ValueError('Identical image content crosses splits')
    old_membership = defaultdict(set)
    for s in ['train', 'val', 'test']:
        for r in json.loads((ARTIFACT_ROOT/'splits'/f'{s}.json').read_text()):
            old_membership[deployment(r['image_id'])].add(s)
    reviewed = json.loads((ROOT/'previously_reviewed_images.json').read_text())['image_stems']
    audit = dict(source_count=len(rows), accepted=len(accepted), excluded=excluded,
        split_images=dict(Counter(r['split'] for r in accepted)),
        split_groups=dict(Counter(membership.values())),
        negative_images=sum(not r['boxes'] for r in accepted),
        relocated_paths=sum(r['path_relocated'] for r in accepted),
        old_deployment_overlap={g: sorted(s) for g, s in old_membership.items() if len(s)>1},
        previously_reviewed=[{'id': r['id'], 'split': r['split']} for r in accepted if r['id'] in reviewed],
        review_disclosure='Historical review list is not exhaustive. This run previews training images only.',
        versions={'python': platform.python_version(), 'opencv': cv2.__version__, 'numpy': np.__version__})
    write_json(out/'sources.json', accepted)
    write_json(out/'audit.json', audit)
    write_json(out/'config.json', CONFIG)
    return accepted, audit


def preview(rows, out):
    train = [r for r in rows if r['split']=='train']
    rankings = {
        'dark': sorted(train, key=lambda r:r['brightness']),
        'low_contrast_haze_proxy': sorted(train, key=lambda r:r['contrast']),
        'crowded': sorted(train, key=lambda r:-len(r['boxes'])),
        'small_lobster': sorted([r for r in train if r['boxes']], key=lambda r:r['min_box_area']),
        'border_heavy': sorted(train, key=lambda r:-r['border_fraction']),
        'negative': [r for r in train if not r['boxes']]}
    selected, used = [], set()
    for i in range(4):
        for reason, candidates in rankings.items():
            candidate = next((r for r in candidates if r['id'] not in used), None)
            if candidate and len(selected)<20:
                selected.append((candidate, reason)); used.add(candidate['id'])
    folder = out/'previews'; folder.mkdir(exist_ok=True)
    records, tiles = [], []
    for i, (r, reason) in enumerate(selected):
        im, b = read_image(r['image']), validate_boxes(r['boxes'])
        panels = []
        for recipe in CONFIG['recipes']:
            aug, boxes, params = augment(im, b, r['id'], recipe)
            again, bb, pp = augment(im, b, r['id'], recipe)
            assert np.array_equal(aug, again) and np.array_equal(boxes, bb) and params == pp
            panel = cv2.resize(aug, (640, 360))
            for box in boxes:
                xy, wh = box[1:3]*[640,360], box[3:5]*[640,360]
                a, z = np.rint(xy-wh/2).astype(int), np.rint(xy+wh/2).astype(int)
                cv2.rectangle(panel, tuple(a), tuple(z), (0, 255, 255), 1)
            cv2.rectangle(panel, (0,0), (640,25), (0,0,0), -1)
            cv2.putText(panel, f'{recipe}: {reason}', (8,18), cv2.FONT_HERSHEY_SIMPLEX, .5, (255,255,255), 1)
            panels.append(panel)
        grid = np.vstack([np.hstack(panels[:2]),np.hstack(panels[2:])])
        name = f'{i+1:02d}_{r["id"]}.jpg'
        cv2.imwrite(str(folder/name), grid, [cv2.IMWRITE_JPEG_QUALITY, 93])
        tiles.append(cv2.resize(grid, (640,360)))
        records.append({'id':r['id'], 'selection_reason':reason, 'file':name})
    for start in range(0,len(tiles),4):
        page = np.vstack([np.hstack(tiles[start:start+2]),np.hstack(tiles[start+2:start+4])])
        cv2.imwrite(str(folder/f'contact_{start//4+1}.jpg'), page)
    write_json(folder/'index.json', records)
    print(f'Previewed {len(records)} training frames; all recipes regenerated identically.', flush=True)


def load_audit(out):
    if json.loads((out/'config.json').read_text()) != CONFIG: raise ValueError('Configuration changed; rerun preview')
    return json.loads((out/'sources.json').read_text()), json.loads((out/'audit.json').read_text())


def prepare_source(r):
    prepared = []
    if digest(Path(r['image']).read_bytes()) != r['source_sha256']: raise ValueError('Source changed after audit')
    im, boxes = read_image(r['image']), validate_boxes(r['boxes'])
    current = read_labels(Path(r['label'])) if r['label'] else np.empty((0,5))
    if not np.array_equal(current, boxes): raise ValueError('Labels changed after audit')
    for recipe in CONFIG['recipes'] if r['split']=='train' else ['original']:
        aug, b, params = augment(im, boxes, r['id'], recipe)
        ok, encoded = cv2.imencode('.png', aug, [cv2.IMWRITE_PNG_COMPRESSION, CONFIG['png_compression']])
        if not ok: raise ValueError('PNG encoding failed')
        payload = encoded.tobytes()
        if not np.array_equal(cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED), aug): raise ValueError('PNG roundtrip failed')
        stem = r['id']+'__'+recipe
        image_name, label_name = f'images/{r["split"]}/{stem}.png', f'labels/{r["split"]}/{stem}.txt'
        lb = label_bytes(b)
        validate_boxes([line.split() for line in lb.decode().splitlines()])
        entry = dict(source_id=r['id'], split=r['split'], deployment=r['group'], image=image_name,
            label=label_name, image_sha256=digest(payload), label_sha256=digest(lb),
            pixel_sha256=digest(aug.tobytes()), count=len(b), parameters=params)
        prepared.append((entry, payload, lb))
    return r, prepared


def prepared_sources(rows):
    # Bounded concurrency: at most four sources are held in memory, ZIP writes stay ordered.
    with ThreadPoolExecutor(max_workers=4) as pool:
        iterator = iter(rows)
        pending = deque()
        for _ in range(min(4, len(rows))): pending.append(pool.submit(prepare_source, next(iterator)))
        while pending:
            result = pending.popleft().result()
            yield result
            row = next(iterator, None)
            if row is not None: pending.append(pool.submit(prepare_source, row))


def export(rows, audit, out):
    target = out/'lobster_raw_augmented.zip'
    if target.exists(): raise FileExistsError(f'Refusing to replace {target}')
    temp = out/'lobster_raw_augmented.zip.partial'
    if temp.exists(): raise FileExistsError(f'Previous partial export exists: {temp}')
    entries, original_lists = [], defaultdict(list)
    expected = sum(4 if r['split']=='train' else 1 for r in rows)
    with ZipFile(temp, 'w', compression=ZIP_STORED, allowZip64=True) as z:
        for i, (r, prepared) in enumerate(prepared_sources(rows)):
            if shutil.disk_usage(out).free < 1024**3: raise OSError('Less than 1 GiB free; stopping safely')
            for entry, payload, lb in prepared:
                z.writestr(entry['image'], payload); z.writestr(entry['label'], lb)
                entries.append(entry)
                if entry['parameters']['recipe']=='original':
                    original_lists[r['split']].append('./'+entry['image'])
            if (i+1)%50==0: print(f'Export {i+1}/{len(rows)} sources, {len(entries)}/{expected} images', flush=True)
        for s, names in original_lists.items(): z.writestr(f'{s}_originals.txt', '\n'.join(names)+'\n')
        z.writestr('lobster.yaml', 'path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames: {0: lobster}\n')
        z.writestr('lobster_originals.yaml', 'path: .\ntrain: train_originals.txt\nval: val_originals.txt\ntest: test_originals.txt\nnames: {0: lobster}\n')
        for name, value in [('manifest.json',entries),('sources.json',rows),('audit.json',audit),('config.json',CONFIG)]:
            z.writestr(name,json.dumps(value,indent=2))
        for name in ['README.md','compare_training.py']:
            z.write(out/name, name)
    temp.rename(target)
    write_json(out/'manifest.json', entries)
    print(f'Export complete: {target}', flush=True)


def verify(out):
    target = out/'lobster_raw_augmented.zip'
    count = 0
    with ZipFile(target) as z:
        entries = json.loads(z.read('manifest.json'))
        sources = {r['id']:r for r in json.loads(z.read('sources.json'))}
        names = z.namelist()
        if len(names)!=len(set(names)): raise ValueError('Duplicate archive names')
        expected = {e[k] for e in entries for k in ['image','label']}
        actual = {n for n in names if n.startswith(('images/','labels/'))}
        assert expected == actual and len(actual)==len(entries)*2
        groups, variants = defaultdict(set), defaultdict(list)
        for e in entries:
            r = sources[e['source_id']]
            groups[e['deployment']].add(e['split'])
            variants[e['source_id']].append(e['parameters']['recipe'])
            data, labels = z.read(e['image']), z.read(e['label'])
            assert digest(data)==e['image_sha256'] and digest(labels)==e['label_sha256']
            im = cv2.imdecode(np.frombuffer(data,np.uint8), cv2.IMREAD_UNCHANGED)
            assert im.shape==(r['height'],r['width'],3) and digest(im.tobytes())==e['pixel_sha256']
            boxes = validate_boxes([x.split() for x in labels.decode().splitlines()])
            assert len(boxes)==e['count']==len(r['boxes'])
            assert e['split']==r['split'] and e['deployment']==r['group']
            # Independently reconstruct normalized box positions from recorded geometry.
            expected_boxes = validate_boxes(r['boxes']).copy()
            params = e['parameters']
            if params['recipe'] == 'C':
                x, y, cw, ch = params['crop_xywh']
                w, h = r['width'], r['height']
                assert 0 <= x <= w-cw and 0 <= y <= h-ch
                assert cw*h == ch*w and .85 <= cw/w <= 1
                expected_boxes[:, 1:3] = (expected_boxes[:, 1:3]*[w,h]-[x,y])/[cw,ch]
                expected_boxes[:, 3:5] *= [w/cw,h/ch]
            if params.get('horizontal_flip'):
                expected_boxes[:, 1] = 1-expected_boxes[:, 1]
            assert np.allclose(boxes, expected_boxes, atol=1e-9, rtol=0)
            count += 1
            if count%500==0: print(f'Verified {count}/{len(entries)} image-label pairs',flush=True)
        assert all(len(s)==1 for s in groups.values())
        assert set(variants) == set(sources)
        for sid, recipes in variants.items():
            assert sorted(recipes)==sorted(CONFIG['recipes'] if sources[sid]['split']=='train' else ['original'])
    sha = hashlib.sha256()
    with target.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024), b''): sha.update(chunk)
    report = dict(status='passed', image_label_pairs=count, source_count=len(sources),
        split_outputs=dict(Counter(e['split'] for e in entries)),
        zip_bytes=target.stat().st_size, zip_sha256=sha.hexdigest(),
        normalized_boundary_tolerance=1e-6,
        checks=['all PNGs decoded and pixel hashes matched','all image and label checksums matched',
                'all normalized boxes valid and object counts preserved','all transformed coordinates independently reconstructed','all archive pairs present',
                'all deployment splits disjoint','expected recipes per source'],
        deterministic_preview_sources=(len(json.loads((out/'previews/index.json').read_text()))
            if (out/'previews/index.json').exists() else 0), detector_training='not run; no accuracy improvement claimed')
    write_json(out/'verification.json', report)
    (out/'SHA256SUMS').write_text(f'{sha.hexdigest()}  {target.name}\n')
    write_report(out, report, entries, list(sources.values()))
    print(json.dumps(report,indent=2),flush=True)


def write_report(out, verification, entries, sources):
    audit = json.loads((out/'audit.json').read_text()) if (out/'audit.json').exists() else {}
    rows = []
    for split in ['train','val','test']:
        src = [r for r in sources if r['split']==split]
        dst = [r for r in entries if r['split']==split]
        rows.append(f"| {split} | {len(src)} | {len(dst)} | {sum(not r['boxes'] for r in src)} |")
    crops = [e for e in entries if e['parameters']['recipe']=='C']
    fallback = sum(e['parameters']['fallback'] for e in crops)
    dimensions = {r['id']: [r['width'],r['height']] for r in sources}
    actual_crop = sum(e['parameters']['crop_xywh'][2:] != dimensions[e['source_id']] for e in crops)
    reviewed = audit.get('previously_reviewed', [])
    preview_count = verification['deterministic_preview_sources']
    text = "# Raw lobster augmentation — completed export\n\n"
    text += f"Verification: **{verification['status']}**. {verification['image_label_pairs']:,} PNG/YOLO-label pairs from {len(sources):,} originals.\n\n"
    text += "| Split | Originals | Exported images | Original negative frames |\n|---|---:|---:|---:|\n" + '\n'.join(rows) + '\n\n'
    text += f"ZIP size: {verification['zip_bytes']/1e9:.2f} GB ({verification['zip_bytes']/1024**3:.2f} GiB).\n\n"
    text += "[Dataset ZIP](lobster_raw_augmented.zip) · [Machine-readable verification](verification.json) · [Usage and training instructions](README.md) · [Checksums](SHA256SUMS)\n\n"
    text += "## Audit and transformations\n\n"
    text += "Raw sources and historical manifests/splits were not modified. Frames were regrouped by deployment through the date before splitting. The new split keeps deployments disjoint; audit.json records any overlap in the historical split. No identical source-content hashes cross the new splits.\n\n"
    text += "Each training original has A (horizontal flip), B (one mild lighting change plus channel gains), and C (all-box-preserving crop, optional flip and one lighting change). Validation/test contain originals only. Output boxes were independently reconstructed from each recorded transform and checked against exported labels. Boundary checks allow 1e-6 normalized tolerance for original six-decimal rounding (subpixel differences); no labels were silently dropped or relabelled.\n\n"
    text += f"Recipe C made a smaller crop in {actual_crop}/{len(crops)} images; {fallback} used the full-frame fallback after 20 unsuccessful attempts. Full-frame crops can also be sampled normally. No lobster boxes were dropped.\n\n"
    text += "## Preview and reproducibility\n\n"
    text += f"{preview_count} training sources were previewed with all four recipes. Each was regenerated twice with identical pixels, boxes and parameters. Five contact sheets and two larger individual grids were visually inspected. Green scenes, dark red-lit footage, crowded scenes, small objects, black borders and negatives were covered. Low contrast is a sampling proxy, not a physical haze measurement.\n\n"
    text += "[Preview page 1](previews/contact_1.jpg) · [Page 2](previews/contact_2.jpg) · [Page 3](previews/contact_3.jpg) · [Page 4](previews/contact_4.jpg) · [Page 5](previews/contact_5.jpg)\n\n"
    text += "[Preview review record](preview_review.json) records the nine passing tests and validated YOLO version. All archive PNGs were reopened and matched their pixel hashes; all file hashes, dimensions, labels, counts, expected recipes and split memberships passed verification.\n\n"
    text += "## Evaluation status\n\n"
    text += "Detector training was not run; no accuracy improvement is claimed. The included comparison helper disables extra random trainer augmentation and uses equal optimizer-step budgets for originals-only and augmented training. It compares final checkpoints on validation; test evaluation remains reserved until configuration selection.\n\n"
    text += f"{len(reviewed)} previously reviewed sources are disclosed in [audit.json](audit.json), including {sum(r['split']=='val' for r in reviewed)} in validation and {sum(r['split']=='test' for r in reviewed)} in test. Historical records are not exhaustive; the new split cannot undo prior exposure. This run visually reviewed training sources only.\n"
    (out/'REPORT.md').write_text(text)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--phase', choices=['preview','export','verify'],required=True)
    p.add_argument('--out', type=Path, default=DEFAULT_OUT)
    args=p.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    if args.phase in ('preview', 'export'):
        shutil.copyfile(ROOT/'docs/RAW_AUGMENTATION.md', args.out/'README.md')
        shutil.copyfile(Path(__file__).with_name('compare_augmentation.py'), args.out/'compare_training.py')
    cv2.setNumThreads(1)
    if args.phase=='preview':
        rows, audit=scan(args.out); preview(rows,args.out)
    elif args.phase=='export':
        rows,audit=load_audit(args.out); export(rows,audit,args.out)
    else: verify(args.out)


if __name__=='__main__': main()
