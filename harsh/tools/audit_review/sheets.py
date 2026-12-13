"""Build boosted review sheets (2 frames per sheet) and helpers for zoomed crops."""
import base64, json, sys
from pathlib import Path
import cv2, numpy as np

A = Path('/tmp/claude-0/-home-claude/823aaffa-3863-53c7-91ea-7298f37bdb79/scratchpad/audit')
R = Path('/tmp/claude-0/-home-claude/823aaffa-3863-53c7-91ea-7298f37bdb79/scratchpad/review')
M = json.loads((A / 'review_manifest.json').read_text())
BY = {m['id']: m for m in M}
_b = {}


def raw(id_):
    n = BY[id_]['bundle']
    if n not in _b:
        _b[n] = json.loads((A / 'bundles' / f'b{n:02d}.json').read_text())
    buf = base64.b64decode(_b[n][id_].split(',')[1])
    return cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)


def boost(im, grey=False):
    valid = ~(im.max(axis=2) <= 8)
    px = im[valid] if valid.any() else im.reshape(-1, 3)
    if grey:
        ch = int(np.argmax(px.mean(axis=0)))
        lo, hi = np.percentile(px[:, ch], [1, 99])
        g = np.clip((im[:, :, ch].astype(np.float32) - lo) * 255 / max(1, hi - lo), 0, 255).astype(np.uint8)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    out = np.empty_like(im)
    for c in range(3):
        lo, hi = np.percentile(px[:, c], [1, 99])
        out[:, :, c] = np.clip((im[:, :, c].astype(np.float32) - lo) * 255 / max(1, hi - lo), 0, 255)
    return out


def draw(im, m, cands=None, gt=True):
    H, W = im.shape[:2]
    if gt:
        for cx, cy, w, h in m['boxes']:
            cv2.rectangle(im, (int((cx - w / 2) * W), int((cy - h / 2) * H)),
                          (int((cx + w / 2) * W), int((cy + h / 2) * H)), (0, 230, 255), 2)
    for c in (cands or []):
        x1, y1, x2, y2, s = c
        f = W / m['w']
        cv2.rectangle(im, (int(x1 * f), int(y1 * f)), (int(x2 * f), int(y2 * f)), (255, 80, 255), 2)
        cv2.putText(im, f'{s:.2f}', (int(x1 * f), max(14, int(y1 * f) - 4)), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 80, 255), 2)
    return im


def tile(m, cands=None, width=1280):
    im = raw(m['id'])
    im = boost(im, grey='red_lit' in m['tags'])
    im = cv2.resize(im, (width, round(im.shape[0] * width / im.shape[1])), interpolation=cv2.INTER_AREA)
    im = draw(im, m, cands)
    bar = np.full((30, width, 3), 20, np.uint8)
    cv2.putText(bar, f"{m['id']}  [{m['kind']} {m['split']} {','.join(m['tags'])}] gt={len(m['boxes'])}",
                (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 255), 1)
    return np.vstack([bar, im])


def sheets(kind, cands=None, per=2, prefix=None):
    items = [m for m in M if m['kind'] == kind]
    out = []
    for i in range(0, len(items), per):
        tiles = [tile(m, (cands or {}).get(m['id'])) for m in items[i:i + per]]
        w = max(t.shape[1] for t in tiles)
        sheet = np.vstack([np.pad(t, ((0, 6), (0, w - t.shape[1]), (0, 0))) for t in tiles])
        p = R / f"{prefix or kind}_{i // per:03d}.jpg"
        cv2.imwrite(str(p), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
        out.append((p.name, [m['id'] for m in items[i:i + per]]))
    (R / f"{prefix or kind}_index.json").write_text(json.dumps(out, indent=0))
    return out


def crop(id_, x0, y0, x1, y1, scale=2, grey=None, name=None):
    """Crop normalized region from the 1440 review image, boosted, enlarged."""
    m = BY[id_]
    im = raw(id_)
    g = ('red_lit' in m['tags']) if grey is None else grey
    im = draw(boost(im, g), m)
    H, W = im.shape[:2]
    c = im[int(y0 * H):int(y1 * H), int(x0 * W):int(x1 * W)]
    c = cv2.resize(c, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    p = R / (name or f'crop_{id_}.jpg')
    cv2.imwrite(str(p), c, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return p


if __name__ == '__main__':
    print(len(sheets(sys.argv[1])))
