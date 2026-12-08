import sys, json, cv2, numpy as np
sys.path.insert(0, '.')
from sheets import M, raw, boost, draw
C = json.load(open('cands.json'))
def mosaic(ids, out, cols=2, w=920):
    tiles = []
    for id_ in ids:
        m = next(x for x in M if x['id'] == id_)
        im = boost(raw(id_), 'red_lit' in m['tags'])
        im = cv2.resize(im, (w, round(im.shape[0]*w/im.shape[1])), interpolation=cv2.INTER_AREA)
        im = draw(im, m, [c for c in C.get(id_, []) if c[4] >= .15])
        cv2.putText(im, id_[-24:], (6, 20), cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 2)
        tiles.append(im)
    h = max(t.shape[0] for t in tiles)
    tiles = [np.pad(t, ((0, h-t.shape[0]+4), (0, 4), (0, 0))) for t in tiles]
    while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i+cols]) for i in range(0, len(tiles), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 85])
if __name__ == '__main__':
    grp = sys.argv[1]; skip = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    ids = [m['id'] for m in M if m['kind'] == 'negative' and m['group'] == grp][skip:]
    for i in range(0, len(ids), 6):
        mosaic(ids[i:i+6], f'mz_{grp}_{i//6}.jpg')
    print(len(ids), ids)
