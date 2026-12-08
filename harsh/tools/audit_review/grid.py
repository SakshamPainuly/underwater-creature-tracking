import sys, json, cv2, numpy as np
sys.path.insert(0, '/tmp/claude-0/-home-claude/823aaffa-3863-53c7-91ea-7298f37bdb79/scratchpad/review')
from sheets import crop
def grid(specs, out, cols=2, scale=1.3):
    """specs: list of (id, x0,y0,x1,y1). Labeled crops in a grid."""
    tiles = []
    for i, (id_, *box) in enumerate(specs):
        im = cv2.imread(str(crop(id_, *box, scale=scale, name=f'_t{i}.jpg')))
        lab = np.full((24, im.shape[1], 3), 20, np.uint8)
        cv2.putText(lab, f'{i}: {id_[-22:]} x{box[0]:.2f}-{box[2]:.2f} y{box[1]:.2f}-{box[3]:.2f}', (6, 17), cv2.FONT_HERSHEY_SIMPLEX, .5, (255,255,255), 1)
        tiles.append(np.vstack([lab, im]))
    h = max(t.shape[0] for t in tiles); w = max(t.shape[1] for t in tiles)
    tiles = [np.pad(t, ((0, h - t.shape[0]), (0, w - t.shape[1]), (0, 0))) for t in tiles]
    while len(tiles) % cols: tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i+cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
if __name__ == '__main__':
    grid(json.loads(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2)
