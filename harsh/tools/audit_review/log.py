import json, sys
from pathlib import Path
P = Path(__file__).parent / 'verdicts.json'
def add(rows):
    d = json.loads(P.read_text()) if P.exists() else {}
    for r in rows:
        id_, v, conf = r[0], r[1], r[2]
        pts = r[3] if len(r) > 3 else []
        note = r[4] if len(r) > 4 else ''
        d[id_] = dict(verdict=v, confidence=conf, points=pts, note=note)
    P.write_text(json.dumps(d, indent=0))
    print(len(d), 'logged')
if __name__ == '__main__':
    add(json.loads(sys.argv[1]))
