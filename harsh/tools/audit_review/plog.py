import json, sys
sys.path.insert(0, '.')
from log import add
P = json.load(open('pos_order.json'))
rows = json.loads(sys.argv[1])  # [index, verdict, conf, points, note]
add([[P[r[0]], *r[1:]] for r in rows])
