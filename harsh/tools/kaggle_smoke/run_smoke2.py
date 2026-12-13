import nbformat, sys
from nbclient import NotebookClient
nb = nbformat.read('Lobster_PseudoLabel_Training.ipynb', 4)
c = nb.cells[2]; assert 'SMOKE_TEST' in c.source
c.source = c.source.replace('SMOKE_TEST   = False', 'SMOKE_TEST   = True').replace('Path("/kaggle/input")', 'Path("/tmp/fake/input")').replace('Path("/kaggle/working")', 'Path("/tmp/fake/working")').replace('HIGH_CONF    = 0.50','HIGH_CONF    = 0.02').replace('LOW_CONF     = 0.20','LOW_CONF     = 0.02').replace('BASELINE_WEIGHTS = None','BASELINE_WEIGHTS = "/tmp/fake/teacher.pt"')
NotebookClient(nb, timeout=3000, kernel_name='python3').execute()
nbformat.write(nb, '/tmp/fake/executed.ipynb')
for cell in nb.cells:
    if cell.cell_type == 'code':
        for o in cell.get('outputs', []):
            t = o.get('text') or ''.join(o.get('data', {}).get('text/plain', ''))
            if o.get('output_type') == 'error': print('ERROR', o['ename'], o['evalue'])
            elif t: print(t[-1500:])
