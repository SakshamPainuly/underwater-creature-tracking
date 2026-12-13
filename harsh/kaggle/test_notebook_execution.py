"""Execute readable definition cells and portable exports without GPU training."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import sys
from unittest.mock import patch
import numpy as np
import cv2

ROOT=Path(__file__).parent

def definitions_namespace(name):
    book=json.loads((ROOT/name).read_text())
    history=[]
    namespace={'__name__':'notebook_test'}
    for cell in book['cells']:
        if cell['cell_type']!='code': continue
        code=''.join(cell['source'])
        if code.startswith('%'): continue
        nodes=ast.parse(code).body
        allowed=(ast.Import,ast.ImportFrom,ast.FunctionDef,ast.ClassDef)
        if all(isinstance(n,allowed) or isinstance(n,ast.Assign) and all(
            isinstance(t,ast.Name) and t.id in ('PATTERN','BASE','CANDIDATES') for t in n.targets
        ) for n in nodes):
            history.append(code)
            exec(compile(code,'<notebook-cell>','exec'),namespace)
    return namespace,SimpleNamespace(history_manager=SimpleNamespace(input_hist_raw=history))

class NotebookExecutionTests(unittest.TestCase):
    def test_both_notebooks_prepare_and_export_same_processing(self):
        for name in ('Lobster_Preprocessing_Training.ipynb','Lobster_Full_Experiment.ipynb'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                namespace,shell=definitions_namespace(name)
                root=Path(directory)
                rows=[]
                for i in range(3):
                    frame=np.random.default_rng(i).integers(0,256,(48,80,3),dtype=np.uint8)
                    source=root/f'raw-{i}.png'; cv2.imwrite(str(source),frame)
                    rows.append(dict(image_id=f'frame-{i}',source=str(source),deployment=f'd{i}',
                        label_text='0 0.5 0.5 0.2 0.2\n',boxes=[(.5,.5,.2,.2)],background=False))
                namespace['discover']=lambda source:rows
                with patch.dict(sys.modules, {'IPython': SimpleNamespace(get_ipython=lambda:shell)}):
                    work,processed,summary=namespace['prepare'](root,root)
                    self.assertEqual(summary['images'],3)
                    exported={}
                    exec((work/'underwater_processing.py').read_text(),exported)
                    for row in processed:
                        raw=cv2.imread(row['source'])
                        expected=namespace['preprocess_bgr'](raw)
                        np.testing.assert_array_equal(expected,cv2.imread(row['processed']))
                        np.testing.assert_array_equal(expected,exported['preprocess_bgr'](raw))
                    if 'predict' in namespace:
                        namespace['export_inference_code'](root/'predict_raw.py')
                        ast.parse((root/'predict_raw.py').read_text())

    def test_notebook_metric_functions_execute(self):
        namespace,_=definitions_namespace('Lobster_Full_Experiment.ipynb')
        record=dict(image_id='sample',deployment='d',split='val',width=960,height=960,
            truth=[[0,0,20,20]],predictions=[[0,0,20,20,.9],[0,0,20,20,.8]])
        score=namespace['score_image'](record,.25)
        self.assertEqual((score['tp'],score['fp'],score['fn']),(1,1,0))

if __name__=='__main__': unittest.main()
