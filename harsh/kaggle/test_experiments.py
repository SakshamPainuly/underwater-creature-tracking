import json
from pathlib import Path
import sys
import unittest
import ast
sys.path.insert(0, str(Path(__file__).parent))
from experiments import score_image, summarize, choose_threshold

def record(truth, pred, split='val'):
    return dict(image_id='sample',deployment='d',split=split,width=960,height=960,
                truth=truth,predictions=pred)

class EvaluationTests(unittest.TestCase):
    def test_one_to_one_duplicate_detections(self):
        r=record([[0,0,20,20]],[[0,0,20,20,.9],[0,0,20,20,.8]])
        s=score_image(r,.25)
        self.assertEqual((s['tp'],s['fp'],s['fn']),(1,1,0))
        self.assertEqual(s['small_tp'],1)

    def test_empty_background_and_missed_object(self):
        rows=[record([],[]),record([[0,0,50,50]],[])]
        s,_=summarize(rows,.25)
        self.assertEqual(s['negative_image_false_positive_rate'],0)
        self.assertEqual(s['recall'],0)
        self.assertIsNone(s['small_recall'])

    def test_no_background_is_not_zero_rate(self):
        s,_=summarize([record([[0,0,20,20]],[])],.25)
        self.assertIsNone(s['negative_image_false_positive_rate'])

    def test_threshold_selection_rejects_test(self):
        with self.assertRaises(ValueError): choose_threshold([record([],[],'test')])

    def test_threshold_selection_balances_true_and_false(self):
        rows=[record([[0,0,20,20]],[[0,0,20,20,.8]]),record([],[[0,0,20,20,.2]])]
        threshold,_=choose_threshold(rows)
        self.assertEqual(threshold,.25)

    def test_no_overlap_is_not_matched(self):
        s=score_image(record([[0,0,20,20]],[[100,100,120,120,.9]]),.25)
        self.assertEqual((s['tp'],s['fp'],s['fn']),(0,1,1))

    def test_full_notebook_uses_visible_definitions(self):
        root=Path(__file__).parent
        book=json.loads((root/'Lobster_Full_Experiment.ipynb').read_text())
        names=set()
        for cell in book['cells']:
            if cell['cell_type']!='code': continue
            source=''.join(cell['source'])
            if source.startswith('%pip'): source='\n'.join(source.splitlines()[1:])
            tree=ast.parse(source)
            for node in tree.body:
                if isinstance(node,(ast.FunctionDef,ast.ClassDef)): names.add(node.name)
            for node in ast.walk(tree):
                if isinstance(node,ast.Constant) and isinstance(node.value,str):
                    self.assertLess(len(node.value),1000,'Large embedded code string remains')
                if isinstance(node,ast.ImportFrom):
                    self.assertNotIn(node.module,('experiments','prepare_dataset','underwater_processing'))
        self.assertTrue({'ProcessingConfig','preprocess_bgr','train_candidate','tune',
                         'evaluate_test','lock_selection','export_bundle','predict'} <= names)

if __name__=='__main__': unittest.main()
