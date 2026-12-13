"""Local regression checks for the exact code embedded in the Kaggle notebook."""
import unittest
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from underwater_processing import ProcessingConfig, preprocess_bgr
from prepare_dataset import parse_labels, assign_splits

class ProcessingTests(unittest.TestCase):
    def test_raw_profile_is_identity_and_does_not_mutate(self):
        frame = np.random.default_rng(42).integers(0, 256, (60, 100, 3), dtype=np.uint8)
        copy = frame.copy()
        out = preprocess_bgr(
            frame, ProcessingConfig(mask_border=False, white_balance=False, clahe=False, denoise=False))
        np.testing.assert_array_equal(out, copy)
        np.testing.assert_array_equal(frame, copy)

    def test_black_and_uniform_frames(self):
        for value in (0, 5, 128, 255):
            frame = np.full((60, 100, 3), value, dtype=np.uint8)
            out = preprocess_bgr(frame)
            self.assertEqual(out.shape, frame.shape)
            self.assertEqual(out.dtype, np.uint8)
            self.assertTrue(np.isfinite(out).all())

    def test_border_mask_does_not_crop_corners_or_dark_interior(self):
        frame = np.full((60, 100, 3), 100, dtype=np.uint8)
        frame[:2] = 5
        frame[20:23, 20:23] = 5
        cfg = ProcessingConfig(white_balance=False, denoise=False, clahe=False)
        out = preprocess_bgr(frame, cfg)
        self.assertTrue((out[:2] == 0).all())
        self.assertTrue((out[20:23, 20:23] == 5).all())
        self.assertTrue((out[-1, -1] == 100).all())

    def test_profile_roundtrip(self):
        cfg = ProcessingConfig()
        restored = ProcessingConfig(**json.loads(json.dumps(cfg.to_dict())))
        frame = np.random.default_rng(2).integers(0, 256, (60,100,3), dtype=np.uint8)
        np.testing.assert_array_equal(preprocess_bgr(frame,cfg),preprocess_bgr(frame,restored))

    def test_reject_bad_boxes(self):
        for label in ('0 nan .5 .1 .1', '1 .5 .5 .1 .1', '0 .1 .5 .5 .5', '0 .5 .5 0 .1'):
            with self.assertRaises(ValueError): parse_labels(label, 'test')
        self.assertEqual(parse_labels('', 'negative'), [])

    def test_deployments_never_cross_splits(self):
        rows = [dict(deployment=f'd{i}', image_id=f'd{i}-clip{j}') for i in range(20) for j in range(3)]
        original = assign_splits(rows)
        for group in original:
            self.assertEqual(len({r['split'] for r in rows if r['deployment']==group}), 1)
        self.assertEqual(original, assign_splits(list(reversed(rows))))

    def test_notebook_has_readable_processing_definitions(self):
        root = Path(__file__).parent
        book = json.loads((root/'Lobster_Preprocessing_Training.ipynb').read_text())
        import ast
        definitions = {}
        for cell in book['cells']:
            if cell['cell_type'] != 'code': continue
            code = ''.join(cell['source'])
            if code.startswith('%pip'): code='\n'.join(code.splitlines()[1:])
            tree = ast.parse(code)
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    definitions[node.name] = ast.dump(node)
        for node in ast.parse((root/'underwater_processing.py').read_text()).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                self.assertEqual(definitions[node.name], ast.dump(node))
        self.assertTrue({'discover','prepare','preview','preview_stages'} <= definitions.keys())

if __name__ == '__main__':
    unittest.main()
