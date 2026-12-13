"""Check geometry, original preservation, split safety and portable preprocessing."""
import ast
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import enhancement_lab as lab


class EnhancementLabTests(unittest.TestCase):
    def test_profiles_preserve_geometry_originals_and_border(self):
        raw = np.random.default_rng(2).integers(15, 150, (47, 81, 3), dtype=np.uint8)
        raw[:3] = 0
        raw[:, :4] = 0
        original = raw.copy()
        for name, config in lab.enhancement_profiles().items():
            with self.subTest(name=name):
                out = lab.enhance_bgr(raw, config)
                self.assertEqual(out.shape, raw.shape)
                self.assertEqual(out.dtype, np.uint8)
                np.testing.assert_array_equal(raw, original)
                np.testing.assert_array_equal(out[:3], 0)
                np.testing.assert_array_equal(out[:, :4], 0)
                np.testing.assert_array_equal(out, lab.enhance_bgr(raw, config))
        np.testing.assert_array_equal(lab.enhance_bgr(raw, lab.EnhancementConfig(method="raw")), raw)
        np.testing.assert_array_equal(
            lab.enhance_bgr(raw, lab.EnhancementConfig(method="legacy")), lab.preprocess_bgr(raw))

    def test_degenerate_images_and_invalid_settings(self):
        for value in (0, 6, 128, 255):
            frame = np.full((17, 29, 3), value, dtype=np.uint8)
            for config in lab.enhancement_profiles().values():
                out = lab.enhance_bgr(frame, config)
                self.assertTrue(np.isfinite(out).all())
                self.assertEqual(out.shape, frame.shape)
                if value <= 8:
                    np.testing.assert_array_equal(out, frame)
        for config in (lab.EnhancementConfig(gamma=float("nan")),
                       lab.EnhancementConfig(levels=1.5), lab.EnhancementConfig(method="missing")):
            with self.assertRaises(ValueError):
                lab.enhance_bgr(frame, config)

    def test_fusion_identity_and_roi(self):
        image = np.random.default_rng(42).random((39, 73, 3), dtype=np.float32)
        np.testing.assert_allclose(lab.multiscale_fuse(image, image), image, atol=2e-6)
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        self.assertEqual(lab.crop_bounds(frame, [], (10, 20, 50, 80)), (10,20,50,80))
        with self.assertRaises(ValueError):
            lab.crop_bounds(frame, [], (300,20,400,40))

    def test_test_deployments_never_selected(self):
        rows = [dict(image_id=f"image{i}", deployment=f"group{i}",
                     split=split, background=False, boxes=[(.5,.5,.1,.1)])
                for i,split in enumerate(("test", "train", "val"))]
        chosen = lab.select_review_rows(rows, count=6, preferred_stem="image0")
        self.assertEqual({r["split"] for r in chosen}, {"train", "val"})

    def test_notebook_definitions_and_history_export(self):
        book = json.loads(Path(__file__).with_name("Lobster_Green_Enhancement_Lab.ipynb").read_text())
        module = types.ModuleType("executed_green_notebook")
        namespace = module.__dict__
        for name,value in vars(lab).items():
            if not name.startswith("__"):
                namespace[name] = value
        history = []
        with patch.dict(sys.modules, {module.__name__: module}):
            for cell in book["cells"]:
                if cell["cell_type"] != "code":
                    continue
                code = "".join(cell["source"])
                tree = ast.parse(code)
                compile(tree, "<green-cell>", "exec")
                if len(tree.body) == 1 and isinstance(tree.body[0], (ast.FunctionDef, ast.ClassDef)):
                    history.append(code)
                    exec(compile(tree, "<green-cell>", "exec"), namespace)
            raw = np.random.default_rng(8).integers(10,180,(37,61,3),dtype=np.uint8)
            expected = lab.enhance_bgr(raw)
            np.testing.assert_array_equal(namespace["enhance_bgr"](raw), expected)
            shell = types.SimpleNamespace(history_manager=types.SimpleNamespace(input_hist_raw=history))
            with tempfile.TemporaryDirectory() as directory:
                target = Path(directory) / "processor.py"
                with patch.dict(sys.modules, {"IPython": types.SimpleNamespace(get_ipython=lambda: shell)}):
                    namespace["archive_processor"](target)
                exported = {}
                exec(compile(target.read_text(), str(target), "exec"), exported)
                np.testing.assert_array_equal(exported["enhance_bgr"](raw), expected)

    def test_dataset_export_and_original_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory)
            rows, originals = [], {}
            for i, split in enumerate(("train", "val", "test")):
                source = parent / f"source{i}.png"
                raw = np.random.default_rng(i).integers(20,180,(40,73,3),dtype=np.uint8)
                cv2.imwrite(str(source), raw)
                originals[source] = source.read_bytes()
                text = "" if i == 1 else "0 0.5 0.5 0.2 0.2\n"
                rows.append(dict(source=str(source), image_id=f"frame{i}", deployment=f"d{i}",
                                 split=split, label_text=text, boxes=[] if i==1 else [(.5,.5,.2,.2)],
                                 background=i==1))
            target = lab.export_enhanced_dataset(rows, parent, "fusion_mild", lab.EnhancementConfig())
            self.assertEqual(json.loads((target / "status.json").read_text())["status"], "ready")
            exported = {}
            exec((target / "enhancement_processor.py").read_text(), exported)
            for row in rows:
                source = Path(row["source"])
                self.assertEqual(source.read_bytes(), originals[source])
                self.assertEqual((target / "dataset" / "labels" / row["split"] / f"{row['image_id']}.txt").read_text(), row["label_text"])
                out = cv2.imread(str(target / "dataset" / "images" / row["split"] / f"{row['image_id']}.png"))
                np.testing.assert_array_equal(out, exported["enhance_bgr"](cv2.imread(str(source))))
            rows[1]["deployment"] = rows[0]["deployment"]
            with self.assertRaisesRegex(ValueError, "leakage"):
                lab.export_enhanced_dataset(rows, parent, "fusion_mild", lab.EnhancementConfig())


if __name__ == "__main__":
    unittest.main()
