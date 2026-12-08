"""Tests for the canonical split, conditions and evaluation harness (no GPU, no raw data needed)."""
import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np

from underwater_lobster import canonical as C
from underwater_lobster import evaluation as E


def make_records(n_groups=10, per_group=6, seed=0, W=1920, H=1080):
    rng = random.Random(seed)
    recs = []
    for g in range(n_groups):
        group = f"{g:02d}_SITE_{g:02d}_CW_2022{(g % 12) + 1:02d}01"
        for i in range(per_group):
            boxes = []
            for _ in range(rng.choice([0, 1, 2, 3])):
                w, h = rng.uniform(0.03, 0.12), rng.uniform(0.05, 0.2)
                boxes.append([rng.uniform(w / 2, 1 - w / 2), rng.uniform(h / 2, 1 - h / 2), w, h])
            recs.append(dict(id=f"{group}_GP0{g}_{i:05d}", group=group, width=W, height=H,
                             boxes=boxes, split="val", fold=None))
    return recs


def perfect(recs):
    return {r["id"]: np.array([[*b, 0.9] for b in E.gt_xyxy(r)]).reshape(-1, 5) for r in recs}


def noisy(recs, seed=1, fp_rate=1.0, jitter=0.08, miss=0.2):
    rng = np.random.default_rng(seed)
    preds = {}
    for r in recs:
        out = []
        for b in E.gt_xyxy(r):
            if rng.random() < miss:
                continue
            w, h = b[2] - b[0], b[3] - b[1]
            d = b + rng.normal(0, jitter, 4) * [w, h, w, h]
            out.append([*d, rng.uniform(0.2, 1.0)])
        for _ in range(rng.poisson(fp_rate)):
            x, y = rng.uniform(0, 1700), rng.uniform(0, 900)
            out.append([x, y, x + rng.uniform(40, 200), y + rng.uniform(40, 200), rng.uniform(0, 0.7)])
        preds[r["id"]] = np.array(out).reshape(-1, 5)
    return preds


class EvaluationTests(unittest.TestCase):
    def test_perfect_and_empty(self):
        recs = make_records()
        ev = E.Evaluation(recs, perfect(recs))
        self.assertAlmostEqual(ev.ap()["ap50_95"], 1.0)
        self.assertAlmostEqual(ev.recall_at_fppi(0.1), 1.0)
        op = ev.at_threshold(0.5)
        self.assertEqual(op["fp"], 0)
        self.assertEqual(op["negative_images_with_fp"], 0)
        empty = E.Evaluation(recs, {})
        self.assertEqual(empty.ap()["ap50_95"], 0.0)
        self.assertEqual(empty.missing_predictions, len(recs))

    def test_matches_pycocotools(self):
        try:
            from pycocotools.coco import COCO
            from pycocotools.cocoeval import COCOeval
        except ImportError:
            self.skipTest("pycocotools not installed")
        import contextlib, io
        recs = make_records(n_groups=12, per_group=8, seed=3)
        preds = noisy(recs, seed=4)
        ours = E.Evaluation(recs, preds).ap()
        images, anns, dets = [], [], []
        for i, r in enumerate(recs):
            images.append(dict(id=i, width=r["width"], height=r["height"]))
            for b in E.gt_xyxy(r):
                anns.append(dict(id=len(anns) + 1, image_id=i, category_id=1, iscrowd=0,
                                 bbox=[b[0], b[1], b[2] - b[0], b[3] - b[1]],
                                 area=(b[2] - b[0]) * (b[3] - b[1])))
            for d in preds[r["id"]]:
                dets.append(dict(image_id=i, category_id=1, score=float(d[4]),
                                 bbox=[d[0], d[1], d[2] - d[0], d[3] - d[1]]))
        with contextlib.redirect_stdout(io.StringIO()):
            gt = COCO()
            gt.dataset = dict(images=images, annotations=anns, categories=[dict(id=1, name="lobster")])
            gt.createIndex()
            ev = COCOeval(gt, gt.loadRes(dets), "bbox")
            ev.evaluate(); ev.accumulate(); ev.summarize()
        self.assertAlmostEqual(ours["ap50_95"], ev.stats[0], places=6)
        self.assertAlmostEqual(ours["ap50"], ev.stats[1], places=6)
        self.assertAlmostEqual(ours["ap75"], ev.stats[2], places=6)

    def test_weights_equal_duplication(self):
        recs = make_records(seed=5)
        preds = noisy(recs, seed=6)
        ev = E.Evaluation(recs, preds)
        counts = np.zeros(len(ev.groups), dtype=int)
        counts[0], counts[3] = 2, 1
        w = ev.group_weights(counts)
        # Duplicate group 0 explicitly, renaming ids so they are distinct images.
        g0 = [r for r in recs if r["group"] == ev.groups[0]]
        g3 = [r for r in recs if r["group"] == ev.groups[3]]
        dup = g0 + [dict(r, id=r["id"] + "_copy") for r in g0] + g3
        dpreds = {**preds, **{r["id"] + "_copy": preds[r["id"]] for r in g0}}
        ref = E.Evaluation(dup, dpreds)
        self.assertAlmostEqual(ev.ap(w)["ap50_95"], ref.ap()["ap50_95"], places=9)
        self.assertAlmostEqual(ev.recall_at_fppi(0.5, w), ref.recall_at_fppi(0.5), places=9)

    def test_negative_fp_and_threshold(self):
        recs = make_records(seed=7)
        preds = noisy(recs, seed=8, fp_rate=2.0)
        ev = E.Evaluation(recs, preds)
        t = ev.choose_threshold("f1")
        brute = max(np.unique(np.round(ev.score, 4)), key=lambda x: (ev.at_threshold(x)["f1"], x))
        self.assertAlmostEqual(ev.at_threshold(t)["f1"], ev.at_threshold(brute)["f1"], places=9)
        t2 = ev.choose_threshold("fppi=0.2")
        self.assertLessEqual(ev.at_threshold(t2)["fp_per_image"], 0.2 + 1e-9)
        op = ev.at_threshold(0.0)
        self.assertGreater(op["fp_per_negative_image"], 0)

    def test_paired_compare(self):
        recs = make_records(n_groups=14, seed=9)
        good = {"holdout": [E.Evaluation(recs, noisy(recs, s, fp_rate=0.3, miss=0.05)) for s in (1, 2)]}
        bad = {"holdout": [E.Evaluation(recs, noisy(recs, s, fp_rate=3.0, miss=0.4)) for s in (3, 4)]}
        res = E.compare(bad, good, n=300)
        self.assertGreater(res["ap50_95"]["ci_low"], 0)
        self.assertGreater(res["ap50_95"]["prob_b_better"], 0.95)
        same = E.compare(good, good, n=200)
        self.assertAlmostEqual(same["ap50_95"]["diff"], 0.0)

    def test_compare_rejects_mismatched_images(self):
        a = make_records(seed=1)
        b = a[:-1]
        with self.assertRaises(ValueError):
            E.compare({"holdout": [E.Evaluation(a, {})]}, {"holdout": [E.Evaluation(b, {})]}, n=10)

    def test_predictions_file_roundtrip(self):
        recs = make_records(seed=2)
        preds = noisy(recs, seed=3)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "p.jsonl"
            p.write_text("".join(json.dumps({"id": k, "boxes": v.tolist()}) + "\n" for k, v in preds.items()))
            back = E.load_predictions(p)
            self.assertEqual(set(back), set(preds))
            p.write_text(p.read_text() + json.dumps({"id": recs[0]["id"], "boxes": []}) + "\n")
            with self.assertRaises(ValueError):
                E.load_predictions(p)


class CanonicalTests(unittest.TestCase):
    def test_split_matches_kaggle_algorithm(self):
        groups = [f"g{i:02d}_20220101" for i in range(45)]
        ours = C.assign_splits(groups)
        order = sorted(groups)
        random.Random(42).shuffle(order)
        n = max(1, round(len(order) * .15))
        theirs = {g: "test" if i < n else "val" if i < 2 * n else "train" for i, g in enumerate(order)}
        self.assertEqual(ours, theirs)

    def test_folds_exclude_test_and_are_deterministic(self):
        recs = make_records(n_groups=20, seed=11)
        split = C.assign_splits(r["group"] for r in recs)
        f1 = C.assign_folds(recs, split, restarts=20)
        f2 = C.assign_folds(recs, split, restarts=20)
        self.assertEqual(f1, f2)
        self.assertFalse(any(split[g] == "test" for g in f1))
        self.assertEqual(set(f1.values()), set(range(C.K_FOLDS)))

    def test_group_key(self):
        self.assertEqual(C.group_key("16_HERR_01_CW_20220509_GP141792scene00001"), "16_HERR_01_CW_20220509")
        self.assertEqual(C.group_key("06_HERR_02_CW_20200901_GP299683_06301"), "06_HERR_02_CW_20200901")

    def test_yolo_view(self):
        recs = make_records(n_groups=8, seed=12)
        split = C.assign_splits(r["group"] for r in recs)
        folds = C.assign_folds(recs, split, restarts=5)
        for r in recs:
            r["split"], r["fold"] = split[r["group"]], folds.get(r["group"])
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "img").mkdir(); (d / "lab").mkdir()
            for r in recs:
                (d / "img" / f"{r['id']}.png").write_bytes(b"x")
                if r["boxes"]:
                    (d / "lab" / f"{r['id']}.txt").write_text("0 0.5 0.5 0.1 0.1\n")
            y = C.yolo_view(recs, 0, d / "img", d / "lab", d / "view")
            self.assertTrue(y.exists())
            val = {p.stem for p in (d / "view/images/val").iterdir()}
            self.assertEqual(val, {r["id"] for r in recs if r["fold"] == 0})
            self.assertFalse((d / "view/images/test").exists())
            negs = [r for r in recs if not r["boxes"] and r["fold"] == 0]
            for r in negs:
                self.assertEqual((d / "view/labels/val" / f"{r['id']}.txt").read_text(), "")
            with self.assertRaises(FileExistsError):
                C.yolo_view(recs, 0, d / "img", d / "lab", d / "view")


class RealArtifactTests(unittest.TestCase):
    """Run only where artifacts/canonical_v1 exists."""

    def setUp(self):
        if not (C.OUT / "images.json").exists():
            self.skipTest("canonical_v1 not built")

    def test_saved_split_verifies(self):
        rep = C.verify()
        self.assertTrue(rep["split_rederived"])
        self.assertTrue(rep["folds_rederived"])
        self.assertTrue(rep["groups_disjoint"])
        self.assertEqual(rep["raw_labels"]["changed_since_build"], 0)

    def test_perfect_predictions_on_real_val(self):
        recs = C.partition(C.load(), "holdout")["val"]
        ev = E.Evaluation(recs, perfect(recs))
        self.assertAlmostEqual(ev.ap()["ap50_95"], 1.0)


if __name__ == "__main__":
    unittest.main()
