"""Unit and regression checks. No image data, cached features or model files required."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import handoff
import numpy as np
from check_inputs import FEATURES, check_histogram, restore
from check_project import SIZES, read
from prepare_protocol import OUT
from train_baselines import (
    export_model,
    frozen,
    metrics,
    paired,
    scores,
    select,
    sha,
    target,
)


class HandoffTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name) / "example.npz"
        self.names = ["z", "a", "b"]
        self.ids = ["x", "y", "z"]
        self.x = np.eye(3, dtype=np.float32)
        fake = patch.object(handoff, "expected", return_value=(self.ids, self.names, self.names))
        fake.start()
        self.addCleanup(fake.stop)

    def save(self, ids=None, labels=None, names=None, x=None):
        handoff.save(
            self.path,
            "ds",
            "val",
            ids or self.ids,
            labels or self.names,
            names or self.names,
            self.x if x is None else x,
            "margin",
        )

    def test_missing(self):
        with self.assertRaisesRegex(ValueError, "IDs"):
            self.save(ids=self.ids[:-1])

    def test_duplicate(self):
        with self.assertRaisesRegex(ValueError, "IDs"):
            self.save(ids=["x", "x", "z"])

    def test_row_reordering(self):
        self.save(ids=self.ids[::-1], labels=self.names[::-1], x=self.x[::-1])
        np.testing.assert_array_equal(handoff.load(self.path, "ds", "val", "margin"), self.x)

    def test_tampered_row_order(self):
        self.save()
        with np.load(self.path, allow_pickle=False) as z:
            fields = dict(z)
        fields["sample_id"] = fields["sample_id"][::-1]
        np.savez(self.path, **fields)
        with self.assertRaisesRegex(ValueError, "sample_id"):
            handoff.load(self.path, "ds", "val", "margin")

    def test_label_mismatch(self):
        with self.assertRaisesRegex(ValueError, "label mismatch"):
            self.save(labels=self.names[::-1])

    def test_column_order(self):
        with self.assertRaisesRegex(ValueError, "class order"):
            self.save(names=sorted(self.names))

    def test_nonfinite(self):
        for v in [np.nan, np.inf, -np.inf]:
            with self.subTest(v=v), self.assertRaisesRegex(ValueError, "finite"):
                x = self.x.copy()
                x[0, 0] = v
                self.save(x=x)

    def test_score_width(self):
        with self.assertRaisesRegex(ValueError, "width"):
            self.save(x=self.x[:, :2])

    def test_feature_contract(self):
        x = np.zeros((2, 256), dtype=np.float32)
        x[0, :2] = 0.5
        self.assertEqual(check_histogram(x, "food101", "bovw"), 1)
        with self.assertRaises(ValueError):
            check_histogram(x, "imagenette", "bovw")
        with self.assertRaises(ValueError):
            check_histogram(x, "food101", "hsv")
        with self.assertRaises(ValueError):
            check_histogram(np.zeros((2, 1024), dtype=np.float32), "food101", "hsv")
        x[0, 0] = -0.5
        with self.assertRaises(ValueError):
            check_histogram(x, "food101", "bovw")

    def test_model_roundtrip_and_tie(self):
        y = np.arange(3)
        model, rows = select(self.x, y, self.x, y, 3)
        self.assertEqual(model.C, 0.1)
        self.assertEqual(sum(r["selected"] for r in rows), 1)
        export_model(self.path, model, self.names)
        record = {"model_sha256": sha(self.path), "C": model.C}
        saved = frozen(self.path, record, self.names)
        np.testing.assert_array_equal(scores(saved, self.x, 3), scores(model, self.x, 3))
        with self.assertRaisesRegex(ValueError, "changed"):
            frozen(self.path, dict(record, model_sha256="bad"), self.names)

    def test_fixed_denominator(self):
        result, _, _ = metrics(np.array([0, 1]), np.array([0, 1]), 3)
        self.assertAlmostEqual(result["macro_f1"], 2 / 3)


class PublishedResults(unittest.TestCase):
    def test_all_scores_and_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            for split in ["val", "test"]:
                records = read(OUT / f"{split}_metrics.csv")
                for ds in SIZES:
                    ids, _, names, y = target(ds, split)
                    preds = []
                    for method in FEATURES:
                        restore(OUT, Path(tmp), ds, split, method)
                        path = Path(tmp) / ds / split / (method + "_scores.npz")
                        pred = handoff.load(path, ds, split, "margin").argmax(1)
                        preds.append(pred)
                        row = next(
                            r for r in records if r["dataset"] == ds and r["method"] == method
                        )
                        summary, cm, _ = metrics(y, pred, len(names))
                        for k, v in summary.items():
                            self.assertAlmostEqual(v, float(row[k]))
                        saved = read(OUT / ds / split / (method + "_confusion.csv"))
                        self.assertEqual([r["actual"] for r in saved], names)
                        np.testing.assert_array_equal(
                            cm, [[int(r[c]) for c in names] for r in saved]
                        )
                        if split == "test" and ds == "food101":
                            mask = np.array(ids) != "waffles/899285"
                            reduced, _, _ = metrics(y[mask], pred[mask], len(names))
                            line = next(
                                r
                                for r in read(OUT / "overlap_sensitivity.csv")
                                if r["method"] == method
                            )
                            for k, v in reduced.items():
                                self.assertAlmostEqual(v, float(line[k]))
                    record = next(r for r in read(OUT / f"{split}_pairs.csv") if r["dataset"] == ds)
                    for k, v in paired(y, *preds).items():
                        self.assertAlmostEqual(v, float(record[k]))

    def test_validation_selection(self):
        trials = read(OUT / "baseline_search.csv")
        self.assertEqual(len(trials), 12)
        for ds in SIZES:
            for m in FEATURES:
                grid = [r for r in trials if r["dataset"] == ds and r["method"] == m]
                self.assertEqual(sorted(float(r["C"]) for r in grid), [0.1, 1.0, 10.0])
                best = max(grid, key=lambda r: (float(r["macro_f1"]), -float(r["C"])))
                self.assertEqual([r for r in grid if r["selected"] == "1"], [best])
                val = next(
                    r
                    for r in read(OUT / "val_metrics.csv")
                    if r["dataset"] == ds and r["method"] == m
                )
                for k in ["correct", "macro_f1", "C"]:
                    self.assertEqual(best[k], val[k])


if __name__ == "__main__":
    unittest.main()
