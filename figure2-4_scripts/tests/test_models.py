# -*- coding: utf-8 -*-
"""Tests for the PLSDA classifier, pipelines, evaluation helpers and KDE guard."""
import os
import sys
import tempfile
import unittest

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import cross_val_predict, StratifiedKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.evaluation import (  # noqa: E402
    binary_baselines, pct, safe_accuracy, safe_balanced_accuracy,
)
from src.labels import decode_labels, encode_labels  # noqa: E402
from src.models import PLSDA, build_pipelines, normalize_binary_models  # noqa: E402
from src.plotting import kde_curve  # noqa: E402


def make_data(n_per_class=20, n_features=30, n_classes=3, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0.0, 3.0, size=(n_classes, n_features))
    X, y = [], []
    for c in range(n_classes):
        X.append(rng.normal(loc=centers[c], size=(n_per_class, n_features)))
        y.extend([f"class{c}"] * n_per_class)
    return np.vstack(X), np.array(y)


class TestPLSDA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y = make_data()

    def test_multiclass_fit_predict_and_scores(self):
        m = PLSDA(n_components=3).fit(self.X, self.y)
        self.assertEqual(list(m.classes_), ["class0", "class1", "class2"])
        pred = m.predict(self.X)
        self.assertEqual(pred.shape, (len(self.y),))
        scores = m.decision_function(self.X)
        self.assertEqual(scores.shape, (len(self.y), 3))
        proba = m.predict_proba(self.X)
        self.assertEqual(proba.shape, (len(self.y), 3))
        np.testing.assert_allclose(proba.sum(axis=1), 1.0)
        self.assertTrue(np.all(proba >= 0))

    def test_clone_and_cross_val_predict(self):
        m = PLSDA(n_components=4)
        m2 = clone(m)
        self.assertEqual(m2.get_params(), {"n_components": 4})
        pred = cross_val_predict(clone(m), self.X, self.y, cv=3)
        self.assertEqual(pred.shape, self.y.shape)
        acc = np.mean(pred == self.y)
        self.assertGreater(acc, 0.7)

    def test_binary_classification(self):
        yb = (self.y == "class0").astype(int)
        m = PLSDA(n_components=2).fit(self.X, yb)
        self.assertEqual(list(m.classes_), [0, 1])
        pred = cross_val_predict(clone(m), self.X, yb,
                                 cv=StratifiedKFold(3, shuffle=True, random_state=0))
        self.assertEqual(set(np.unique(pred)) - {0, 1}, set())
        self.assertEqual(m.predict_proba(self.X).shape, (len(yb), 2))

    def test_joblib_save_and_load(self):
        m = PLSDA(n_components=3).fit(self.X, self.y)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "plsda.joblib")
            joblib.dump(m, p)
            loaded = joblib.load(p)
        self.assertIsInstance(loaded, PLSDA)
        self.assertEqual(loaded.get_params(), {"n_components": 3})
        np.testing.assert_array_equal(loaded.predict(self.X), m.predict(self.X))
        np.testing.assert_allclose(loaded.predict_proba(self.X), m.predict_proba(self.X))

    def test_single_class_raises(self):
        with self.assertRaises(ValueError):
            PLSDA(2).fit(self.X, np.zeros(len(self.X)))

    def test_legacy_n_attribute_supported(self):
        m = PLSDA(3).fit(self.X, self.y)
        legacy = PLSDA(3)
        legacy.pls_ = m.pls_
        legacy.classes_ = m.classes_
        legacy.n = 3
        del legacy.n_components
        np.testing.assert_array_equal(legacy.predict(self.X), m.predict(self.X))


class TestPipelinesAndHelpers(unittest.TestCase):
    def test_build_pipelines_keys_and_seed(self):
        pipes = build_pipelines(0)
        for key in ("SVM-PCA10", "SVM-PCA30", "SVM-direct(400-3000)", "RF-PCA30",
                    "LDA-PCA20", "LR-PCA20", "KNN-PCA30", "PLS-DA"):
            self.assertIn(key, pipes)
            clone(pipes[key])
        self.assertEqual(pipes["RF-PCA30"].named_steps["m"].random_state, 0)
        self.assertEqual(pipes["SVM-PCA30"].named_steps["m"].random_state, 0)
        self.assertEqual(pipes["LR-PCA20"].named_steps["m"].random_state, 0)

    def test_normalize_binary_models(self):
        out = normalize_binary_models({"binary_models": {"成纤维": 1, "NK": 2}},
                                      {"成纤维": "Fibroblast", "NK": "NK"})
        self.assertEqual(set(out), {"Fibroblast", "NK"})
        self.assertEqual(normalize_binary_models({}, {}), {})

    def test_safe_metrics_and_baselines(self):
        self.assertIsNone(safe_accuracy([], []))
        self.assertIsNone(safe_balanced_accuracy([], []))
        self.assertEqual(pct(None), "n/a")
        self.assertEqual(pct(float("nan")), "n/a")
        self.assertEqual(pct(0.5), "50.0%")
        yb = np.array([1] * 50 + [0] * 250)
        bl = binary_baselines(yb)
        self.assertEqual(bl["n_pos"], 50)
        self.assertEqual(bl["n_neg"], 250)
        self.assertAlmostEqual(bl["prevalence"], 50 / 300)
        self.assertAlmostEqual(bl["majority_accuracy"], 250 / 300)
        self.assertEqual(bl["balanced_chance"], 0.5)

    def test_kde_curve_degenerate_inputs(self):
        grid = np.linspace(0, 1, 20)
        self.assertTrue(np.all(kde_curve([0.5, 0.5, 0.5], grid) == 0))
        self.assertTrue(np.all(kde_curve([0.5], grid) == 0))
        y = kde_curve(np.linspace(0, 1, 30), grid)
        self.assertTrue(np.all(np.isfinite(y)))
        self.assertGreater(y.max(), 0)

    def test_label_encoding_preserves_class_order(self):
        y = np.array(["Adipose", "NK", "Cartilage", "NK"])
        codes = encode_labels(y)
        np.testing.assert_array_equal(codes, [3, 0, 5, 0])
        np.testing.assert_array_equal(decode_labels(codes), y)
        with self.assertRaises(ValueError):
            encode_labels(["Unknown"])
        with self.assertRaises(ValueError):
            decode_labels([6])


if __name__ == "__main__":
    unittest.main()
