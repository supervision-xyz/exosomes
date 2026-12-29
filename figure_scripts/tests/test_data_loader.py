# -*- coding: utf-8 -*-
"""Tests for manifest validation, spectrum loading and preprocessing."""
import contextlib
import csv
import io
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.config import EN_TO_RAW, MANIFEST_FIELDS  # noqa: E402
from src.data_loader import load_manifest, load_spectra, validate_manifest  # noqa: E402
from src.preprocessing import ch_normalize, deriv1  # noqa: E402


def make_wn_full():
    """Synthetic wavenumber axis with exactly 739 points in 400-3000 cm-1."""
    left = np.linspace(100.0, 399.0, 50)
    mid = np.linspace(400.0, 3000.0, 739)
    right = np.linspace(3001.0, 3200.0, 50)
    return np.concatenate([left, mid, right])


def synthetic_spectrum(wn_full, center=2900.0):
    return np.exp(-((wn_full - center) / 30.0) ** 2) + 0.1 + 0.01 * np.exp(-((wn_full - 1450.0) / 20.0) ** 2)


def write_spec(path, wn, intensity):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savetxt(path, np.column_stack([wn, intensity]))


def write_manifest(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("true" if r[k] is True else "false" if r[k] is False else r[k])
                        for k in MANIFEST_FIELDS})


def make_row(class_en, i, source="A"):
    raw = EN_TO_RAW[class_en]
    return {
        "spectrum_id": f"{class_en}/spec_{i}",
        "class_label": class_en,
        "acquisition_unit_id": f"{source}:unit_{i}",
        "data_source": source,
        "relative_path": f"{raw}/spec_{i}.txt",
        "baseline_corrected": source == "B",
    }


class TestManifestValidation(unittest.TestCase):
    def test_valid_manifest_roundtrip(self):
        rows = []
        classes = list(EN_TO_RAW)
        for c in classes:
            for i in range(50):
                source = "B" if i < 12 else "A"
                rows.append(make_row(c, f"{c}_{i}".replace(" ", "_"), source))
        self.assertEqual(len(rows), 300)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "manifest.csv")
            write_manifest(p, rows)
            loaded = load_manifest(p, validate=True)
        self.assertEqual(len(loaded), 300)
        self.assertEqual(sum(r["baseline_corrected"] for r in loaded), 72)
        self.assertTrue(validate_manifest(loaded))

    def test_rejects_insufficient_count(self):
        rows = []
        for c in EN_TO_RAW:
            for i in range(50):
                rows.append(make_row(c, f"{c}_{i}".replace(" ", "_")))
        rows = rows[:-1]
        with self.assertRaises(ValueError) as ctx:
            validate_manifest(rows)
        self.assertIn("expected 300 spectra", str(ctx.exception))

    def test_rejects_duplicate_ids(self):
        rows = []
        for c in EN_TO_RAW:
            for i in range(50):
                rows.append(make_row(c, f"{c}_{i}".replace(" ", "_")))
        rows[1]["spectrum_id"] = rows[0]["spectrum_id"]
        with self.assertRaises(ValueError) as ctx:
            validate_manifest(rows)
        self.assertIn("duplicate spectrum_id", str(ctx.exception))

    def test_rejects_unknown_class(self):
        rows = []
        for c in EN_TO_RAW:
            for i in range(50):
                rows.append(make_row(c, f"{c}_{i}".replace(" ", "_")))
        rows[0]["class_label"] = "Unknown"
        with self.assertRaises(ValueError) as ctx:
            validate_manifest(rows)
        self.assertIn("unknown class_label", str(ctx.exception))

    def test_rejects_wrong_correction_flag(self):
        rows = []
        for c in EN_TO_RAW:
            for i in range(50):
                rows.append(make_row(c, f"{c}_{i}".replace(" ", "_"), "B" if i < 12 else "A"))
        rows[0]["baseline_corrected"] = False
        with self.assertRaises(ValueError) as ctx:
            validate_manifest(rows)
        self.assertIn("data_source B must have baseline_corrected=true", str(ctx.exception))

    def test_missing_manifest_raises(self):
        with self.assertRaises(FileNotFoundError):
            load_manifest(os.path.join(tempfile.gettempdir(), "definitely_missing_manifest.csv"))


class TestLoadSpectra(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.wn = make_wn_full()
        self.s = synthetic_spectrum(self.wn)

    def tearDown(self):
        self.tmp.cleanup()

    def _load(self, rows, validate=False):
        mp = os.path.join(self.dir, "manifest.csv")
        write_manifest(mp, rows)
        return load_spectra(manifest_path=mp, corr_dir=self.dir, validate=validate)

    def test_missing_file_raises_no_fallback(self):
        rows = [make_row("NK", "a")]
        with self.assertRaises(FileNotFoundError) as ctx:
            self._load(rows)
        self.assertIn("no fallback to raw data", str(ctx.exception))

    def test_wavenumber_mismatch_raises(self):
        r1 = make_row("NK", "a")
        r2 = make_row("Fibroblast", "b")
        write_spec(os.path.join(self.dir, r1["relative_path"]), self.wn, self.s)
        write_spec(os.path.join(self.dir, r2["relative_path"]), self.wn + 0.5, self.s)
        with self.assertRaises(ValueError) as ctx:
            self._load([r1, r2])
        self.assertIn("Wavenumber axis mismatch", str(ctx.exception))

    def test_wrong_number_of_points_raises(self):
        r = make_row("NK", "a")
        wn_short = np.linspace(400.0, 3000.0, 700)
        write_spec(os.path.join(self.dir, r["relative_path"]), wn_short, np.ones_like(wn_short))
        with self.assertRaises(ValueError) as ctx:
            self._load([r])
        self.assertIn("Expected 739 points", str(ctx.exception))

    def test_nonfinite_and_zero_spectrum_raise(self):
        r1 = make_row("NK", "nan")
        s_nan = self.s.copy()
        s_nan[500] = np.nan
        write_spec(os.path.join(self.dir, r1["relative_path"]), self.wn, s_nan)
        with self.assertRaises(ValueError) as ctx:
            self._load([r1])
        self.assertIn("Non-finite intensity", str(ctx.exception))

        r2 = make_row("NK", "zero")
        write_spec(os.path.join(self.dir, r2["relative_path"]), self.wn, np.zeros_like(self.s))
        with self.assertRaises(ValueError) as ctx:
            self._load([r2])
        self.assertIn("All-zero spectrum", str(ctx.exception))

    def test_bad_ch_reference_raises(self):
        r = make_row("NK", "neg")
        s_neg = self.s - 2.0  # negative everywhere, including the C-H region
        write_spec(os.path.join(self.dir, r["relative_path"]), self.wn, s_neg)
        with self.assertRaises(ValueError) as ctx:
            self._load([r])
        self.assertIn("Invalid C-H normalization denominator", str(ctx.exception))

    def test_duplicate_spectrum_warns_and_is_retained(self):
        r1 = make_row("NK", "a")
        r2 = make_row("Fibroblast", "b")
        write_spec(os.path.join(self.dir, r1["relative_path"]), self.wn, self.s)
        write_spec(os.path.join(self.dir, r2["relative_path"]), self.wn, self.s)
        buf = io.StringIO()
        with contextlib.redirect_stderr(buf):
            X, y, names, groups, wn, wn_full, rows = self._load([r1, r2])
        self.assertEqual(X.shape[0], 2)
        self.assertIn("Duplicate spectra detected", buf.getvalue())
        self.assertIn("retained", buf.getvalue())

    def test_loads_english_labels_and_groups(self):
        r1 = make_row("NK", "a", "A")
        r2 = make_row("Fibroblast", "b", "B")
        write_spec(os.path.join(self.dir, r1["relative_path"]), self.wn, self.s)
        write_spec(os.path.join(self.dir, r2["relative_path"]), self.wn, synthetic_spectrum(self.wn, 2800.0))
        X, y, names, groups, wn, wn_full, rows = self._load([r1, r2])
        self.assertEqual(X.shape, (2, 739))
        self.assertEqual(list(y), ["NK", "Fibroblast"])
        self.assertEqual(len(wn), 739)
        self.assertEqual(groups[0], "NK|A:spec_a.txt")
        self.assertEqual(groups[1], "Fibroblast|B:unit_b")


class TestPreprocessing(unittest.TestCase):
    def test_ch_normalize_scales_ch_max_to_one(self):
        wn = make_wn_full()
        X = np.vstack([synthetic_spectrum(wn), 2.0 * synthetic_spectrum(wn)])
        out = ch_normalize(X, wn)
        mask = (wn >= 2850) & (wn <= 3000)
        np.testing.assert_allclose(out[:, mask].max(axis=1), 1.0)

    def test_ch_normalize_rejects_bad_values(self):
        wn = make_wn_full()
        X = synthetic_spectrum(wn)[None, :]
        with self.assertRaises(ValueError):
            ch_normalize(X - 5.0, wn)
        Xn = X.copy()
        Xn[0, 10] = np.nan
        with self.assertRaises(ValueError):
            ch_normalize(Xn, wn)
        with self.assertRaises(ValueError):
            ch_normalize(X, np.linspace(0, 2000, X.shape[1]))

    def test_deriv1_shape_and_finite(self):
        X = np.random.default_rng(0).normal(size=(3, 739))
        d = deriv1(X)
        self.assertEqual(d.shape, X.shape)
        self.assertTrue(np.all(np.isfinite(d)))


if __name__ == "__main__":
    unittest.main()
