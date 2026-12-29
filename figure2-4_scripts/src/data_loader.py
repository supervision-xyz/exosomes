# -*- coding: utf-8 -*-
"""Manifest loading, data-quality validation and fixed-dataset spectrum loading."""
import csv
import hashlib
import os
import sys
from collections import Counter

import numpy as np

from .config import (
    CH_LO, CH_HI, CLASS_ORDER, CORR_DIR, DATA_ROOT, EN_TO_RAW, MANIFEST,
    MANIFEST_FIELDS, N_CLASSES, N_CORRECTED, N_PER_CLASS, N_POINTS, N_TOTAL,
    WN_LO, WN_HI,
)


def _parse_bool(value):
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in ("true", "1", "yes", "y", "是", "是(成像谱)"):
        return True
    if s in ("false", "0", "no", "n", "否", "否(a池原样)"):
        return False
    raise ValueError(f"Cannot parse baseline_corrected value: {value!r}")


def load_manifest(path=None, validate=True):
    """Load the fixed 300-spectrum manifest.

    The manifest is the single source of truth for all training and plotting scripts.
    Missing manifest or missing files raise errors; there is no silent fallback.
    """
    path = path or MANIFEST
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Manifest not found: {path}. Run `python prepare_manifest.py` to create "
            "manifest.csv from the legacy manifest / raw pools under EXO_DATA_ROOT."
        )
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        missing = [c for c in MANIFEST_FIELDS if c not in fieldnames]
        if missing:
            raise ValueError(f"Manifest {path} is missing required columns: {missing}")
        rows = []
        for i, raw in enumerate(reader, start=2):
            row = {k: (raw.get(k) or "").strip() for k in MANIFEST_FIELDS}
            try:
                row["baseline_corrected"] = _parse_bool(row["baseline_corrected"])
            except ValueError as exc:
                raise ValueError(f"Manifest line {i}: {exc}") from exc
            rows.append(row)
    if validate:
        validate_manifest(rows)
    return rows


def validate_manifest(rows, n_total=N_TOTAL, n_classes=N_CLASSES,
                      n_per_class=N_PER_CLASS, n_corrected=N_CORRECTED):
    """Validate manifest counts, IDs, paths and baseline-correction flags."""
    errors = []
    if len(rows) != n_total:
        errors.append(f"expected {n_total} spectra, found {len(rows)}")

    classes = [r["class_label"] for r in rows]
    unknown = sorted(set(classes) - set(CLASS_ORDER))
    if unknown:
        errors.append(f"unknown class_label values: {unknown}")
    counts = Counter(classes)
    if len(counts) != n_classes:
        errors.append(f"expected {n_classes} classes, found {len(counts)}: {dict(counts)}")
    for c in CLASS_ORDER:
        if counts.get(c, 0) != n_per_class:
            errors.append(f"class {c!r}: expected {n_per_class} spectra, found {counts.get(c, 0)}")

    ids = [r["spectrum_id"] for r in rows]
    dup_ids = sorted(k for k, v in Counter(ids).items() if v > 1)
    if dup_ids:
        errors.append(f"duplicate spectrum_id values: {dup_ids}")

    rel_paths = [r["relative_path"].replace("\\", "/") for r in rows]
    dup_paths = sorted(k for k, v in Counter(rel_paths).items() if v > 1)
    if dup_paths:
        errors.append(f"duplicate relative_path values: {dup_paths}")

    n_corr = 0
    for i, (r, rel) in enumerate(zip(rows, rel_paths), start=1):
        if r["data_source"] not in ("A", "B"):
            errors.append(f"row {i}: data_source must be A or B, got {r['data_source']!r}")
        if not r["spectrum_id"]:
            errors.append(f"row {i}: empty spectrum_id")
        if not rel:
            errors.append(f"row {i}: empty relative_path")
        if r["baseline_corrected"]:
            n_corr += 1
        if r["data_source"] == "A" and r["baseline_corrected"]:
            errors.append(f"row {i}: data_source A must have baseline_corrected=false")
        if r["data_source"] == "B" and not r["baseline_corrected"]:
            errors.append(f"row {i}: data_source B must have baseline_corrected=true")
        expected_folder = EN_TO_RAW.get(r["class_label"])
        folder = rel.split("/")[0] if rel else ""
        if expected_folder and folder != expected_folder:
            errors.append(
                f"row {i}: relative_path folder {folder!r} does not match class_label "
                f"{r['class_label']!r} (expected {expected_folder!r})"
            )
    if n_corrected is not None and n_corr != n_corrected:
        errors.append(f"expected {n_corrected} baseline-corrected spectra, found {n_corr}")

    if errors:
        raise ValueError("Manifest validation failed:\n - " + "\n - ".join(errors))
    return True


def load_spectra(manifest_path=None, data_root=None, corr_dir=None,
                 validate=True, strict_duplicates=False):
    """Load the fixed analysis set through the manifest.

    Returns
    -------
    X : ndarray (n, n_points)
        Cropped but unnormalized intensities.
    y : ndarray (n,)
        English class labels.
    names : list of str
        Spectrum file names.
    groups : ndarray (n,)
        Source-group labels for the supplementary group-aware CV.
    wn : ndarray (n_points,)
        Wavenumbers in the analysis range.
    wn_full : ndarray (n_full,)
        Full wavenumber axis of the first spectrum.
    rows : list of dict
        Manifest rows.

    Raises on missing baseline-corrected files, malformed files, inconsistent
    wavenumber axes, non-finite values, all-zero spectra and invalid C-H
    normalization denominators. Duplicate spectra are reported as a warning and
    retained (the paper dataset contains one known duplicate pair).
    """
    rows = load_manifest(manifest_path, validate=validate)
    if corr_dir is None:
        root = data_root if data_root is not None else DATA_ROOT
        corr_dir = os.path.join(root, "当前分析集_300条光谱", "光谱_基线校正")

    X, y, names, groups = [], [], [], []
    wn_full = None
    mask = None
    wn = None
    for row in rows:
        rel = row["relative_path"].replace("\\", os.sep).replace("/", os.sep)
        fp = os.path.join(corr_dir, rel)
        if not os.path.isfile(fp):
            raise FileNotFoundError(
                f"Baseline-corrected spectrum missing (no fallback to raw data): {fp} "
                f"[spectrum_id={row['spectrum_id']}]"
            )
        try:
            arr = np.loadtxt(fp)
        except (OSError, ValueError) as exc:
            raise ValueError(f"Failed to read spectrum {fp}: {exc}") from exc
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError(f"Malformed spectrum {fp}: expected 2 columns, got shape {arr.shape}")

        if wn_full is None:
            wn_full = arr[:, 0].astype(float)
            if not np.all(np.isfinite(wn_full)) or np.any(np.diff(wn_full) <= 0):
                raise ValueError(f"Invalid wavenumber axis in {fp}: must be finite and strictly increasing")
            mask = (wn_full >= WN_LO) & (wn_full <= WN_HI)
            wn = wn_full[mask]
            if len(wn) != N_POINTS:
                raise ValueError(
                    f"Expected {N_POINTS} points in {WN_LO:.0f}-{WN_HI:.0f} cm-1, "
                    f"got {len(wn)} in {fp}"
                )
        elif arr.shape[0] != wn_full.shape[0] or not np.allclose(arr[:, 0], wn_full, rtol=0, atol=1e-6):
            raise ValueError(
                f"Wavenumber axis mismatch in {fp} [spectrum_id={row['spectrum_id']}]"
            )

        s = arr[mask, 1].astype(float)
        if not np.all(np.isfinite(s)):
            raise ValueError(
                f"Non-finite intensity values in {fp} [spectrum_id={row['spectrum_id']}]"
            )
        if np.all(s == 0):
            raise ValueError(f"All-zero spectrum: {fp} [spectrum_id={row['spectrum_id']}]")
        ref_mask = (wn >= CH_LO) & (wn <= CH_HI)
        if not np.any(ref_mask):
            raise ValueError(f"No C-H region points for {fp}")
        ref = float(np.max(s[ref_mask]))
        if not np.isfinite(ref) or ref <= 0:
            raise ValueError(
                f"Invalid C-H normalization denominator ({ref}) in {fp} "
                f"[spectrum_id={row['spectrum_id']}]"
            )

        X.append(s)
        y.append(row["class_label"])
        names.append(os.path.basename(rel))
        if row["data_source"] == "A":
            groups.append(f"{row['class_label']}|A:{os.path.basename(rel)}")
        else:
            groups.append(f"{row['class_label']}|{row['acquisition_unit_id']}")

    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    groups = np.asarray(groups)

    seen = {}
    duplicates = []
    for i, s in enumerate(X):
        digest = hashlib.md5(np.round(s, 10).tobytes()).hexdigest()
        if digest in seen:
            duplicates.append((rows[seen[digest]]["spectrum_id"], rows[i]["spectrum_id"]))
        else:
            seen[digest] = i
    if duplicates:
        msg = "Duplicate spectra detected (retained, not deleted): " + "; ".join(
            f"{a} == {b}" for a, b in duplicates
        )
        if strict_duplicates:
            raise ValueError(msg)
        print("WARNING: " + msg, file=sys.stderr)

    return X, y, names, groups, wn, wn_full, rows
