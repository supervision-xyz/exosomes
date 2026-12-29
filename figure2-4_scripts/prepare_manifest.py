# -*- coding: utf-8 -*-
"""Create the fixed manifest.csv used by all training and plotting scripts.

Two input modes are supported:
1. A legacy analysis-set manifest CSV already exists under EXO_DATA_ROOT. Its
   fixed 300 spectra are converted to the standard English schema. If the raw
   pools are available, row order is aligned with the original balanced-sampling
   order so that cross-validation splits and paper results are preserved.
2. No legacy manifest exists: the original balanced-sampling procedure is run on
   the raw pools (Pool A: 按大类归类; Pool B: 成像拆分单谱) to select the 300
   spectra and write the manifest.

The manifest contains no spectral intensities, only identifiers and relative paths.
"""
import argparse
import csv
import glob
import os
import re
import sys

import numpy as np

# Allow running as a script from the repository root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.config import (  # noqa: E402
    DATA_ROOT, EN, EN_TO_RAW, EXTRA_MAP, LEGACY_MANIFEST, MANIFEST,
    MANIFEST_FIELDS, N_PER_CLASS, SEED,
)


def _sample_key(fname):
    """Infer the sample prefix from a raw spectrum file name."""
    s = os.path.splitext(fname)[0]
    pat = re.compile(r"(-单光谱\d+|-光谱\d+|-\d+|_Spectrum\d+|-Spectrum\d+|Spectrum\d+|-单光谱|_光谱)+$")
    prev = None
    while prev != s:
        prev = s
        s = pat.sub("", s)
    return s


def balanced_sampling_order(data_root, seed=SEED, per_class=N_PER_CLASS):
    """Reproduce the original balanced sampling order from the raw pools.

    Returns a list of (raw_class_folder, file_name, source, acquisition_unit_id).
    """
    root = os.path.join(data_root, "按大类归类")
    new_dir = os.path.join(data_root, "成像拆分单谱")
    if not os.path.isdir(root):
        raise FileNotFoundError(f"Raw Pool A directory not found: {root}")
    cats_pool = [c for c in sorted(os.listdir(root))
                 if os.path.isdir(os.path.join(root, c))]
    A = {c: sorted(glob.glob(os.path.join(root, c, "*.txt"))) for c in cats_pool}
    B = {c: {} for c in cats_pool}
    if os.path.isdir(new_dir):
        for sample in sorted(os.listdir(new_dir)):
            d = os.path.join(new_dir, sample)
            if not os.path.isdir(d):
                continue
            cat = EXTRA_MAP.get(sample)
            if cat in B:
                fs = sorted(glob.glob(os.path.join(d, "*.txt")))
                if fs:
                    B[cat][sample] = fs

    rng = np.random.default_rng(seed)
    order = []
    for cat in cats_pool:
        afiles = A[cat]
        picked = []
        if len(afiles) >= per_class:
            for fp in rng.choice(afiles, per_class, replace=False):
                picked.append((fp, f"A:{_sample_key(os.path.basename(fp))}"))
        else:
            for fp in afiles:
                picked.append((fp, f"A:{_sample_key(os.path.basename(fp))}"))
            need = per_class - len(afiles)
            imgs = list(B[cat].keys())
            if need > 0 and imgs:
                base, rem = divmod(need, len(imgs))
                for i, img in enumerate(imgs):
                    k = base + (1 if i < rem else 0)
                    files = B[cat][img]
                    if k <= 0 or not files:
                        continue
                    for fp in rng.choice(files, min(k, len(files)), replace=False):
                        picked.append((fp, f"B:{img}"))
        for fp, acq in picked:
            fname = os.path.basename(fp)
            source = "A" if acq.startswith("A:") else "B"
            order.append((cat, fname, source, acq))
    return order


def _parse_legacy_bool(value):
    s = str(value).strip()
    if s.startswith("是"):
        return True
    if s.startswith("否"):
        return False
    raise ValueError(f"Cannot parse legacy baseline flag: {value!r}")


def manifest_from_legacy(legacy_path, data_root=None, seed=SEED):
    """Convert the legacy analysis-set CSV into standard manifest rows."""
    with open(legacy_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        legacy = list(reader)

    rows_by_key = {}
    for i, r in enumerate(legacy, start=2):
        raw_class = (r.get("类别") or "").strip()
        rel = (r.get("归档路径(校正后)") or "").strip().replace("\\", "/")
        fname = rel.split("/")[-1]
        if raw_class not in EN:
            raise ValueError(f"Legacy manifest line {i}: unknown class {raw_class!r}")
        if not fname:
            raise ValueError(f"Legacy manifest line {i}: empty relative path")
        source_raw = (r.get("来源池") or "").strip()
        source = "A" if source_raw.startswith("A") else "B" if source_raw.startswith("B") else ""
        if not source:
            raise ValueError(f"Legacy manifest line {i}: unknown source pool {source_raw!r}")
        acq = (r.get("采集单元") or "").strip()
        corr = _parse_legacy_bool(r.get("基线校正") or "")
        if source == "A" and corr:
            raise ValueError(f"Legacy manifest line {i}: Pool A marked as baseline-corrected")
        if source == "B" and not corr:
            raise ValueError(f"Legacy manifest line {i}: Pool B not marked as baseline-corrected")
        class_en = EN[raw_class]
        rows_by_key[(raw_class, fname)] = {
            "spectrum_id": f"{class_en}/{os.path.splitext(fname)[0]}",
            "class_label": class_en,
            "acquisition_unit_id": acq,
            "data_source": source,
            "relative_path": rel,
            "baseline_corrected": corr,
        }

    # Preserve original paper order when the raw pools are available.
    order = None
    if data_root and os.path.isdir(os.path.join(data_root, "按大类归类")):
        sampled = balanced_sampling_order(data_root, seed=seed)
        sampled_keys = [(c, f) for c, f, _, _ in sampled]
        if set(sampled_keys) == set(rows_by_key):
            order = sampled_keys
        else:
            only_legacy = sorted(set(rows_by_key) - set(sampled_keys))[:5]
            only_sampled = sorted(set(sampled_keys) - set(rows_by_key))[:5]
            raise ValueError(
                "Legacy manifest and raw-pool sampling disagree; refusing to guess. "
                f"Only in legacy: {only_legacy}; only in sampled: {only_sampled}"
            )
    else:
        print("WARNING: raw pools not found; preserving legacy manifest row order.", file=sys.stderr)
        order = list(rows_by_key.keys())

    rows = [rows_by_key[k] for k in order]
    return rows


def manifest_from_pools(data_root, seed=SEED):
    """Build manifest rows from balanced sampling of the raw pools."""
    order = balanced_sampling_order(data_root, seed=seed)
    rows = []
    for raw_class, fname, source, acq in order:
        class_en = EN[raw_class]
        rel = f"{raw_class}/{fname}"
        rows.append({
            "spectrum_id": f"{class_en}/{os.path.splitext(fname)[0]}",
            "class_label": class_en,
            "acquisition_unit_id": acq,
            "data_source": source,
            "relative_path": rel,
            "baseline_corrected": source == "B",
        })
    return rows


def write_manifest(rows, out_path):
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: ("true" if r[k] is True else "false" if r[k] is False else r[k])
                             for k in MANIFEST_FIELDS})


def prepare_manifest(data_root=DATA_ROOT, legacy_path=None, out_path=None, seed=SEED):
    """Create manifest.csv and return the rows."""
    legacy_path = legacy_path or os.path.join(data_root, "当前分析集_300条光谱_清单_基线校正.csv")
    out_path = out_path or os.environ.get("EXO_MANIFEST", os.path.join(data_root, "manifest.csv"))
    if os.path.isfile(legacy_path):
        rows = manifest_from_legacy(legacy_path, data_root=data_root, seed=seed)
        print(f"Manifest built from legacy analysis-set CSV: {legacy_path}")
    else:
        rows = manifest_from_pools(data_root, seed=seed)
        print(f"Manifest built from raw-pool balanced sampling: {data_root}")
    write_manifest(rows, out_path)
    n_corr = sum(bool(r["baseline_corrected"]) for r in rows)
    print(f"Wrote {len(rows)} rows ({n_corr} baseline-corrected) -> {out_path}")
    return rows


def main():
    parser = argparse.ArgumentParser(description="Create fixed manifest.csv for the analysis.")
    parser.add_argument("--data-root", default=DATA_ROOT, help="Data root (default: EXO_DATA_ROOT or ./data)")
    parser.add_argument("--legacy", default=None, help="Legacy analysis-set CSV path")
    parser.add_argument("--out", default=None, help="Output manifest.csv path")
    parser.add_argument("--seed", type=int, default=SEED, help="Random seed for raw-pool sampling order")
    args = parser.parse_args()
    prepare_manifest(data_root=args.data_root, legacy_path=args.legacy, out_path=args.out, seed=args.seed)


if __name__ == "__main__":
    main()
