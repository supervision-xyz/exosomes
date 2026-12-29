# -*- coding: utf-8 -*-
"""Label encoding that preserves the original class ordering for CV splits.

scikit-learn's StratifiedKFold sorts class labels with np.unique. The original
Chinese labels sorted as NK, Fibroblast, Hair follicle, Adipose, Umbilical cord,
Cartilage (the canonical CLASS_ORDER). Sorting the English labels alphabetically
would produce a different class order and therefore different folds, even with
the same sample order and random_state. Encoding labels as integer codes in
CLASS_ORDER keeps the original fold assignment while all outputs remain English.
"""
import numpy as np

from .config import CLASS_ORDER


def encode_labels(y, class_order=CLASS_ORDER):
    """Map class labels to integer codes following ``class_order``."""
    classes = list(class_order)
    y = np.asarray(y)
    unknown = sorted(set(y.tolist()) - set(classes))
    if unknown:
        raise ValueError(f"Unknown class labels for encoding: {unknown}")
    lookup = {c: i for i, c in enumerate(classes)}
    return np.array([lookup[v] for v in y], dtype=int)


def decode_labels(codes, class_order=CLASS_ORDER):
    """Map integer codes back to class labels."""
    classes = np.asarray(list(class_order), dtype=object)
    codes = np.asarray(codes, dtype=int)
    if codes.size and (codes.min() < 0 or codes.max() >= len(classes)):
        raise ValueError("Integer codes out of range for class_order")
    return classes[codes]
