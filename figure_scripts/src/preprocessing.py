# -*- coding: utf-8 -*-
"""Spectral preprocessing used by the main model and all figure scripts."""
import numpy as np

from .config import CH_LO, CH_HI


def ch_normalize(X, wn):
    """Normalize each spectrum by its maximum intensity in the C-H region (2850-3000 cm-1).

    No baseline subtraction is applied. Raises ValueError on non-finite values or a
    non-positive normalization reference instead of silently falling back.
    """
    X = np.asarray(X, dtype=float)
    wn = np.asarray(wn, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-D, got shape {X.shape}")
    mask = (wn >= CH_LO) & (wn <= CH_HI)
    idx = np.where(mask)[0]
    if idx.size == 0:
        raise ValueError(f"No wavenumber points in the C-H region {CH_LO}-{CH_HI} cm-1")
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains NaN or Inf values")
    out = np.zeros_like(X, dtype=float)
    for i, s in enumerate(X):
        ref = float(np.max(s[idx]))
        if not np.isfinite(ref) or ref <= 0:
            raise ValueError(f"Invalid C-H normalization reference for spectrum index {i}: {ref}")
        out[i] = s / ref
    if not np.all(np.isfinite(out)):
        raise ValueError("Normalized data contain NaN or Inf values")
    return out


def deriv1(X):
    """First derivative along the wavenumber axis."""
    return np.gradient(np.asarray(X, dtype=float), axis=1)
