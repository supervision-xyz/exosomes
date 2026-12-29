# -*- coding: utf-8 -*-
"""Shared plotting helpers."""
import numpy as np
from scipy.stats import gaussian_kde


def kde_curve(v, grid, bw_method=0.35):
    """Gaussian KDE evaluated on ``grid`` with guards for degenerate samples.

    Returns zeros when the sample is too small (n < 2), contains non-finite
    values, has zero variance, or when the KDE covariance is singular.
    """
    v = np.asarray(v, dtype=float)
    grid = np.asarray(grid, dtype=float)
    if v.size < 2 or not np.all(np.isfinite(v)) or np.ptp(v) == 0:
        return np.zeros_like(grid)
    try:
        return gaussian_kde(v, bw_method=bw_method)(grid)
    except (np.linalg.LinAlgError, ValueError):
        return np.zeros_like(grid)
