# -*- coding: utf-8 -*-
"""Evaluation helpers with explicit handling of empty subsets and baselines."""
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score


def safe_accuracy(y_true, y_pred):
    """Accuracy, or None when the subset is empty."""
    if len(y_true) == 0:
        return None
    return float(accuracy_score(y_true, y_pred))


def safe_balanced_accuracy(y_true, y_pred):
    """Balanced accuracy, or None when the subset is empty."""
    if len(y_true) == 0:
        return None
    return float(balanced_accuracy_score(y_true, y_pred))


def pct(value, digits=1):
    """Format a fraction as a percentage string, handling None/NaN."""
    if value is None or not np.isfinite(value):
        return "n/a"
    return f"{value * 100:.{digits}f}%"


def binary_baselines(y_binary):
    """Baselines for one-vs-rest binary classification."""
    y = np.asarray(y_binary).astype(int)
    n = len(y)
    n_pos = int(y.sum())
    n_neg = n - n_pos
    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "prevalence": n_pos / n if n else float("nan"),
        "majority_accuracy": max(n_pos, n_neg) / n if n else float("nan"),
        "balanced_chance": 0.5,
    }
