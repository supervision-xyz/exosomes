# -*- coding: utf-8 -*-
"""Classifier definitions and candidate pipelines."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .config import SEED


class PLSDA(ClassifierMixin, BaseEstimator):
    """Multiclass PLS-DA (one-hot response + PLS regression + argmax).

    Inherits from scikit-learn's ClassifierMixin and BaseEstimator so that clone,
    get_params/set_params, cross_val_predict and joblib serialization work without
    relying on the class being defined in __main__.

    ``predict_proba`` returns a softmax transform of the PLS classification scores.
    These values are ranking scores, not calibrated probabilities.
    """

    def __init__(self, n_components=2):
        self.n_components = n_components

    def _n_components(self):
        # ``n`` is kept only for loading legacy bundles trained with the old class.
        return int(getattr(self, "n_components", getattr(self, "n", 2)))

    def _classes(self):
        classes = getattr(self, "classes_", None)
        if classes is None:
            classes = getattr(self, "labels_", None)
        return np.asarray(classes)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        if X.ndim != 2:
            raise ValueError(f"X must be 2-D, got shape {X.shape}")
        if X.shape[0] != y.shape[0]:
            raise ValueError("X and y have different numbers of samples")
        classes = np.unique(y)
        if classes.size < 2:
            raise ValueError("PLSDA requires at least two classes")
        self.classes_ = classes
        self.labels_ = classes  # backwards compatibility with legacy bundles
        Y = np.zeros((len(y), max(2, classes.size)), dtype=float)
        for i, c in enumerate(classes):
            Y[y == c, i] = 1.0
        nc = min(self._n_components(), X.shape[0] - 1, X.shape[1])
        if nc < 1:
            raise ValueError("Not enough samples/features for PLSDA")
        self.pls_ = PLSRegression(n_components=nc, scale=False)
        self.pls_.fit(X, Y)
        return self

    def decision_function(self, X):
        if not hasattr(self, "pls_"):
            raise ValueError("PLSDA has not been fitted")
        P = np.asarray(self.pls_.predict(np.asarray(X, dtype=float)))
        if P.ndim == 1:
            P = P.reshape(-1, 1)
        classes = self._classes()
        if classes.size and P.shape[1] > classes.size:
            P = P[:, :classes.size]
        return P

    def predict(self, X):
        classes = self._classes()
        if classes.size == 0:
            raise ValueError("PLSDA has no class labels; fit the model first")
        return classes[np.argmax(self.decision_function(X), axis=1)]

    def predict_proba(self, X):
        P = np.clip(self.decision_function(X), -30, 30)
        e = np.exp(P - P.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)


def build_pipelines(seed=SEED):
    """Return the candidate model/feature pipelines used in the paper."""
    cands = {}
    for nc in [10, 15, 20, 30]:
        cands[f"SVM-PCA{nc}"] = Pipeline([
            ("p", PCA(n_components=nc, random_state=seed)),
            ("s", StandardScaler()),
            ("m", SVC(kernel="rbf", C=100, gamma="scale", probability=True,
                      random_state=seed))])
    cands["SVM-direct(400-3000)"] = Pipeline([
        ("s", StandardScaler()),
        ("m", SVC(kernel="rbf", C=100, gamma="scale", probability=True,
                  random_state=seed))])
    cands["RF-PCA30"] = Pipeline([
        ("p", PCA(n_components=30, random_state=seed)),
        ("m", RandomForestClassifier(n_estimators=1000, random_state=seed, n_jobs=-1))])
    cands["LDA-PCA20"] = Pipeline([
        ("p", PCA(n_components=20, random_state=seed)),
        ("m", LinearDiscriminantAnalysis())])
    cands["LR-PCA20"] = Pipeline([
        ("p", PCA(n_components=20, random_state=seed)),
        ("s", StandardScaler()),
        ("m", LogisticRegression(max_iter=5000, C=1.0, random_state=seed))])
    cands["KNN-PCA30"] = Pipeline([
        ("p", PCA(n_components=30, random_state=seed)),
        ("m", KNeighborsClassifier(n_neighbors=5))])
    cands["PLS-DA"] = PLSDA(n_components=15)
    return cands


def normalize_binary_models(bundle, en_map):
    """Map binary-model keys to English class labels (supports legacy bundles)."""
    models = bundle.get("binary_models", {}) if isinstance(bundle, dict) else {}
    return {en_map.get(k, k): v for k, v in models.items()}
