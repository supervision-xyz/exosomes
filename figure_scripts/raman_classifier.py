# -*- coding: utf-8 -*-
"""
Raman spectroscopy broad-class classification model - full training and evaluation script.

Data source: the fixed 300-spectrum manifest (manifest.csv) under EXO_DATA_ROOT.
             See README.md and prepare_manifest.py for the manifest schema.
Outputs:     model file / evaluation figures / per-sample OOF results (./model_output/)
"""
import json
import os
import sys
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, classification_report,
    confusion_matrix,
)
from sklearn.model_selection import (
    GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold, cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC

# Ensure the repository root is importable when this file is executed directly
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from src.config import (  # noqa: E402,F401
    BASE, CH_HI, CH_LO, CLASS_ORDER, DATA_ROOT, EN, FIG5_DIR, FIG_DIR, MANIFEST,
    MODEL_DIR, OUT, RESULT_DIR, SEED, WN_HI, WN_LO,
)
from src.data_loader import load_spectra  # noqa: E402,F401
from src.evaluation import binary_baselines  # noqa: E402
from src.labels import decode_labels, encode_labels  # noqa: E402
from src.models import PLSDA, build_pipelines  # noqa: E402,F401
from src.preprocessing import ch_normalize, deriv1  # noqa: E402,F401


def cv_eval(X, y, pipe, cv):
    # Encode labels in CLASS_ORDER so stratified folds match the original
    # Chinese-label ordering (see src/labels.py).
    yc = encode_labels(y)
    accs, baccs = [], []
    for tr, te in cv.split(X, yc):
        pipe.fit(X[tr], yc[tr])
        p = pipe.predict(X[te])
        accs.append(accuracy_score(yc[te], p))
        baccs.append(balanced_accuracy_score(yc[te], p))
    return float(np.mean(accs)), float(np.std(accs)), float(np.mean(baccs))


def _package_versions():
    versions = {"python": sys.version.split()[0]}
    for name in ("numpy", "scipy", "sklearn", "matplotlib", "pandas", "seaborn", "joblib"):
        try:
            mod = __import__(name)
            versions[name] = getattr(mod, "__version__", "unknown")
        except (ImportError, AttributeError):
            versions[name] = "not installed"
    return versions


def main():
    os.makedirs(OUT, exist_ok=True)
    print("== Loading data ==")
    X, y, names, groups, wn, wn_full, manifest = load_spectra()
    cats = [c for c in CLASS_ORDER if c in set(y)]
    K = len(cats)
    n = len(y)
    print(f"Spectral range {wn.min():.1f}-{wn.max():.1f} cm-1, {len(wn)} points")
    print("Samples", X.shape, "Classes", cats)
    for c in cats:
        print(f"   {c}: {(y == c).sum()}")
    print(f"Number of source sample groups: {len(set(groups))}")

    # Preprocessing: no baseline subtraction; normalize by the C-H peak intensity.
    Xp = ch_normalize(X, wn)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=6, random_state=SEED)

    print("\n== A. Feature-variant comparison (SVM-PCA20, random CV) ==")
    feat_rows = []
    for fname, Xf in [("CH-normalized", Xp), ("CH-normalized + 1st derivative", deriv1(Xp))]:
        pipe = build_pipelines(SEED)["SVM-PCA20"]
        a, s, b = cv_eval(Xf, y, pipe, cv)
        feat_rows.append((fname, a, s, b))
        print(f"   {fname:<32} {a*100:.1f}%±{s*100:.1f}  bal={b*100:.1f}%")

    print("\n== B. Model/feature combination comparison (5-fold x 6 repeats) ==")
    results = []
    for mname, pipe in build_pipelines(SEED).items():
        a, s, b = cv_eval(Xp, y, pipe, cv)
        results.append((mname, a, s, b))
        print(f"   {mname:<24} {a*100:.1f}%±{s*100:.1f}  bal={b*100:.1f}%")
    results.sort(key=lambda r: -r[1])
    best_name = results[0][0]
    print("   Best:", best_name, f"{results[0][1]*100:.1f}%")

    print("\n== C. Nested cross-validation (supplementary performance estimate) ==")
    inner = StratifiedKFold(5, shuffle=True, random_state=SEED)
    grid = {"p__n_components": [10, 15, 20, 30],
            "m__C": [10, 100], "m__gamma": ["scale", 0.03]}
    npipe = Pipeline([
        ("p", PCA(random_state=SEED)),
        ("s", StandardScaler()),
        ("m", SVC(kernel="rbf", probability=True, random_state=SEED)),
    ])
    outer = StratifiedKFold(10, shuffle=True, random_state=SEED + 1)
    oof_nested = np.empty(len(y), dtype=object)
    accs = []
    t0 = time.time()
    for tr, te in outer.split(Xp, y):
        gs = GridSearchCV(npipe, grid, cv=inner, scoring="accuracy", n_jobs=-1)
        gs.fit(Xp[tr], y[tr])
        p = gs.predict(Xp[te])
        oof_nested[te] = p
        accs.append(accuracy_score(y[te], p))
    nested_cv_acc = float(np.mean(accs))
    print(f"   Nested CV (10-fold, inner tuning) accuracy = {nested_cv_acc*100:.1f}%  "
          f"(elapsed {time.time()-t0:.0f}s)")

    print("\n== D. Final model training (full data) ==")
    final_name = results[0][0]
    print(f"   Selected main model: {final_name} (random CV {results[0][1]*100:.1f}%)")
    final = build_pipelines(SEED)[final_name]
    final.fit(Xp, y)

    # ---- One-vs-rest binary classifiers (PLS-DA, each spectrum independent) ----
    print("\n== D2. One-vs-rest binary classifiers (PLS-DA, each spectrum independent, random 5-fold CV) ==")
    binary = {}
    binary_perf = []
    failures = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for c in cats:
        yb = (y == c).astype(int)
        best_k, best_a = 2, -1
        for k in [2, 3, 5, 8, 10, 12]:
            accs_k = []
            for fold, (tr, te) in enumerate(skf.split(Xp, yb), start=1):
                try:
                    m = PLSDA(k)
                    m.fit(Xp[tr], yb[tr])
                    p = m.predict(Xp[te])
                    accs_k.append(accuracy_score(yb[te], p))
                except (ValueError, np.linalg.LinAlgError) as exc:
                    failures.append((c, k, fold, f"{type(exc).__name__}: {exc}"))
            if accs_k and np.mean(accs_k) > best_a:
                best_a, best_k = float(np.mean(accs_k)), k
        accs, baccs = [], []
        for fold, (tr, te) in enumerate(skf.split(Xp, yb), start=1):
            try:
                m = PLSDA(best_k)
                m.fit(Xp[tr], yb[tr])
                p = m.predict(Xp[te])
                accs.append(accuracy_score(yb[te], p))
                baccs.append(balanced_accuracy_score(yb[te], p))
            except (ValueError, np.linalg.LinAlgError) as exc:
                failures.append((c, best_k, fold, f"{type(exc).__name__}: {exc}"))
        if not accs:
            binary_perf.append((c, best_k, float("nan"), float("nan"), int((y == c).sum())))
            print(f"   {c:<14} insufficient successful folds, skipping")
            continue
        pipe_b = PLSDA(best_k)
        pipe_b.fit(Xp, yb)
        binary[c] = pipe_b
        binary_perf.append((c, best_k, float(np.mean(accs)), float(np.mean(baccs)), int((y == c).sum())))
        print(f"   {c:<14} k={best_k} random-CV accuracy={np.mean(accs)*100:5.1f}%  "
              f"balanced={np.mean(baccs)*100:5.1f}%  n={(y == c).sum()}")
    if failures:
        print(f"   {len(failures)} fold-level failures recorded:")
        for c, k, fold, msg in failures[:10]:
            print(f"     {c} k={k} fold={fold}: {msg}")

    print("\n== E. OOF predictions (10-fold) ==")
    yc = encode_labels(y)
    oof_codes = cross_val_predict(final, Xp, yc,
                                  cv=StratifiedKFold(10, shuffle=True, random_state=SEED))
    oof = decode_labels(oof_codes)
    print(classification_report(y, oof, labels=cats, target_names=cats, digits=3))
    cm = confusion_matrix(y, oof, labels=cats)
    np.save(os.path.join(OUT, "confusion_matrix.npy"), cm)
    with open(os.path.join(OUT, "oof_predictions.tsv"), "w", encoding="utf-8") as f:
        f.write("file\ttrue_class\tpred_class\tcorrect\n")
        for name, t, p in zip(names, y, oof):
            f.write(f"{name}\t{t}\t{p}\t{t == p}\n")
    print("   OOF accuracy = %.1f%%  balanced accuracy = %.1f%%" %
          (accuracy_score(y, oof) * 100, balanced_accuracy_score(y, oof) * 100))

    # Class centroids
    cents = np.array([Xp[y == c].mean(axis=0) for c in cats])
    np.save(os.path.join(OUT, "class_centroids.npy"), cents)
    np.save(os.path.join(OUT, "wavenumbers.npy"), wn)

    # ---- Figures ----
    print("\n== F. Figures ==")
    fig, ax = plt.subplots(figsize=(6.5, 5.6))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats, rotation=30, ha="right")
    ax.set_yticks(range(len(cats)))
    ax.set_yticklabels(cats)
    for i in range(len(cats)):
        for j in range(len(cats)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() * 0.55 else "black", fontsize=11)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(f"Confusion matrix (10-fold OOF, accuracy {accuracy_score(y, oof)*100:.1f}%)")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "confusion_matrix.png"), dpi=200)
    plt.close(fig)

    # PCA scatter plot (descriptive)
    pca = PCA(n_components=2, random_state=SEED).fit(Xp)
    Z = pca.transform(Xp)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(cats)))
    for i, c in enumerate(cats):
        m = y == c
        ax.scatter(Z[m, 0], Z[m, 1], s=45, alpha=0.75, label=c,
                   color=colors[i], edgecolors="k", linewidths=0.4)
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_title("PCA score space (baseline-corrected + C-H peak-normalized)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "PCA_scatter.png"), dpi=200)
    plt.close(fig)

    # Class mean spectra
    ncol = 2
    nrow = int(np.ceil(len(cats) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(14, 4.2 * nrow), sharex=True)
    axes = np.atleast_2d(axes).ravel()
    for i, c in enumerate(cats):
        m = y == c
        sub = Xp[m]
        mu = sub.mean(axis=0)
        sd = sub.std(axis=0)
        ax = axes[i]
        ax.plot(wn, mu, color=colors[i], lw=1.2)
        ax.fill_between(wn, mu - sd, mu + sd, color=colors[i], alpha=0.25)
        ax.set_title(f"{c} (n={m.sum()})", fontsize=12)
        ax.grid(alpha=0.3)
        ax.set_ylabel("C-H peak-normalized intensity")
        if i >= len(cats) - 2:
            ax.set_xlabel("Raman shift (cm-1)")
    for j in range(len(cats), len(axes)):
        axes[j].axis("off")
    fig.suptitle("Mean ± SD spectra of each broad spectral class", fontsize=15)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "class_mean_spectra.png"), dpi=200)
    plt.close(fig)

    # CV accuracy comparison
    fig, ax = plt.subplots(figsize=(10, 5))
    labels = [r[0] for r in results][::-1]
    vals = [r[1] * 100 for r in results][::-1]
    errs = [r[2] * 100 for r in results][::-1]
    ax.barh(labels, vals, xerr=errs, color="steelblue", alpha=0.85, capsize=4)
    ax.set_xlabel("Cross-validation accuracy (%)")
    ax.set_title("Classification performance of model/feature combinations (5-fold x 6 repeats)")
    ax.set_xlim(0, 100)
    ax.grid(alpha=0.3, axis="x")
    for i, v in enumerate(vals):
        ax.text(v + 1, i, f"{v:.1f}%", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "model_performance_comparison.png"), dpi=200)
    plt.close(fig)

    # ---- Save model ----
    bundle = {
        "model": final,
        "wavenumbers": wn,
        "wavenumbers_full": wn_full,
        "classes": np.array(cats),
        "class_order": list(cats),
        "preprocess": f"crop {WN_LO:.0f}-{WN_HI:.0f} cm-1 -> normalize by C-H peak (~2900) intensity (no baseline subtraction)",
        "wn_range": (WN_LO, WN_HI),
        "ch_range": (CH_LO, CH_HI),
        "accuracy_cv": results[0][1],
        "accuracy_oof": accuracy_score(y, oof),
        "binary_models": binary,
    }
    joblib.dump(bundle, os.path.join(OUT, "raman_classifier.joblib"))

    # Binary-classifier performance figure
    fig, ax = plt.subplots(figsize=(9, 5))
    names_b = [r[0] for r in binary_perf][::-1]
    v1 = [r[2] * 100 for r in binary_perf][::-1]
    v2 = [r[3] * 100 for r in binary_perf][::-1]
    ypos = np.arange(len(names_b))
    ax.barh(ypos - 0.2, v1, height=0.38, label="Accuracy", color="steelblue")
    ax.barh(ypos + 0.2, v2, height=0.38, label="Balanced accuracy", color="orange")
    ax.set_yticks(ypos)
    ax.set_yticklabels(names_b)
    ax.axvline(50, color="red", ls="--", lw=1, label="Balanced-accuracy chance (50%)")
    bl = binary_baselines((y == cats[0]).astype(int))
    maj_baseline = 100.0 * bl["majority_accuracy"]
    pr_prevalence = 100.0 * bl["prevalence"]
    ax.axvline(maj_baseline, color="gray", ls=":", lw=1,
               label=f"Majority-class accuracy ({maj_baseline:.1f}%)")
    ax.set_xlabel("Random 5-fold CV score (%)")
    ax.set_xlim(0, 100)
    ax.set_title("One-vs-rest binary discrimination of each broad class "
                 "(PLS-DA, each spectrum independent, random 5-fold CV)")
    ax.legend()
    ax.grid(alpha=0.3, axis="x")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "binary_classifier_performance.png"), dpi=200)
    plt.close(fig)

    with open(os.path.join(OUT, "model_info.json"), "w", encoding="utf-8") as f:
        json.dump({
            "main_model": final_name,
            "binary_classifiers": "PLS-DA (optimal components selected per class); predict_proba returns softmax-transformed PLS classification scores, not calibrated probabilities",
            "spectral_range_cm-1": [WN_LO, WN_HI],
            "n_valid_points": int(len(wn)),
            "random_cv_accuracy": round(results[0][1] * 100, 2),
            "random_cv_sd": round(results[0][2] * 100, 2),
            "random_cv_balanced_accuracy": round(results[0][3] * 100, 2),
            "chance_baseline": round(100 / len(cats), 2),
            "nested_cv_accuracy": round(nested_cv_acc * 100, 2),
            "oof_accuracy": round(accuracy_score(y, oof) * 100, 2),
            "oof_balanced_accuracy": round(balanced_accuracy_score(y, oof) * 100, 2),
            "n_samples": int(len(y)),
            "n_classes": int(len(cats)),
            "n_samples_per_class": {c: int((y == c).sum()) for c in cats},
            "n_source_sample_groups": int(len(set(groups))),
            "features": f"{len(wn)}-dim raw spectrum ({WN_LO:.0f}-{WN_HI:.0f}) -> C-H peak (~2900) normalization (no baseline) -> PCA",
            "binary_performance_random_cv": [
                {"class": r[0], "n_plsda_components": r[1],
                 "accuracy": round(r[2] * 100, 2) if np.isfinite(r[2]) else None,
                 "balanced_accuracy": round(r[3] * 100, 2) if np.isfinite(r[3]) else None,
                 "n": r[4]} for r in binary_perf
            ],
            "binary_baselines": {
                "balanced_accuracy_chance_percent": 50.0,
                "majority_class_accuracy_percent": round(maj_baseline, 2),
                "pr_prevalence_percent": round(pr_prevalence, 2),
            },
            "preprocessing_comparison": [
                {"feature": r[0], "accuracy": round(r[1] * 100, 2),
                 "balanced_accuracy": round(r[3] * 100, 2)} for r in feat_rows
            ],
            "model_comparison_random_cv": [
                {"model": r[0], "accuracy": round(r[1] * 100, 2),
                 "sd": round(r[2] * 100, 2),
                 "balanced_accuracy": round(r[3] * 100, 2)} for r in results
            ],
            "versions": _package_versions(),
        }, f, ensure_ascii=False, indent=2)
    print("\nDone. Output directory:", OUT)


if __name__ == "__main__":
    main()
