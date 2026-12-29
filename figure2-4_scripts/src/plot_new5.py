# -*- coding: utf-8 -*-
"""Additional paper figures (English publication style, 300 dpi PNG + vector PDF):
  Fig7  Per-class precision / recall / F1-score comparison
  Fig8  Precision-recall curves of the one-vs-rest classifiers (with AP; PLS-DA scores)
  Fig9  Distribution of key Raman bands across the classes
  Fig10 Spectral similarity heatmap of the class mean spectra (hierarchical clustering)
  Fig11 Performance stability under repeated stratified CV
Outputs are written to output/figures.

Shared implementation used by Figure_2/Figure_2_plot_new5.py and
Figure_3/Figure_3_plot_new5.py (the two entry scripts were identical duplicates).
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import seaborn as sns
import pandas as pd
from sklearn.metrics import (classification_report, precision_recall_curve,
                             average_precision_score, accuracy_score, f1_score,
                             balanced_accuracy_score)
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, cross_val_predict
from sklearn.base import clone
import joblib

from .config import CLASS_ORDER, EN, FIG_DIR, MODEL_DIR, SEED
from .data_loader import load_spectra
from .labels import decode_labels, encode_labels
from .models import PLSDA, normalize_binary_models  # noqa: F401 (PLSDA required for joblib loading)
from .preprocessing import ch_normalize


def _setup_style():
    plt.rcParams.update({
        "font.family": "Arial", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
        "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.8,
    })
    if not any("Arial" == f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = "sans-serif"


def main():
    _setup_style()
    OUT = FIG_DIR
    os.makedirs(OUT, exist_ok=True)

    def save(fig, name):
        fig.savefig(os.path.join(OUT, name + ".png"), dpi=300, bbox_inches="tight")
        fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight")
        plt.close(fig)
        print("  saved", name)

    X, y, names, groups, wn, wn_full, rows = load_spectra()
    Xp = ch_normalize(X, wn)
    cats = [c for c in CLASS_ORDER if c in set(y)]
    K = len(cats)
    n = len(y)
    cmap = plt.get_cmap("tab10")
    bundle = joblib.load(os.path.join(MODEL_DIR, "raman_classifier.joblib"))
    final = bundle["model"]
    binary = normalize_binary_models(bundle, EN)

    # ================= Fig 7: per-class metrics =================
    yc = encode_labels(y)
    oof = decode_labels(cross_val_predict(
        final, Xp, yc, cv=StratifiedKFold(10, shuffle=True, random_state=SEED)))
    rep = classification_report(y, oof, labels=cats, output_dict=True, zero_division=0)
    prec = np.array([rep[str(c)]["precision"] for c in cats])
    rec = np.array([rep[str(c)]["recall"] for c in cats])
    f1 = np.array([rep[str(c)]["f1-score"] for c in cats])
    fig, ax = plt.subplots(figsize=(7.4, 3.5))
    xp = np.arange(K)
    w = 0.26
    ax.bar(xp - w, prec, w, label="Precision", color="#5b7fa6")
    ax.bar(xp, rec, w, label="Recall", color="#e6a23c")
    ax.bar(xp + w, f1, w, label="F1-score", color="#c0392b")
    ax.set_xticks(xp)
    ax.set_xticklabels([EN[c] for c in cats], rotation=30, ha="right")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.20)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.14))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for i in range(K):
        ax.text(xp[i] + w, f1[i] + 0.02, f"{f1[i]:.2f}", ha="center", fontsize=6.8)
    ax.set_title("Per-class precision, recall and F1-score (10-fold OOF)", pad=20)
    fig.tight_layout()
    save(fig, "Fig7_class_metrics")

    # ================= Fig 8: PR curves =================
    # PLS-DA scores (softmax-transformed PLS regression outputs) are ranking scores,
    # not calibrated probabilities; AP/PR only use their ranking.
    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    base = np.mean([(y == c).sum() for c in cats]) / n
    ap_list = {}
    for i, c in enumerate(cats):
        yb = (y == c).astype(int)
        P = np.zeros(n)
        for tr, te in StratifiedKFold(10, shuffle=True, random_state=SEED).split(Xp, yb):
            m = clone(binary[c])
            m.fit(Xp[tr], yb[tr])
            P[te] = m.predict_proba(Xp[te])[:, 1]
        pr, rc_ = precision_recall_curve(yb, P)[:2]
        ap = average_precision_score(yb, P)
        ap_list[c] = ap
        ax.plot(rc_, pr, lw=1.6, color=cmap(i), label=f"{EN[c]} (AP={ap:.2f})")
    ax.axhline(base, ls="--", lw=1, color="gray")
    ax.text(0.99, base + 0.02, f"prevalence = {base:.2f}", ha="right", fontsize=7, color="gray")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title(f"Precision-recall curves of {K} one-vs-rest classifiers (OOF; PLS-DA scores)")
    fig.tight_layout()
    save(fig, "Fig8_pr_curves")

    # ================= Fig 9: key band distributions =================
    bands = [(985, 1015, "Phe (~1000)"), (1230, 1290, "Amide III (~1240)"),
             (1430, 1470, "CH$_2$/CH$_3$ (~1450)"), (1640, 1680, "Amide I (~1650)"),
             (2850, 3000, "C-H (~2900)")]
    fig = plt.figure(figsize=(11, 6))
    gs = fig.add_gridspec(2, 6, hspace=0.45, wspace=0.35)
    axes = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[0, 4:6]),
            fig.add_subplot(gs[1, 1:3]), fig.add_subplot(gs[1, 3:5])]
    rng = np.random.default_rng(SEED)
    for k, (lo, hi, lab) in enumerate(bands):
        ax = axes[k]
        m = (wn >= lo) & (wn <= hi)
        data = [Xp[y == c][:, m].mean(axis=1) for c in cats]
        ax.boxplot(data, patch_artist=True, showfliers=False, widths=0.62,
                   boxprops=dict(facecolor="#cfe0f4", edgecolor="#37474f", linewidth=0.8),
                   medianprops=dict(color="black", linewidth=1.2))
        for j, d in enumerate(data):
            ax.scatter(rng.normal(j + 1, 0.05, len(d)), d, s=5, color="#c0392b",
                       alpha=0.45, zorder=3, edgecolors="none")
        ax.set_xticks(range(1, K + 1))
        ax.set_xticklabels([EN[c] for c in cats], rotation=45, ha="right", fontsize=7)
        ax.set_ylabel("C-H peak-normalized intensity")
        ax.set_title(lab, fontsize=9)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle(f"Distribution of key Raman bands across the {K} classes", fontsize=11, y=0.98)
    save(fig, "Fig9_band_distribution")

    # ================= Fig 10: spectral similarity heatmap =================
    profiles = np.array([Xp[y == c].mean(0) for c in cats])
    corr = np.corrcoef(profiles)
    df = pd.DataFrame(corr, index=[EN[c] for c in cats], columns=[EN[c] for c in cats])
    g = sns.clustermap(df, cmap="RdBu_r", vmin=-1, vmax=1, annot=True, fmt=".2f",
                       figsize=(7.2, 6.2), dendrogram_ratio=(0.15, 0.15),
                       cbar_pos=(1.02, 0.4, 0.025, 0.3), annot_kws={"size": 7})
    g.ax_heatmap.set_xlabel("")
    g.ax_heatmap.set_ylabel("")
    g.figure.suptitle("Spectral similarity (Pearson r) of class mean spectra", fontsize=10, y=0.99)
    g.figure.savefig(os.path.join(OUT, "Fig10_similarity_heatmap.png"), dpi=300, bbox_inches="tight")
    g.figure.savefig(os.path.join(OUT, "Fig10_similarity_heatmap.pdf"), bbox_inches="tight")
    plt.close(g.figure)
    print("  saved Fig10_similarity_heatmap")

    # ================= Fig 11: repeated CV stability =================
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=SEED)
    A, F, B = [], [], []
    for tr, te in cv.split(Xp, yc):
        m = clone(final)
        m.fit(Xp[tr], yc[tr])
        p = decode_labels(m.predict(Xp[te]))
        A.append(accuracy_score(y[te], p))
        F.append(f1_score(y[te], p, average="macro"))
        B.append(balanced_accuracy_score(y[te], p))
    data = [np.array(A), np.array(F), np.array(B)]
    labs = ["Accuracy", "Macro-F1", "Balanced accuracy"]
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.boxplot(data, showfliers=False, widths=0.55, patch_artist=True,
               boxprops=dict(facecolor="#cfe0f4", edgecolor="#37474f", linewidth=0.9),
               medianprops=dict(color="black", linewidth=1.3))
    rr = np.random.default_rng(SEED)
    for i, d in enumerate(data):
        ax.scatter(rr.normal(i + 1, 0.045, len(d)), d, s=8, color="#c0392b", alpha=0.5, zorder=3)
        ax.errorbar(i + 1, d.mean(), yerr=d.std(), fmt="D", color="navy", capsize=4, ms=4, zorder=4)
        ax.text(i + 1.22, d.mean(), f"{d.mean()*100:.1f}±{d.std()*100:.1f}", fontsize=7, va="center", color="navy")
    ax.set_xticks(range(1, 4))
    ax.set_xticklabels(labs)
    ax.set_ylabel("Score")
    ax.set_ylim(0.4, 1.02)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("Repeated stratified CV stability (5-fold x 10 repeats)")
    fig.tight_layout()
    save(fig, "Fig11_cv_stability")

    print("\nFig7 metrics:")
    for c in cats:
        print(f"  {EN[c]:<14} P={rep[str(c)]['precision']:.3f} R={rep[str(c)]['recall']:.3f} F1={rep[str(c)]['f1-score']:.3f}")
    print("Fig8 AP:", {EN[c]: round(ap_list[c], 3) for c in cats})
    print("Fig11 mean±SD:", {l: f"{d.mean()*100:.1f}±{d.std()*100:.1f}" for l, d in zip(labs, data)})


if __name__ == "__main__":
    main()
