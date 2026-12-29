# -*- coding: utf-8 -*-
"""One-vs-rest binary classifiers (PLS-DA) plotted after the style of Figure 4:
  Figure4a_positive_score_boxplot: prediction scores of positive samples across the one-vs-rest classifiers (box plots)
  Figure4b_ROC:                    ROC curves of each one-vs-rest classifier
Scores are 10-fold OOF (each spectrum treated as independent) PLS-DA classification scores:
softmax-transformed PLS regression outputs used as ranking scores, not calibrated probabilities.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone
import joblib
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from src.config import CLASS_ORDER, EN, FIG_DIR, MODEL_DIR, SEED  # noqa: E402
from src.data_loader import load_spectra  # noqa: E402
from src.models import PLSDA, normalize_binary_models  # noqa: E402,F401 (PLSDA required for joblib loading)
from src.preprocessing import ch_normalize  # noqa: E402

OUT_PAPER = FIG_DIR
os.makedirs(OUT_PAPER, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "axes.titlesize": 11,
    "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.linewidth": 0.8, "axes.unicode_minus": False,
})
if not any("Arial" == f.name for f in matplotlib.font_manager.fontManager.ttflist):
    plt.rcParams["font.family"] = "sans-serif"

X, y, names, groups, wn, wn_full, rows = load_spectra()
Xp = ch_normalize(X, wn)
cats = [c for c in CLASS_ORDER if c in set(y)]
K = len(cats)
n = len(y)

bundle = joblib.load(os.path.join(MODEL_DIR, "raman_classifier.joblib"))
binary = normalize_binary_models(bundle, EN)

# ---- Compute OOF PLS-DA classification scores (each spectrum predicted out-of-fold) ----
P = np.zeros((n, K))
for j, c in enumerate(cats):
    yb = (y == c).astype(int)
    skf = StratifiedKFold(10, shuffle=True, random_state=SEED)
    for tr, te in skf.split(Xp, yb):
        m = clone(binary[c])
        m.fit(Xp[tr], yb[tr])
        P[te, j] = m.predict_proba(Xp[te])[:, 1]   # Score of the positive class (= this class)
Y = np.array([(y == c).astype(int) for c in cats]).T   # (n, K) true labels

# ================= Figure 4a: box-plot matrix (rows = true/positive class, columns = classifier) =================
rng = np.random.default_rng(SEED)
fig, axes = plt.subplots(K, K, figsize=(11, 11))
for r in range(K):
    for c in range(K):
        ax = axes[r, c]
        d = P[Y[:, r] == 1, c]
        bp = ax.boxplot([d], patch_artist=True, showfliers=False, widths=0.62,
                        boxprops=dict(edgecolor="#37474f", linewidth=1),
                        medianprops=dict(color="black", linewidth=1.4),
                        whiskerprops=dict(color="#607d8b", linewidth=0.9),
                        capprops=dict(color="#607d8b", linewidth=0.9))
        if r == c:
            bp["boxes"][0].set_facecolor("#f2a2ab")     # Diagonal: own classifier, highlighted in red
        else:
            bp["boxes"][0].set_facecolor("#cfe0f4")
        xj = rng.normal(1, 0.055, size=len(d))          # Jittered points show the true sample distribution
        ax.scatter(xj, d, s=7, color="#c0392b" if r == c else "#5b7fa6",
                   alpha=0.55, zorder=3, edgecolors="none")
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks([])
        if c == 0:
            ax.set_yticks([0, 0.5, 1.0])
            ax.tick_params(axis="y", labelsize=8, length=3)
            ax.set_ylabel(EN[cats[r]], rotation=0, labelpad=30, va="center",
                          fontsize=12, fontweight="bold")
        else:
            ax.set_yticks([])
        if r == K - 1:
            ax.set_xlabel(EN[cats[c]], fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
fig.suptitle(f"(a) PLS-DA classification scores of positive samples on {K} one-vs-rest classifiers (OOF)",
             fontsize=14, y=0.995)
fig.supxlabel("Classifier (target class)", fontsize=12, y=0.01)
fig.tight_layout(rect=[0, 0.02, 1, 0.97])
fig.savefig(os.path.join(MODEL_DIR, "Figure4a_positive_score_boxplot.png"), dpi=200)
fig.savefig(os.path.join(OUT_PAPER, "Fig4a_scores.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(OUT_PAPER, "Fig4a_scores.pdf"), bbox_inches="tight")
plt.close(fig)

# ================= Figure 4b: ROC (each one-vs-rest classifier) =================
fig, axb = plt.subplots(figsize=(8, 6.5))
aucs = []
for j, c in enumerate(cats):
    fpr, tpr, _ = roc_curve(Y[:, j], P[:, j])
    a = auc(fpr, tpr)
    aucs.append(a)
    axb.plot(fpr, tpr, lw=1.8, label=f"{EN[c]} ({a:.2f})")
axb.plot([0, 1], [0, 1], "k--", lw=1)
axb.set_xlim(0, 1)
axb.set_ylim(0, 1.02)
axb.set_xlabel("False positive rate")
axb.set_ylabel("True positive rate")
axb.set_title(f"(b) ROC curves of {K} one-vs-rest classifiers (OOF)")
axb.legend(loc="lower right", fontsize=10)
axb.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(MODEL_DIR, "Figure4b_ROC.png"), dpi=200)
fig.savefig(os.path.join(OUT_PAPER, "Fig4b_roc.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(OUT_PAPER, "Fig4b_roc.pdf"), bbox_inches="tight")
plt.close(fig)

print("Per-class OOF AUC:", {EN[str(c)]: round(a, 3) for c, a in zip(cats, aucs)})
print("Saved: Figure4a_positive_score_boxplot.png, Figure4b_ROC.png")
