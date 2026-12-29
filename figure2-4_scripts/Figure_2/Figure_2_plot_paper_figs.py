# -*- coding: utf-8 -*-
"""Core paper figures in English publication style:
  Fig1_workflow      Workflow / graphical abstract
  Fig2_mean_spectra  Mean spectra of all classes + collagen-rich fingerprint region
  Fig3_pca           Descriptive PCA score plot and explained variance
  Fig5_misclass      Misclassification focus (Cartilage subgroup accuracy and difference spectra)
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from collections import defaultdict
import joblib
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from src.config import CLASS_ORDER, EN, FIG_DIR, MODEL_DIR, SEED  # noqa: E402
from src.data_loader import load_spectra  # noqa: E402
from src.labels import decode_labels, encode_labels  # noqa: E402
from src.models import PLSDA  # noqa: E402,F401 (required so joblib can deserialize the bundle)
from src.preprocessing import ch_normalize  # noqa: E402

plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "axes.labelsize": 9,
    "axes.titlesize": 10, "legend.fontsize": 8, "xtick.labelsize": 8,
    "ytick.labelsize": 8, "axes.linewidth": 0.8,
})
if not any("Arial" == f.name for f in font_manager.fontManager.ttflist):
    plt.rcParams["font.family"] = "sans-serif"

OUT = FIG_DIR
os.makedirs(OUT, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

X, y, names, groups, wn, wn_full, rows = load_spectra()
Xp = ch_normalize(X, wn)
cats = [c for c in CLASS_ORDER if c in set(y)]
K = len(cats)
cmap = plt.get_cmap("tab10")
colors = {c: cmap(i) for i, c in enumerate(cats)}


def off(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


# ============ Fig 1: workflow / graphical abstract ============
fig, ax = plt.subplots(figsize=(7.2, 2.3))
ax.axis("off")
steps = [f"Raman spectra\n({K} tissue/cell types)", "Preprocessing\n(C-H peak normalization)",
         "Dimensionality\n(PCA)", "Classifier\n(SVM-PCA / \none-vs-rest PLS-DA)", "Source\nidentification"]
pos = np.linspace(0.08, 0.92, len(steps))
for i, s in enumerate(steps):
    ax.add_patch(plt.Rectangle((pos[i] - 0.075, 0.28), 0.15, 0.42, ec="black", fc="#eef3f8", lw=1))
    ax.text(pos[i], 0.49, s, ha="center", va="center", fontsize=8)
    if i < len(steps) - 1:
        ax.annotate("", xy=(pos[i + 1] - 0.085, 0.49), xytext=(pos[i] + 0.085, 0.49),
                    arrowprops=dict(arrowstyle="->", lw=1.3))
ax.text(0.5, 0.93, "Graphical Abstract: Raman spectroscopy-based tissue/cell-of-origin classification",
        ha="center", fontsize=9, style="italic")
fig.savefig(os.path.join(OUT, "Fig1_workflow.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(OUT, "Fig1_workflow.pdf"), bbox_inches="tight")
plt.close(fig)

# ============ Fig 2: mean spectra ============
fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.2, 3.1))
for c in cats:
    p = Xp[y == c].mean(0)
    s = Xp[y == c].std(0)
    axa.plot(wn, p, lw=1.2, color=colors[c], label=EN[c])
    axa.fill_between(wn, p - s, p + s, color=colors[c], alpha=0.07)
axa.set_xlim(400, 3000)
axa.set_xlabel("Raman shift (cm$^{-1}$)")
axa.set_ylabel("C-H peak-normalized intensity")
axa.set_title(f"(a) Mean spectra of {K} classes")
off(axa)
axa.legend(fontsize=6.5, ncol=2, loc="upper right", frameon=False)
for c in ["Cartilage", "Fibroblast"]:
    axb.plot(wn, Xp[y == c].mean(0), lw=1.4, color=colors[c], label=EN[c])
axb.set_xlim(800, 1800)
axb.set_xlabel("Raman shift (cm$^{-1}$)")
axb.set_ylabel("C-H peak-normalized intensity")
axb.set_title("(b) Collagen-rich classes (fingerprint region)")
off(axb)
for x, t in [(1240, "Amide III"), (1450, "CH$_2$/CH$_3$"), (1650, "Amide I")]:
    axb.axvline(x, ls="--", lw=0.6, color="gray")
    axb.text(x, axb.get_ylim()[1] * 0.96, t, fontsize=6.5, ha="center", color="gray")
axb.legend(fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "Fig2_mean_spectra.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(OUT, "Fig2_mean_spectra.pdf"), bbox_inches="tight")
plt.close(fig)

# ============ Fig 3: PCA (descriptive) ============
Xs = StandardScaler().fit_transform(Xp)
pca = PCA(n_components=15, random_state=SEED).fit(Xs)
T = pca.transform(Xs)
fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.2, 3.1))
for c in cats:
    m = (y == c)
    axa.scatter(T[m, 0], T[m, 1], s=14, color=colors[c], label=EN[c], alpha=0.75, edgecolors="none")
axa.set_xlabel("PC1")
axa.set_ylabel("PC2")
axa.set_title("(a) PC1-PC2 score plot")
off(axa)
# Descriptive annotation only: the spectrum with the largest PC1 score is not
# classified as a statistical outlier without a formal outlier criterion.
i_max = int(np.argmax(T[:, 0]))
axa.annotate("PC1 maximum", (T[i_max, 0], T[i_max, 1]), textcoords="offset points",
             xytext=(-32, 8), fontsize=7, color="gray",
             arrowprops=dict(arrowstyle="-", lw=0.6, color="gray"))
axa.legend(fontsize=6.5, ncol=2, frameon=False)
evr = pca.explained_variance_ratio_
axb.bar(range(1, 16), evr * 100, color="#5b7fa6", width=0.7)
axb2 = axb.twinx()
axb2.plot(range(1, 16), np.cumsum(evr) * 100, "--k", lw=1)
axb.set_xlabel("Principal component")
axb.set_ylabel("Explained variance (%)")
axb2.set_ylabel("Cumulative (%)")
axb.set_title("(b) Explained variance")
off(axb)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "Fig3_pca.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(OUT, "Fig3_pca.pdf"), bbox_inches="tight")
plt.close(fig)

# ============ Fig 5: misclassification focus (cartilage) ============
bundle = joblib.load(os.path.join(MODEL_DIR, "raman_classifier.joblib"))
final = bundle["model"]
skf = StratifiedKFold(10, shuffle=True, random_state=SEED)
oof = decode_labels(cross_val_predict(final, Xp, encode_labels(y), cv=skf))
import re as _re


def sample_prefix(name):
    """Recover the sample prefix from the file name by stripping the trailing single-spectrum suffix"""
    s = _re.sub(r"^[AB]:", "", name.strip())
    s = _re.sub(r"[-_](单光谱|光谱|Spectrum|spectrum)\s*\d+.*$", "", s)
    s = _re.sub(r"\.(txt|csv)$", "", s, flags=_re.I)
    return s.strip()


src = defaultdict(lambda: [0, 0])
for g, true, pred in zip(groups, y, oof):
    if true == "Cartilage":
        s = sample_prefix(g.split("|")[-1])
        src[s][1] += 1
        src[s][0] += (pred == true)
with open(os.path.join(MODEL_DIR, "_cartilage_source_acc.txt"), "w", encoding="utf-8") as f:
    for k, v in sorted(src.items(), key=lambda kv: -kv[1][0] / kv[1][1]):
        f.write("%s\t%d/%d\t%.0f%%\n" % (k, v[0], v[1], v[0] / v[1] * 100))
order = sorted(src, key=lambda k: -src[k][0] / src[k][1])
acc = [src[s][0] / src[s][1] * 100 for s in order]
fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.2, 3.1))
prof = {c: Xp[y == c].mean(0) for c in cats}
axa.plot(wn, prof["Cartilage"] - prof["Fibroblast"], lw=1.4, color=colors["Cartilage"],
         label="Cartilage − Fibroblast")
rest = np.mean([prof[c] for c in cats if c != "Cartilage"], axis=0)
axa.plot(wn, prof["Cartilage"] - rest, lw=1.2, ls="--", color="#7f8c8d",
         label="Cartilage − rest (mean)")
axa.axhline(0, color="k", lw=0.6)
axa.set_xlim(800, 1800)
axa.set_xlabel("Raman shift (cm$^{-1}$)")
axa.set_ylabel("Intensity difference")
axa.set_title("(a) Difference spectra (fingerprint)")
off(axa)
axa.legend(fontsize=7.5, frameon=False)
axb.bar(range(len(order)), acc, color="#c0392b", width=0.6)
axb.set_xticks(range(len(order)))
axb.set_xticklabels([str(i + 1) for i in range(len(order))], fontsize=9)
axb.set_xlabel("Subgroup index (ranked by accuracy, n = %d)" % len(order), fontsize=8)
axb.set_ylabel("OOF accuracy (%)")
axb.set_ylim(0, 108)
axb.set_title("(b) Subgroup accuracy within cartilage")
off(axb)
for i, a in enumerate(acc):
    axb.text(i, a + 2, f"{a:.0f}", ha="center", fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "Fig5_misclass.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(OUT, "Fig5_misclass.pdf"), bbox_inches="tight")
plt.close(fig)

print("Saved to:", OUT)
for f in sorted(os.listdir(OUT)):
    print("  ", f)
