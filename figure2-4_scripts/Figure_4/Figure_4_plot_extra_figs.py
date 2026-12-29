# -*- coding: utf-8 -*-
"""Supplementary paper figure: PLS-DA VIP contribution plot (English publication style, 300 dpi PNG + vector PDF)
Outputs are written to output/figures."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import joblib
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from src.config import CLASS_ORDER, EN, FIG_DIR, MODEL_DIR  # noqa: E402
from src.data_loader import load_spectra  # noqa: E402
from src.models import PLSDA, normalize_binary_models  # noqa: E402,F401 (PLSDA required for joblib loading)

plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
    "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.8,
})
if not any("Arial" == f.name for f in font_manager.fontManager.ttflist):
    plt.rcParams["font.family"] = "sans-serif"

OUT = FIG_DIR
os.makedirs(OUT, exist_ok=True)

X, y, names, groups, wn, wn_full, rows = load_spectra()
cats = [c for c in CLASS_ORDER if c in set(y)]
K = len(cats)


def vip(pls):
    """Standard VIP: sqrt(p * sum(SS_a (w_aj/||w_a||)^2) / sum(SS_a)), SS_a = sum(t_a^2) * sum(q_a^2)"""
    t = pls.x_scores_
    w = pls.x_weights_
    q = pls.y_loadings_
    p = w.shape[0]
    ss = np.sum(t ** 2, axis=0) * np.sum(q ** 2, axis=0)
    nw = np.linalg.norm(w, axis=0)
    nw[nw == 0] = 1
    return np.sqrt(p * np.sum(ss * (w / nw) ** 2, axis=1) / np.sum(ss))


bundle = joblib.load(os.path.join(MODEL_DIR, "raman_classifier.joblib"))
binary = normalize_binary_models(bundle, EN)
vip_mat = np.array([vip(binary[c].pls_) for c in cats])

cmap = plt.get_cmap("tab10")
fig, (axa, axb) = plt.subplots(2, 1, figsize=(7.2, 5.6), sharex=True,
                               gridspec_kw={"height_ratios": [1.5, 1.0]})
for i, c in enumerate(cats):
    axa.plot(wn, vip_mat[i], lw=1.1, color=cmap(i), label=EN[c], alpha=0.9)
axa.axhline(1.0, ls="--", lw=0.9, color="gray")
axa.set_ylabel("VIP score")
axa.set_title("(a) PLS-DA VIP scores of one-vs-rest classifiers")
axa.legend(ncol=2, fontsize=6.8, frameon=False, loc="upper left")
axa.spines["top"].set_visible(False)
axa.spines["right"].set_visible(False)
for x, t in [(1000, "Phe"), (1240, "Amide III"), (1450, "CH$_2$"), (1650, "Amide I"), (2900, "C-H")]:
    axa.axvline(x, ls=":", lw=0.6, color="lightgray")
    axa.text(x, axa.get_ylim()[1] * 0.99, t, rotation=90, fontsize=6, va="top", ha="right", color="gray")

im = axb.imshow(vip_mat, aspect="auto", cmap="viridis", extent=[wn.min(), wn.max(), K - 0.5, -0.5])
axb.set_yticks(range(K))
axb.set_yticklabels([EN[c] for c in cats], fontsize=7.5)
axb.set_xlabel("Raman shift (cm$^{-1}$)")
axb.set_title("(b) VIP heatmap (class x wavenumber)")
fig.colorbar(im, ax=axb, fraction=0.03, pad=0.01, label="VIP")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "Fig6_vip.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(OUT, "Fig6_vip.pdf"), bbox_inches="tight")
plt.close(fig)

print("Saved:", os.path.join(OUT, "Fig6_vip.png / .pdf"))
