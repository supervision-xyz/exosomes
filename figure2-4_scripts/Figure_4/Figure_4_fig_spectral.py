# -*- coding: utf-8 -*-
"""Spectral-level figures (six-class setting):
  Fig12_mean_spectra_annotated: mean spectra of the classes + auto-detected discriminative peaks
  Fig17_peak_raincloud:        raincloud plots of 5 key peaks + Hedges' g heatmap
  Fig18_ratio_indicators:      band-mean intensity ratios across the classes
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.signal import find_peaks
from scipy.ndimage import uniform_filter1d
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from src.config import CLASS_ORDER, EN, FIG_DIR, RESULT_DIR, SEED  # noqa: E402
from src.data_loader import load_spectra  # noqa: E402
from src.plotting import kde_curve  # noqa: E402
from src.preprocessing import ch_normalize  # noqa: E402

PAPER = FIG_DIR
OUT_DIR = RESULT_DIR
os.makedirs(PAPER, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
    "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.8,
})
if not any("Arial" == f.name for f in font_manager.fontManager.ttflist):
    plt.rcParams["font.family"] = "sans-serif"

X, y, names, groups, wn, wn_full, rows = load_spectra()
Xp = ch_normalize(X, wn)
cats = [c for c in CLASS_ORDER if c in set(y)]
K = len(cats)
cmap = plt.get_cmap("tab10")
COL = {c: cmap(i) for i, c in enumerate(cats)}

# Discriminative power curve eta^2
grand = Xp.mean(0)
ss_b = np.zeros(Xp.shape[1])
ss_t = ((Xp - grand) ** 2).sum(0)
for c in cats:
    sub = Xp[y == c]
    ss_b += len(sub) * (sub.mean(0) - grand) ** 2
eta2 = np.divide(ss_b, ss_t, out=np.zeros_like(ss_b), where=ss_t > 0)

ASSIGN = [(680, "Nucleic acid"), (760, "Nucleic acid"), (1003, "Phe"),
          (1045, "Phe / lipid"), (1093, "C-C / PO$_2$"), (1155, "Carotenoid"),
          (1250, "Amide III"), (1300, "Lipid CH$_2$"), (1445, "CH$_2$/CH$_3$"),
          (1513, "Carotenoid"), (1600, "C=C / Amide I"), (1655, "Amide I"),
          (1745, "Ester C=O"), (2850, "C-H"), (2930, "C-H"), (2957, "C-H")]


def assign(w):
    best = min(ASSIGN, key=lambda t: abs(t[0] - w))
    return best[1] if abs(best[0] - w) <= 25 else ""


# ================= Fig12_mean_spectra_annotated =================
fig = plt.figure(figsize=(9.8, 5.0))
gs = fig.add_gridspec(2, 1, height_ratios=[2.2, 1], hspace=0.30)
ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1], sharex=ax1)

for c in cats:
    ax1.plot(wn, Xp[y == c].mean(0), lw=0.85, color=COL[c], label=EN[c])
ax1.set_ylabel("C-H peak-normalized intensity")
ax1.set_xlim(400, 3100)
ax1.legend(frameon=False, ncol=4, fontsize=7, loc="upper left")
ax1.set_title(f"(a) Mean Raman spectra of the {K} classes")
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.tick_params(labelbottom=False)

e = uniform_filter1d(eta2, 9)
pk, _ = find_peaks(e, distance=30, height=np.percentile(e, 92))
pk_top = np.sort(pk[np.argsort(-e[pk])][:9])

ax2.plot(wn, e, lw=1.0, color="#37474f")
ax2.fill_between(wn, 0, e, color="#90a4ae", alpha=0.35)
for p in pk_top:
    ax2.axvline(wn[p], color="#c0392b", lw=0.8, ls="--", alpha=0.8)
    lab = assign(wn[p])
    txt = f"{wn[p]:.0f}" + (f"\n{lab}" if lab else "")
    ax2.text(wn[p], e[p] * 1.03, txt, rotation=90, ha="center", va="bottom",
             fontsize=5.8, color="#8e1b1b")
ax2.set_ylim(0, e.max() * 1.85)
ax2.set_xlabel("Raman shift (cm$^{-1}$)")
ax2.set_ylabel("$\\eta^2$ (between-class)")
ax2.set_title("(b) Discriminative power across the spectrum (dashed = auto-detected peaks)", fontsize=8.5, pad=5)
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)
fig.savefig(os.path.join(PAPER, "Fig12_mean_spectra_annotated.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(PAPER, "Fig12_mean_spectra_annotated.pdf"), bbox_inches="tight")
plt.close(fig)

peak_detected = [{"wn": round(float(wn[p]), 1), "eta2": round(float(e[p]), 3),
                  "label": assign(wn[p])} for p in pk_top]

# ================= Fig17_peak_raincloud =================
PEAKS = {"Phe (~1000)": (985, 1015), "Amide III (~1240)": (1230, 1290),
         "CH$_2$ (~1450)": (1430, 1470), "Amide I (~1650)": (1640, 1680),
         "C-H (~2900)": (2850, 3000)}
ph = {}
for pn, (lo, hi) in PEAKS.items():
    m = (wn >= lo) & (wn <= hi)
    ph[pn] = Xp[:, m].mean(1)


def hedges_g(a, b):
    n1, n2 = len(a), len(b)
    s = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    d = (a.mean() - b.mean()) / s if s > 0 else 0.0
    return d * (1 - 3 / (4 * (n1 + n2) - 9))


gmat = np.array([[hedges_g(ph[p][y == c], ph[p][y != c]) for p in PEAKS] for c in cats])

fig, axes = plt.subplots(2, 3, figsize=(10.4, 6.0))
axes = axes.ravel()
rng = np.random.default_rng(SEED)
for k, (pn, _) in enumerate(PEAKS.items()):
    ax = axes[k]
    v = ph[pn]
    for i, c in enumerate(cats):
        d = v[y == c]
        xs = np.linspace(d.min(), d.max(), 120)
        ys = kde_curve(d, xs)
        if ys.max() > 0:
            ys = ys / ys.max() * 0.30
        ax.fill_betweenx(xs, i - 0.34, i - 0.34 + ys, color=COL[c], alpha=0.5, lw=0)
        ax.scatter(i + 0.02 + rng.normal(0, 0.035, len(d)), d, s=4.5,
                   color=COL[c], alpha=0.55, edgecolors="none", zorder=3)
        bp = ax.boxplot([d], positions=[i - 0.12], widths=0.12, patch_artist=True,
                        showfliers=False, medianprops=dict(color="black", lw=1.0))
        bp["boxes"][0].set(facecolor="white", edgecolor="#455a64", linewidth=0.7)
        ax.text(i, d.max() + (v.max() - v.min()) * 0.035, f"{gmat[i, k]:+.2f}",
                ha="center", fontsize=5.8, color="#8e1b1b")
    ax.set_xticks(range(K))
    ax.set_xticklabels([EN[c] for c in cats], rotation=28, ha="right", fontsize=6.5)
    ax.set_title(pn, fontsize=9)
    ax.set_ylim(v.min() - (v.max() - v.min()) * 0.10, v.max() + (v.max() - v.min()) * 0.16)
    if k % 3 == 0:
        ax.set_ylabel("C-H peak-normalized intensity")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

axg = axes[5]
im = axg.imshow(gmat, cmap="RdBu_r", vmin=-2, vmax=2, aspect="auto")
axg.set_xticks(range(len(PEAKS)))
axg.set_xticklabels([p.split(" (")[0] for p in PEAKS], rotation=25, ha="right", fontsize=6.5)
axg.set_yticks(range(K))
axg.set_yticklabels([EN[c] for c in cats], fontsize=6.5)
for i in range(K):
    for j in range(len(PEAKS)):
        axg.text(j, i, f"{gmat[i, j]:+.2f}", ha="center", va="center", fontsize=6,
                 color="white" if abs(gmat[i, j]) > 1.2 else "black")
axg.set_title("(f) Hedges' g (class vs rest)", fontsize=9)
fig.colorbar(im, ax=axg, fraction=0.035, pad=0.02)
fig.suptitle(f"Distribution of 5 key peaks across the {K} classes (raincloud; number = Hedges' g)", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.97])
fig.savefig(os.path.join(PAPER, "Fig17_peak_raincloud.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(PAPER, "Fig17_peak_raincloud.pdf"), bbox_inches="tight")
plt.close(fig)

# ================= Fig18_ratio_indicators =================
# Ratios use band-mean intensities (not peak heights); denominators are checked to avoid
# silent extreme values from near-zero denominators.
RATIOS = {"Amide I / Amide III": ("Amide I (~1650)", "Amide III (~1240)"),
          "Phe / CH$_2$": ("Phe (~1000)", "CH$_2$ (~1450)"),
          "Amide III / C-H": ("Amide III (~1240)", "C-H (~2900)")}
fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.2))
ratio_tab = {}
ratio_checks = {}
for k, (rn, (num, den)) in enumerate(RATIOS.items()):
    ax = axes[k]
    den_vals = ph[den]
    if np.any(np.abs(den_vals) <= 1e-8):
        n_bad = int(np.sum(np.abs(den_vals) <= 1e-8))
        raise ValueError(f"Near-zero denominator in ratio {rn!r}: {n_bad} spectra with "
                         f"|band-mean intensity| <= 1e-8")
    n_nonpos = int(np.sum(den_vals <= 0))
    r = ph[num] / (den_vals + 1e-9)
    n_extreme = int(np.sum(np.abs(r) > 100))
    ratio_checks[rn] = {"n_nonpositive_denominator": n_nonpos,
                        "denominator_min": round(float(den_vals.min()), 6),
                        "n_abs_ratio_gt_100": n_extreme}
    if n_nonpos or n_extreme:
        print(f"WARNING: ratio {rn!r}: {n_nonpos} spectra have a non-positive band-mean "
              f"denominator (min {den_vals.min():.4f}); {n_extreme} spectra have |ratio| > 100. "
              "Ratios are retained but flagged; the y-axis is cropped to the 1st-99th percentile.")
    vals = [r[y == c] for c in cats]
    ratio_tab[rn] = {c: round(float(np.median(v)), 3) for c, v in zip(cats, vals)}
    bp = ax.boxplot(vals, widths=0.55, patch_artist=True, showfliers=False,
                    medianprops=dict(color="black", lw=1.2))
    for i, c in enumerate(cats):
        bp["boxes"][i].set(facecolor=COL[c], alpha=0.45, edgecolor="#37474f", linewidth=0.7)
        d = vals[i]
        ax.scatter(i + 1 + rng.normal(0, 0.05, len(d)), d, s=5, color=COL[c], alpha=0.6,
                   edgecolors="none", zorder=3)
    ax.set_xticks(range(1, K + 1))
    ax.set_xticklabels([EN[c] for c in cats], rotation=30, ha="right", fontsize=6.5)
    ax.set_title(rn, fontsize=9)
    if k == 0:
        ax.set_ylabel("Band-mean intensity ratio")
    flat = np.concatenate([v for v in vals])
    lo = min(0.0, float(np.percentile(flat, 1)))
    hi = float(np.percentile(flat, 99)) * 1.15 + 1e-6
    ax.set_ylim(lo - 0.05 * (hi - lo), hi)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
fig.suptitle(f"Band-mean intensity ratio indicators across the {K} classes "
             "(box = IQR, dots = spectra; y cropped to 1–99th pct)", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(os.path.join(PAPER, "Fig18_ratio_indicators.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(PAPER, "Fig18_ratio_indicators.pdf"), bbox_inches="tight")
plt.close(fig)

with open(os.path.join(OUT_DIR, "fig_spectral_results.json"), "w", encoding="utf-8") as f:
    json.dump({"detected_peaks": peak_detected, "hedges_g": gmat.round(2).tolist(),
               "peaks": list(PEAKS), "ratio_medians": ratio_tab,
               "ratio_denominator_checks": ratio_checks}, f, ensure_ascii=False, indent=2)
print("done A")
