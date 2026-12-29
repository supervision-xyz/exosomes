# -*- coding: utf-8 -*-
"""Within-class deviation construction and distribution figures
Definition: each spectrum = one independent EV, n = 50 per class, no pooling.
Method: build a class-specific reference centre spectrum -> compute the deviation of the 50 spectra from their own centre
        (spectral angle / Pearson r / Euclidean distance / Mahalanobis T²) -> within-class distributions + within-class comparison figures
No between-class projection and no cross-class comparison conclusions are made.

Preprocessing: identical to the main model (400-3000 cm-1, C-H peak 2850-3000 normalization, using baseline-corrected values)
Centre: leave-one-out (the reference centre for spectrum i is computed from the other 49 spectra), avoiding the upward bias of including the spectrum itself

Note: the unit-vector Euclidean distance and the spectral angle are mathematically related
(both derive from cosine similarity), so they are not independent lines of evidence. The
2.5th-97.5th percentile interval describes the empirical distribution of this dataset.
Bootstrap intervals are descriptive; LOO deviations share the reference spectra, so the
intervals are not a fully independent external validation.

Output: <project directory>/output/figure5/
"""
import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from sklearn.decomposition import PCA
from sklearn.covariance import LedoitWolf
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from src.config import CLASS_ORDER, EN, FIG5_DIR, SEED  # noqa: E402
from src.data_loader import load_spectra  # noqa: E402
from src.plotting import kde_curve  # noqa: E402
from src.preprocessing import ch_normalize  # noqa: E402

OUT = FIG5_DIR
os.makedirs(OUT, exist_ok=True)

N_PC = 5          # Mahalanobis subspace dimension
SHORT = EN

plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.8,
})
if not any("Arial" == f.name for f in font_manager.fontManager.ttflist):
    plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["svg.fonttype"] = "none"

# ---------------- Data (fixed manifest, no fallback) ----------------
X_raw, Y, NAMES, GROUPS, wn, wn_full, rows = load_spectra()
X = ch_normalize(X_raw, wn)
UNITS = [r["acquisition_unit_id"] for r in rows]
CATS = [c for c in CLASS_ORDER if c in set(Y)]
# Colors follow existing project figures: tab10 in canonical class order
_C = plt.get_cmap("tab10")
COLORS = {c: _C(i) for i, c in enumerate(CATS)}

print("Analysis set", X.shape, " | spectral range %.1f-%.1f (%d points)" % (wn.min(), wn.max(), len(wn)))
print("Spectra per class:", {EN[c]: int((Y == c).sum()) for c in CATS})


def unit(v):
    return v / (np.linalg.norm(v) + 1e-12)


def metrics(x, center, ref_pcs=None):
    """Deviation of a single spectrum from the reference centre/reference set"""
    cos = float(np.clip(unit(x) @ unit(center), -1.0, 1.0))
    if np.std(x) > 0 and np.std(center) > 0:
        r = float(np.corrcoef(x, center)[0, 1])
    else:
        r = float("nan")
    d = dict(
        r=r,
        cos=cos,
        ang=float(np.degrees(np.arccos(cos))),
        eu=float(np.linalg.norm(unit(x) - unit(center))),
    )
    if ref_pcs is not None:
        pca, mu, S = ref_pcs
        z = pca.transform(x.reshape(1, -1))[0] - mu
        d["T2"] = float(z @ np.linalg.solve(S, z))
    return d


def mahalanobis_model(refX):
    """Fit PCA + shrinkage covariance on the reference set; return (pca, mean, cov)"""
    pca = PCA(n_components=N_PC, random_state=SEED).fit(refX)
    Z = pca.transform(refX)
    mu = Z.mean(axis=0)
    S = LedoitWolf().fit(Z).covariance_ + 1e-9 * np.eye(N_PC)
    return pca, mu, S


# ---------------- Compute per-class deviations ----------------
recs = []
summary = []
for c in CATS:
    idx = np.where(Y == c)[0]
    Xc = X[idx]
    S_all = Xc.sum(axis=0)
    for j, i in enumerate(idx):
        center_loo = (S_all - Xc[j]) / (len(idx) - 1)
        center_full = S_all / len(idx)
        m = metrics(Xc[j], center_loo, mahalanobis_model(np.delete(Xc, j, axis=0)))
        m["r_fullcenter"] = metrics(Xc[j], center_full)["r"]
        m["ang_fullcenter"] = metrics(Xc[j], center_full)["ang"]
        m.update(class_label=c, file_name=NAMES[i], acquisition_unit=UNITS[i])
        recs.append(m)
    sub = [m for m in recs if m["class_label"] == c]
    for k in ["ang", "r", "eu", "T2", "ang_fullcenter", "r_fullcenter"]:
        v = np.array([m[k] for m in sub])
        summary.append(dict(class_label=c, metric=k, n=len(v), mean=v.mean(), sd=v.std(ddof=1),
                            cv_percent=100 * v.std(ddof=1) / abs(v.mean()) if v.mean() != 0 else float("nan"),
                            median=np.median(v), q1=np.percentile(v, 25), q3=np.percentile(v, 75),
                            iqr=np.percentile(v, 75) - np.percentile(v, 25),
                            p2_5=np.percentile(v, 2.5), p97_5=np.percentile(v, 97.5),
                            p97_5_minus_p2_5_width=np.percentile(v, 97.5) - np.percentile(v, 2.5),
                            min=v.min(), max=v.max(),
                            ref_lower_mean_minus_1_96sd=v.mean() - 1.96 * v.std(ddof=1),
                            ref_upper_mean_plus_1_96sd=v.mean() + 1.96 * v.std(ddof=1)))

# ---------------- Save tables ----------------
f1 = os.path.join(OUT, "within_class_deviation_per_spectrum.csv")
with open(f1, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["class", "file_name", "acquisition_unit", "spectral_angle_deg", "pearson_r", "cosine_similarity",
                "euclidean_distance", "mahalanobis_t2", "spectral_angle_full_center", "pearson_r_full_center"])
    for m in recs:
        w.writerow([EN[m["class_label"]], m["file_name"], m["acquisition_unit"], "%.5f" % m["ang"], "%.6f" % m["r"],
                    "%.6f" % m["cos"], "%.5f" % m["eu"], "%.4f" % m["T2"],
                    "%.5f" % m["ang_fullcenter"], "%.6f" % m["r_fullcenter"]])

f2 = os.path.join(OUT, "within_class_deviation_summary.csv")
with open(f2, "w", newline="", encoding="utf-8-sig") as f:
    fields = ["class" if k == "class_label" else k for k in summary[0].keys()]
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for s in summary:
        row = {}
        for k, v in s.items():
            if k == "class_label":
                row["class"] = EN[v]
            else:
                row[k] = round(v, 5) if isinstance(v, float) else v
        w.writerow(row)

print("\n=== Per-class within-class deviation (leave-one-out centre spectrum) ===")
print("%-14s %-16s %8s %8s %8s %8s %8s" % ("Class", "Metric", "Mean", "SD", "Median", "P2.5", "P97.5"))
for s in summary:
    print("%-14s %-16s %8.4f %8.4f %8.4f %8.4f %8.4f" % (EN[s["class_label"]], s["metric"], s["mean"], s["sd"],
                                                       s["median"], s["p2_5"], s["p97_5"]))

# ---------------- Within-class comparison: dispersion within each class ----------------
rng_b = np.random.default_rng(SEED)
cmp_rows = []
for c in CATS:
    d = {s["metric"]: s for s in summary if s["class_label"] == c}
    v = np.array([m["ang"] for m in recs if m["class_label"] == c])
    bs = [np.std(rng_b.choice(v, len(v), replace=True), ddof=1) for _ in range(2000)]
    cmp_rows.append(dict(class_label=c, n=len(v),
                         spectral_angle_mean=d["ang"]["mean"], spectral_angle_sd=d["ang"]["sd"],
                         spectral_angle_sd_ci95_lower=np.percentile(bs, 2.5),
                         spectral_angle_sd_ci95_upper=np.percentile(bs, 97.5),
                         spectral_angle_cv_percent=d["ang"]["cv_percent"],
                         spectral_angle_iqr=d["ang"]["iqr"],
                         spectral_angle_interval95_width=d["ang"]["p97_5_minus_p2_5_width"],
                         pearson_r_sd=d["r"]["sd"], mahalanobis_t2_median=d["T2"]["median"]))
f3 = os.path.join(OUT, "within_class_dispersion_comparison.csv")
with open(f3, "w", newline="", encoding="utf-8-sig") as f:
    fields = ["class" if k == "class_label" else k for k in cmp_rows[0].keys()]
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for d in sorted(cmp_rows, key=lambda x: x["spectral_angle_sd"]):
        row = {}
        for k, v in d.items():
            if k == "class_label":
                row["class"] = EN[v]
            else:
                row[k] = round(v, 4) if isinstance(v, float) else v
        w.writerow(row)

print("\n=== Within-class comparison: dispersion width per class (spectral angle, sorted by SD ascending; SD 95% CI from 2000 bootstrap resamples) ===")
print("%-14s %6s %9s %9s %16s %9s %15s" % ("Class", "n", "Mean(deg)", "SD(deg)", "SD 95%CI", "CV(%)", "P2.5-97.5 width"))
for d in sorted(cmp_rows, key=lambda x: x["spectral_angle_sd"]):
    print("%-14s %6d %9.2f %9.2f %16s %9.1f %15.2f" % (
        EN[d["class_label"]], d["n"], d["spectral_angle_mean"], d["spectral_angle_sd"],
        "%.2f-%.2f" % (d["spectral_angle_sd_ci95_lower"], d["spectral_angle_sd_ci95_upper"]),
        d["spectral_angle_cv_percent"], d["spectral_angle_interval95_width"]))

# ---------------- Figures ----------------
# Figure 1: within-class distributions of the 4 metrics x 6 classes (box plots + jittered points)
METRICS = [("ang", "Spectral angle to class centre (deg)", "a"),
           ("r", "Pearson r to class centre", "b"),
           ("eu", "Euclidean distance to class centre (L2)", "c"),
           ("T2", "Mahalanobis T$^2$ within class subspace", "d")]
fig, axes = plt.subplots(1, 4, figsize=(19, 5.4))
for ax, (k, lab, tag) in zip(axes, METRICS):
    data = [np.array([m[k] for m in recs if m["class_label"] == c]) for c in CATS]
    bp = ax.boxplot(data, widths=0.55, patch_artist=True, showfliers=False,
                    medianprops=dict(color="k", lw=1.4),
                    whiskerprops=dict(color="0.4"), capprops=dict(color="0.4"),
                    boxprops=dict(lw=1.0))
    rng = np.random.default_rng(SEED)
    for i, (c, v) in enumerate(zip(CATS, data), start=1):
        bp["boxes"][i - 1].set_facecolor(COLORS[c])
        bp["boxes"][i - 1].set_alpha(0.45)
        bp["boxes"][i - 1].set_edgecolor(COLORS[c])
        ax.scatter(rng.normal(i, 0.075, len(v)), v, s=16, color=COLORS[c],
                   alpha=0.75, edgecolors="none", zorder=3)
        lo, hi = np.percentile(v, [2.5, 97.5])
        ax.plot([i - 0.30, i + 0.30], [lo, lo], color="0.25", lw=1, ls="--")
        ax.plot([i - 0.30, i + 0.30], [hi, hi], color="0.25", lw=1, ls="--")
    ax.set_xticks(range(1, len(CATS) + 1))
    ax.set_xticklabels([SHORT[c] for c in CATS], fontsize=8.5, rotation=35, ha="right")
    ax.set_ylabel(lab)
    ax.grid(alpha=0.25, axis="y")
    if k == "T2":
        ax.set_yscale("log")
        ax.set_ylabel("Mahalanobis T$^2$ (log scale)")
    ax.set_title("(%s)" % tag, loc="left", fontsize=11, fontweight="bold")
fig.suptitle("Within-class deviation of EV Raman spectra (each spectrum = one independent EV, n = 50 per class)\n"
             "class-specific reference centre by leave-one-out; dashed lines = empirical 2.5th / 97.5th percentiles",
             fontsize=12.5)
fig.tight_layout(rect=[0, 0, 1, 0.93])
for ext in ["png", "pdf", "svg"]:
    fig.savefig(os.path.join(OUT, "FigR1_within_class_deviation_four_metrics.%s" % ext), dpi=300)
plt.close(fig)

# Figure 2: overlay of within-class density curves for the 6 classes (within-class comparison: distribution shape and width)
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
for ax, (k, lab) in zip(axes, [("ang", "Spectral angle to class centre (deg)"),
                               ("T2", "Mahalanobis T$^2$ (class subspace)")]):
    allv = np.array([m[k] for m in recs])
    grid = np.linspace(allv.min() * 0.98 if k == "T2" else 0,
                       np.percentile(allv, 99.5) * 1.02, 400)
    for c in CATS:
        v = np.array([m[k] for m in recs if m["class_label"] == c])
        y = kde_curve(v, grid, bw_method=0.35)
        ax.plot(grid, y, color=COLORS[c], lw=2, label="%s (n=%d)" % (EN[c], len(v)))
        ax.fill_between(grid, 0, y, color=COLORS[c], alpha=0.12)
        ax.axvline(np.median(v), color=COLORS[c], lw=1, ls=":", alpha=0.9)
    ax.set_xlabel(lab)
    ax.set_ylabel("Density")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5, frameon=False)
axes[0].set_title("(a) Spectral-angle reference distribution per class", loc="left", fontsize=11)
axes[1].set_title("(b) Mahalanobis T$^2$ reference distribution per class", loc="left", fontsize=11)
fig.suptitle("Within-class reference distributions (each class centred on its own mean spectrum)", fontsize=12.5)
fig.tight_layout(rect=[0, 0, 1, 0.94])
for ext in ["png", "pdf", "svg"]:
    fig.savefig(os.path.join(OUT, "FigR2_within_class_density_overlay.%s" % ext), dpi=300)
plt.close(fig)

# Figure 3: 6-panel per-class detail (histogram + KDE + mean ± SD + empirical 2.5-97.5 percentile interval)
fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2), sharex=False)
axes = axes.ravel()
for ax, c in zip(axes, CATS):
    v = np.array([m["ang"] for m in recs if m["class_label"] == c])
    ax.hist(v, bins=12, color=COLORS[c], alpha=0.35, edgecolor="white", density=True)
    grid = np.linspace(max(0, v.min() - 3), v.max() + 3, 300)
    ax.plot(grid, kde_curve(v, grid, bw_method=0.35), color=COLORS[c], lw=2)
    mu, sd = v.mean(), v.std(ddof=1)
    lo, hi = np.percentile(v, [2.5, 97.5])
    ax.axvline(mu, color="k", lw=1.6, label="mean %.2f°" % mu)
    ax.axvspan(mu - sd, mu + sd, color="0.5", alpha=0.18, label="mean ± 1 SD (%.2f)" % sd)
    ax.axvline(lo, color="crimson", lw=1.1, ls="--")
    ax.axvline(hi, color="crimson", lw=1.1, ls="--",
               label="empirical 2.5th–97.5th pct (%.2f–%.2f°)" % (lo, hi))
    ax.set_title("%s  (n=%d)" % (EN[c], len(v)), fontsize=11)
    ax.set_xlabel("Spectral angle to class centre (deg)")
    ax.set_ylabel("Density")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
fig.suptitle("Per-class within-class deviation of EV Raman spectra (n = 50 independent EV spectra each)",
             fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.95])
for ext in ["png", "pdf", "svg"]:
    fig.savefig(os.path.join(OUT, "FigR3_per_class_deviation_detail.%s" % ext), dpi=300)
plt.close(fig)

# Figure 4: within-class comparison - dispersion width per class (spectral-angle SD ± bootstrap 95% CI, sorted by SD ascending)
cs = sorted(cmp_rows, key=lambda x: x["spectral_angle_sd"])
fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
ypos = np.arange(len(cs))
sd = np.array([d["spectral_angle_sd"] for d in cs])
lo = sd - np.array([d["spectral_angle_sd_ci95_lower"] for d in cs])
hi = np.array([d["spectral_angle_sd_ci95_upper"] for d in cs]) - sd
axes[0].errorbar(sd, ypos, xerr=[lo, hi], fmt="o", ms=7, capsize=4, lw=1.4,
                 mfc="white", mec="k", ecolor="0.25", zorder=3)
for i, d in enumerate(cs):
    axes[0].plot(sd[i], i, "o", ms=8, color=COLORS[d["class_label"]], zorder=4)
    axes[0].text(d["spectral_angle_sd_ci95_upper"] + 0.35, i,
                 "%.2f° (CV %.0f%%)" % (sd[i], d["spectral_angle_cv_percent"]),
                 va="center", fontsize=8.5)
axes[0].set_xlabel("Within-class SD of spectral angle (deg)")
axes[0].set_xlim(0, max(hi + sd) * 1.55)
axes[0].set_title("(a) Within-class dispersion, sorted (error bars: bootstrap 95% CI of SD)",
                  loc="left", fontsize=10.5)
axes[0].grid(alpha=0.25, axis="x")

w = np.array([d["spectral_angle_interval95_width"] for d in cs])
axes[1].barh(ypos, w, color=[COLORS[d["class_label"]] for d in cs], alpha=0.8, edgecolor="k", lw=0.6)
axes[1].set_yticks(ypos)
axes[1].set_yticklabels([EN[d["class_label"]] for d in cs], fontsize=9)
for i, v in enumerate(w):
    axes[1].text(v + 0.4, i, "%.1f°" % v, va="center", fontsize=8.5)
axes[1].set_xlabel("Width of empirical 2.5th–97.5th percentile interval (deg)")
axes[1].set_xlim(0, w.max() * 1.35)
axes[1].set_title("(b) Empirical 2.5th-97.5th percentile interval width per class", loc="left", fontsize=10.5)
axes[1].grid(alpha=0.25, axis="x")
fig.suptitle("Within-class comparison of reference-distribution width (n = 50 independent EV spectra per class)",
             fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.93])
for ext in ["png", "pdf", "svg"]:
    fig.savefig(os.path.join(OUT, "FigR4_within_class_dispersion_comparison.%s" % ext), dpi=300)
plt.close(fig)

# ---------------- Notes ----------------
lines = [
    "Within-class deviation (reference distribution) - construction notes",
    "=" * 60,
    "Definition: each spectrum = one independent EV; 50 spectra per class; no pooling and no between-class projection.",
    "Group names: project-wide English mapping (NK / Fibroblast / Hair follicle / Adipose / Umbilical cord / Cartilage);",
    "      class order follows the canonical six-class order used in Figure 2-4; 'EV' appears only in figure titles and axis labels, with no suffix after group names.",
    "Colors: tab10 in canonical class order (NK blue / Fibroblast orange / Hair follicle green / Adipose red / Umbilical cord purple / Cartilage brown), consistent with Fig2/Fig3/Fig4.",
    "Data: fixed manifest.csv and baseline-corrected spectra directory under EXO_DATA_ROOT (missing files raise errors; no silent fallback).",
    "Preprocessing: crop 400-3000 cm-1 (%d points); normalize by the C-H peak intensity (2850-3000 cm-1); no baseline subtraction" % len(wn),
    "",
    "Reference centre: leave-one-out, i.e. the centre for spectrum i is the mean of the other 49 spectra in its class, avoiding a systematically low deviation caused by including the spectrum itself in its own centre.",
    "Metrics:",
    "  Spectral angle = arccos(cosine similarity), in degrees; insensitive to global intensity scaling; primary metric.",
    "  Pearson r = linear correlation with the centre spectrum; computed against both the full centre and the LOO centre.",
    "  Euclidean distance = ||x/||x|| - c/||c|||| (unit-length normalization retained for this metric).",
    "  Mahalanobis T² = computed in the PCA(5) subspace of the other 49 spectra of that class, using Ledoit-Wolf shrinkage covariance.",
    "  Note: the unit-vector Euclidean distance and the spectral angle are mathematically related (both derive from the cosine similarity), so they are not independent lines of evidence.",
    "Reference intervals: mean ± 1.96 SD and the empirical 2.5th-97.5th percentile interval of the current dataset; the percentile interval describes the empirical distribution of this dataset and is not a population tolerance interval.",
    "Bootstrap: the 95% CI of the spectral-angle SD (2000 resamples) is a descriptive statistic; LOO deviations share the same reference spectra, so these intervals are not a fully independent external validation.",
    "",
    "Tables:",
    "  within_class_deviation_per_spectrum.csv   4+2 metric values for each spectrum",
    "  within_class_deviation_summary.csv        mean/SD/CV/median/IQR/2.5-97.5/min/max/reference interval per class and metric",
    "  within_class_dispersion_comparison.csv    within-class comparison: spectral-angle SD (+bootstrap 95% CI)/CV/IQR/95% interval width per class",
    "Figures:",
    "  FigR1_within_class_deviation_four_metrics  (png/pdf/svg)",
    "  FigR2_within_class_density_overlay         (png/pdf/svg)",
    "  FigR3_per_class_deviation_detail           (png/pdf/svg)",
    "  FigR4_within_class_dispersion_comparison   (png/pdf/svg, main within-class comparison figure)",
    "",
    "Note: the acquisition unit (prefix/imaging folder) is retained in the per-spectrum table for traceability; under the current definition (each spectrum = independent EV) it is not used in statistics.",
]
with open(os.path.join(OUT, "within_class_deviation_README.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print("\nOutput directory:", OUT)
for fn in sorted(os.listdir(OUT)):
    print("  ", fn)
