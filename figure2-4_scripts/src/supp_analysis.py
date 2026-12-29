# -*- coding: utf-8 -*-
"""Supplementary analyses for the six-class exosome/tissue-origin Raman model:
A. Group-aware cross-validation by source (sensitivity analysis; compare with stratified KFold)
B. Between-class differences and effect sizes at key Raman peaks (Hedges' g)
C. z-score heatmap of the top-30 discriminative bands
D. Band-subset comparison (full spectrum / fingerprint / amide / C-H / Phe regions)
E. Cross-check between the main model (SVM) and binary models (one-vs-rest PLS-DA) + conflict cohort
Results are written to output/results and figures to output/figures.

Shared implementation used by Figure_2/Figure_2_supp_analysis.py and
Figure_4/Figure_4_supp_analysis.py (the two entry scripts were identical duplicates).
"""
import os
import json

import numpy as np

from .config import CLASS_ORDER, EN, FIG_DIR, MODEL_DIR, RESULT_DIR, SEED
from .data_loader import load_spectra
from .evaluation import safe_accuracy
from .labels import decode_labels, encode_labels
from .models import PLSDA, normalize_binary_models  # noqa: F401 (PLSDA required for joblib loading)
from .preprocessing import ch_normalize

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     StratifiedGroupKFold)
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score


def _fmt_pct(value, digits=1):
    return "n/a" if value is None else f"{value:.{digits}f}"


def main():
    PAPER = FIG_DIR
    OUT_DIR = RESULT_DIR
    os.makedirs(PAPER, exist_ok=True)
    os.makedirs(OUT_DIR, exist_ok=True)

    plt.rcParams.update({
        "font.family": "Arial", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
        "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.8,
    })

    R = {}

    X, y, names, groups, wn, wn_full, rows = load_spectra()
    Xp = ch_normalize(X, wn)
    cats = [c for c in CLASS_ORDER if c in set(y)]
    K = len(cats)
    n = len(y)
    bundle = joblib.load(os.path.join(MODEL_DIR, "raman_classifier.joblib"))
    final = bundle["model"]
    binary = normalize_binary_models(bundle, EN)

    print("[1/5] group CV ...")
    # ---------------- A. Group cross-validation ----------------
    yc = encode_labels(y)
    skf = StratifiedKFold(10, shuffle=True, random_state=SEED)
    oof_ind = decode_labels(cross_val_predict(final, Xp, yc, cv=skf))

    def group_cv(seed):
        try:
            cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
            splitter = list(cv.split(Xp, yc, groups))
        except TypeError:
            cv = StratifiedGroupKFold(n_splits=5)
            splitter = list(cv.split(Xp, yc, groups))
        pred = np.empty(n, dtype=object)
        for tr, te in splitter:
            m = clone(final)
            m.fit(Xp[tr], yc[tr])
            pred[te] = decode_labels(m.predict(Xp[te]))
        return pred

    g_preds = [group_cv(s) for s in (SEED, SEED + 1, SEED + 2)]

    def mets(yy, pp):
        return [round(accuracy_score(yy, pp) * 100, 1),
                round(f1_score(yy, pp, average="macro") * 100, 1),
                round(balanced_accuracy_score(yy, pp) * 100, 1)]

    R["ind_cv"] = mets(y, oof_ind)
    R["grp_cv"] = [list(np.round(np.mean([mets(y, p) for p in g_preds], axis=0), 1)),
                   list(np.round(np.std([mets(y, p) for p in g_preds], axis=0), 1))]
    R["n_groups"] = int(len(set(groups)))

    print("[2/5] peak stats ...")
    # ---------------- B. Key peak differences + effect sizes ----------------
    PEAKS = {"Phe~1000": (985, 1015), "AmideIII~1240": (1230, 1290),
             "CH2~1450": (1430, 1470), "AmideI~1650": (1640, 1680), "CH~2900": (2850, 3000)}
    ph = {}
    peak_tab = {}
    for pn, (lo, hi) in PEAKS.items():
        m = (wn >= lo) & (wn <= hi)
        v = Xp[:, m].mean(1)
        ph[pn] = v
        peak_tab[pn] = {c: round(float(v[y == c].mean()), 3) for c in cats}
    R["peak_means"] = peak_tab

    def hedges_g(a, b):
        n1, n2 = len(a), len(b)
        s = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
        d = (a.mean() - b.mean()) / s if s > 0 else 0.0
        return d * (1 - 3 / (4 * (n1 + n2) - 9))

    g_tab, g_top = {}, {}
    for c in cats:
        g_tab[c] = {}
        for pn in PEAKS:
            a = ph[pn][y == c]
            b = ph[pn][y != c]
            g_tab[c][pn] = round(float(hedges_g(a, b)), 2)
        g_top[c] = max(g_tab[c], key=lambda k: abs(g_tab[c][k]))
    R["hedges_g"] = g_tab
    R["hedges_g_top"] = {c: [g_top[c], g_tab[c][g_top[c]]] for c in cats}

    print("[3/5] top-30 bands ...")
    # ---------------- C. Top-30 discriminative bands ----------------
    grand = Xp.mean(0)
    ss_b = np.zeros(Xp.shape[1])
    ss_t = ((Xp - grand) ** 2).sum(0)
    for c in cats:
        sub = Xp[y == c]
        ss_b += len(sub) * (sub.mean(0) - grand) ** 2
    eta2 = np.divide(ss_b, ss_t, out=np.zeros_like(ss_b), where=ss_t > 0)
    top_idx = np.sort(np.argsort(-eta2)[:30])
    Z = Xp[:, top_idx]
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
    order = np.concatenate([np.where(y == c)[0] for c in cats])

    fig, (axh, axb2) = plt.subplots(2, 1, figsize=(8.2, 4.6),
                                    gridspec_kw={"height_ratios": [3.2, 1]}, sharex=True)
    vmax = np.percentile(np.abs(Z), 98)
    im = axh.imshow(Z[order].T, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                    interpolation="nearest")
    axh.set_yticks(range(30))
    axh.set_yticklabels([f"{wn[i]:.0f}" for i in top_idx], fontsize=5.5)
    axh.set_ylabel("Raman shift (cm$^{-1}$)")
    axh.set_title("(a) Top-30 discriminative bands (z-score per band)")
    fig.colorbar(im, ax=axh, pad=0.01, fraction=0.025, label="z-score")
    b = 0
    for c in cats:
        k = int((y == c).sum())
        axb2.barh(0, k, left=b, height=1, color=plt.get_cmap("tab10")(cats.index(c)), alpha=0.85)
        axb2.text(b + k / 2, 0, EN[c], ha="center", va="center", fontsize=6.5,
                  color="white", fontweight="bold")
        b += k
    axb2.set_yticks([])
    axb2.set_xlabel("Samples (grouped by class)")
    axb2.set_title("(b) Sample grouping", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(PAPER, "Fig12_top_bands_heatmap.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(PAPER, "Fig12_top_bands_heatmap.pdf"), bbox_inches="tight")
    plt.close(fig)
    R["top30_bands"] = [float(wn[i]) for i in top_idx]

    print("[4/5] band subset experiment ...")
    # ---------------- D. Band-subset comparison ----------------
    SUBSETS = {"Full spectrum\n(400-3000)": (400, 3000),
               "Fingerprint\n(800-1800)": (800, 1800),
               "Amide region\n(1200-1700)": (1200, 1700),
               "CH stretch\n(2800-3000)": (2800, 3000),
               "Phe region\n(950-1050)": (950, 1050)}
    sub_res = {}
    for sname, (lo, hi) in SUBSETS.items():
        m = (wn >= lo) & (wn <= hi)
        Xs = Xp[:, m]
        k = int(min(30, m.sum()))
        pipe = Pipeline([("p", PCA(n_components=k, random_state=SEED)),
                         ("s", StandardScaler()),
                         ("m", SVC(C=100, random_state=SEED))])
        po = decode_labels(cross_val_predict(
            pipe, Xs, yc, cv=StratifiedKFold(10, shuffle=True, random_state=SEED)))
        sub_res[sname.replace("\n", " ")] = dict(dims=int(m.sum()), k=k,
                                                 acc=round(accuracy_score(y, po) * 100, 1),
                                                 f1=round(f1_score(y, po, average="macro") * 100, 1),
                                                 bal=round(balanced_accuracy_score(y, po) * 100, 1))
    R["band_subsets"] = sub_res

    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    labs = list(sub_res)
    xp = np.arange(len(labs))
    w = 0.27
    ax.bar(xp - w, [sub_res[s]["acc"] for s in labs], w, label="Accuracy", color="#5b7fa6")
    ax.bar(xp, [sub_res[s]["f1"] for s in labs], w, label="Macro-F1", color="#e6a23c")
    ax.bar(xp + w, [sub_res[s]["bal"] for s in labs], w, label="Balanced acc.", color="#c0392b")
    ax.axhline(100 / K, ls="--", lw=0.8, color="gray")
    ax.text(len(labs) - 0.45, 100 / K + 1.5, f"chance {100 / K:.1f}%", fontsize=7, color="gray", ha="right")
    ax.set_xticks(xp)
    ax.set_xticklabels([s.replace(" (", "\n(") for s in labs], fontsize=7)
    ax.set_ylabel("Score (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, ncol=3, fontsize=7, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_title("Band-subset comparison (SVM-PCA30, 10-fold OOF)")
    for i, s in enumerate(labs):
        ax.text(i, sub_res[s]["acc"] + 1.5, f"{sub_res[s]['acc']:.0f}", ha="center", fontsize=6.5)
    fig.tight_layout()
    fig.savefig(os.path.join(PAPER, "Fig13_band_subset.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(PAPER, "Fig13_band_subset.pdf"), bbox_inches="tight")
    plt.close(fig)

    print("[5/5] dual-model cross check ...")
    # ---------------- E. Dual-model cross-check ----------------
    # P holds PLS-DA classification scores (softmax-transformed PLS regression scores,
    # ranking scores rather than calibrated probabilities).
    P = np.zeros((n, K))
    for j, c in enumerate(cats):
        yb = (y == c).astype(int)
        for tr, te in StratifiedKFold(10, shuffle=True, random_state=SEED).split(Xp, yb):
            m = clone(binary[c])
            m.fit(Xp[tr], yb[tr])
            P[te, j] = m.predict_proba(Xp[te])[:, 1]
    bin_pred = np.array([cats[i] for i in P.argmax(1)])
    agree = bin_pred == oof_ind
    agree_acc = safe_accuracy(y[agree], oof_ind[agree])
    agree_acc_bin = safe_accuracy(y[agree], bin_pred[agree])
    main_only_acc = safe_accuracy(y[~agree], oof_ind[~agree])
    bin_only_acc = safe_accuracy(y[~agree], bin_pred[~agree])
    R["dual"] = dict(agree_n=int(agree.sum()), agree_pct=round(agree.mean() * 100, 1),
                     agree_acc=None if agree_acc is None else round(agree_acc * 100, 1),
                     agree_acc_bin=None if agree_acc_bin is None else round(agree_acc_bin * 100, 1),
                     main_only_acc=None if main_only_acc is None else round(main_only_acc * 100, 1),
                     bin_only_acc=None if bin_only_acc is None else round(bin_only_acc * 100, 1),
                     conflict_true={c: int(((y == c) & (~agree)).sum()) for c in cats},
                     conflict_main_right=int(((oof_ind == y) & ~agree).sum()),
                     conflict_bin_right=int(((bin_pred == y) & ~agree).sum()),
                     both_wrong=int(((oof_ind != y) & (bin_pred != y)).sum()))

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(7.6, 3.2), gridspec_kw={"width_ratios": [1, 1.4]})
    axa.bar([0, 1], [agree.mean() * 100, (1 - agree.mean()) * 100],
            color=["#5b7fa6", "#c0392b"], width=0.55)
    for i, v in enumerate([agree.mean() * 100, (1 - agree.mean()) * 100]):
        axa.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8)
    axa.set_xticks([0, 1])
    axa.set_xticklabels(["Both agree", "Conflict"], fontsize=8)
    axa.set_ylabel("Samples (%)")
    axa.set_ylim(0, 100)
    axa.set_title(f"(a) Agreement (n={n})", fontsize=9)
    axa.spines["top"].set_visible(False)
    axa.spines["right"].set_visible(False)

    accs = [np.nan if v is None else v for v in (agree_acc, main_only_acc, bin_only_acc)]
    tl = [f"Agree\n({K}-class)", f"Conflict\n({K}-class)", "Conflict\n(one-vs-rest)"]
    axb.bar(range(3), accs, color=["#5b7fa6", "#e6a23c", "#8e6bbf"], width=0.55)
    for i, v in enumerate(accs):
        if np.isfinite(v):
            axb.text(i, v + 1.5, f"{v:.1f}%", ha="center", fontsize=8)
        else:
            axb.text(i, 2.0, "n/a", ha="center", fontsize=8)
    axb.set_xticks(range(3))
    axb.set_xticklabels(tl, fontsize=7.5)
    axb.set_ylabel("Accuracy (%)")
    axb.set_ylim(0, 100)
    axb.set_title("(b) Accuracy on agreed vs conflicted subsets", fontsize=9)
    axb.spines["top"].set_visible(False)
    axb.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(PAPER, "Fig14_dual_model.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(PAPER, "Fig14_dual_model.pdf"), bbox_inches="tight")
    plt.close(fig)

    # ---------------- Difference spectra (confusable classes vs rest) ----------------
    def _diff(a, b):
        ma = Xp[y == a].mean(0)
        if b == "REST":
            mb = np.mean([Xp[y == c].mean(0) for c in cats if c != a], axis=0)
            return ma - mb
        return ma - Xp[y == b].mean(0)

    pair = [("Cartilage", "Fibroblast"), ("Cartilage", "REST"), ("Fibroblast", "REST")]
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.9), sharey=True)
    for ax, (a, b) in zip(axes, pair):
        d = _diff(a, b)
        ax.plot(wn, d, lw=1.1, color="#c0392b")
        ax.axhline(0, color="k", lw=0.6)
        for pn, (lo, hi) in PEAKS.items():
            ax.axvspan(lo, hi, color="#dbe9f6", alpha=0.55, lw=0)
        ax.set_xlim(400, 3100)
        ax.set_title("%s - %s" % (EN[a], "rest (mean)" if b == "REST" else EN[b]), fontsize=9)
        ax.set_xlabel("Raman shift (cm$^{-1}$)")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Mean intensity difference")
    fig.suptitle("Difference spectra of the confusable collagen-rich classes (shaded = key bands)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(PAPER, "Fig15_difference_spectra.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(PAPER, "Fig15_difference_spectra.pdf"), bbox_inches="tight")
    plt.close(fig)

    # ---------------- Output ----------------
    with open(os.path.join(OUT_DIR, "supp_results.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, ensure_ascii=False, indent=2)

    lines = []
    lines.append("A. Independent-split CV (10-fold): Acc %.1f / F1 %.1f / Bal %.1f" % tuple(R["ind_cv"]))
    lines.append("A. Group-aware CV by source (5-fold x 3): Acc %.1f±%.1f / F1 %.1f±%.1f / Bal %.1f±%.1f  (source groups=%d)"
                 % (R["grp_cv"][0][0], R["grp_cv"][1][0], R["grp_cv"][0][1], R["grp_cv"][1][1],
                    R["grp_cv"][0][2], R["grp_cv"][1][2], R["n_groups"]))
    lines.append("")
    lines.append("B. Class means at key peaks:")
    lines.append("Peak\t" + "\t".join(EN[c] for c in cats))
    for pn in PEAKS:
        lines.append(pn + "\t" + "\t".join("%.3f" % peak_tab[pn][c] for c in cats))
    lines.append("")
    lines.append("B. Hedges g (class vs rest):")
    lines.append("Class\t" + "\t".join(PEAKS))
    for c in cats:
        lines.append(EN[c] + "\t" + "\t".join("%.2f" % g_tab[c][p] for p in PEAKS)
                     + "  | strongest %s (%.2f)" % (g_top[c], g_tab[c][g_top[c]]))
    lines.append("")
    lines.append("C. Top-30 bands: " + ", ".join("%.0f" % w for w in R["top30_bands"]))
    lines.append("")
    lines.append("D. Band subsets: ")
    for s, v in sub_res.items():
        lines.append("  %-24s dims=%3d k=%2d Acc=%.1f F1=%.1f Bal=%.1f" % (s, v["dims"], v["k"], v["acc"], v["f1"], v["bal"]))
    lines.append("")
    lines.append("E. Dual-model cross-check: agreement %d/%d = %.1f%% (agreed-subset accuracy %s%% / binary %s%%)"
                 % (R["dual"]["agree_n"], n, R["dual"]["agree_pct"],
                    _fmt_pct(R["dual"]["agree_acc"]), _fmt_pct(R["dual"]["agree_acc_bin"])))
    lines.append("   Conflict subset n=%d: main model right %d, binary right %d, both wrong %d"
                 % (n - R["dual"]["agree_n"], R["dual"]["conflict_main_right"],
                    R["dual"]["conflict_bin_right"], R["dual"]["both_wrong"]))
    lines.append("   True-class distribution of conflict samples: " + str({EN[k]: v for k, v in R["dual"]["conflict_true"].items()}))

    with open(os.path.join(OUT_DIR, "supp_results.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("done")


if __name__ == "__main__":
    main()
