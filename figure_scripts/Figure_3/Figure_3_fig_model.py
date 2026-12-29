# -*- coding: utf-8 -*-
"""Model-level figures (six-class setting):
  Fig20_model_comparison: multi-model macro-OVR ROC + metric comparison
  Fig21_misclassified_spectra: misclassified spectra vs class mean overview
  Fig22_hard_sample_map: hard-sample (two-model disagreement) quadrant map

Classification metrics (accuracy, macro-F1, balanced accuracy) are computed from each
model's ``predict`` labels; ROC/AUC use the predicted scores. For SVM models,
argmax(predict_proba) can differ from predict, so the difference is recorded in the
result JSON instead of being mixed into the metrics.
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (roc_curve, accuracy_score, f1_score,
                             balanced_accuracy_score, roc_auc_score)
from sklearn.preprocessing import label_binarize
from sklearn.svm import SVC
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from src.config import CLASS_ORDER, EN, FIG_DIR, MODEL_DIR, RESULT_DIR, SEED  # noqa: E402
from src.data_loader import load_spectra  # noqa: E402
from src.labels import decode_labels, encode_labels  # noqa: E402
from src.models import PLSDA, build_pipelines, normalize_binary_models  # noqa: E402,F401
from src.preprocessing import ch_normalize  # noqa: E402

OUT_DIR = RESULT_DIR
PAPER = FIG_DIR
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(PAPER, exist_ok=True)
plt.rcParams.update({
    "font.family": "Arial", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
    "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.8,
})

X, y, names, groups, wn, wn_full, rows = load_spectra()
Xp = ch_normalize(X, wn)
cats = [c for c in CLASS_ORDER if c in set(y)]
K = len(cats)
n = len(y)
yc = encode_labels(y)
cmap = plt.get_cmap("tab10")
Ybin = label_binarize(y, classes=cats)

bundle = joblib.load(os.path.join(MODEL_DIR, "raman_classifier.joblib"))
final = bundle["model"]
binary = normalize_binary_models(bundle, EN)
skf = StratifiedKFold(10, shuffle=True, random_state=SEED)
oof_main = decode_labels(cross_val_predict(final, Xp, yc, cv=skf))

# ================= Fig20: multi-model comparison =================
pipes = build_pipelines(SEED)
USE = ["SVM-PCA30", "RF-PCA30", "LR-PCA20", "KNN-PCA30", "PLS-DA"]
LBL = {"SVM-PCA30": "SVM-PCA30", "RF-PCA30": "Random Forest", "LR-PCA20": "Logistic Reg.",
       "KNN-PCA30": "KNN-PCA30", "PLS-DA": "PLS-DA (score)"}
res = {}
proba_store = {}
cv5 = StratifiedKFold(5, shuffle=True, random_state=SEED)


def oof_proba(p):
    """Return OOF probabilities/scores and OOF predict labels for a pipeline."""
    proba = np.zeros((n, K))
    pred = np.empty(n, dtype=object)
    for tr, te in cv5.split(Xp, yc):
        m = clone(p)
        m.fit(Xp[tr], yc[tr])
        pr = m.predict_proba(Xp[te])
        pred[te] = decode_labels(m.predict(Xp[te]))
        lab = getattr(m, "classes_", None)
        if lab is None:
            lab = getattr(m, "labels_", None)
        lab = np.array(lab) if lab is not None else np.arange(K)
        for j, c in enumerate(cats):
            code = CLASS_ORDER.index(c)
            hit = np.where(lab == code)[0]
            if len(hit):
                proba[te, j] = pr[:, int(hit[0])]
    return proba, pred


for name in USE:
    p = clone(pipes[name])
    if hasattr(p, "named_steps") and "m" in p.named_steps:
        model_step = p.named_steps["m"]
        if isinstance(model_step, SVC) and "probability" in model_step.get_params():
            p.set_params(m__probability=True)
    proba, pred = oof_proba(p)
    pred_argmax = np.array(cats)[proba.argmax(1)]
    res[name] = dict(acc=round(accuracy_score(y, pred) * 100, 1),
                     f1=round(f1_score(y, pred, average="macro") * 100, 1),
                     bal=round(balanced_accuracy_score(y, pred) * 100, 1),
                     auc=round(roc_auc_score(Ybin, proba, average="macro", multi_class="ovr"), 3),
                     n_pred_vs_argmax_diff=int((pred != pred_argmax).sum()))
    proba_store[name] = proba

fig, (axa, axb) = plt.subplots(1, 2, figsize=(9.4, 3.7), gridspec_kw={"width_ratios": [1, 1.05]})
for i, name in enumerate(USE):
    proba = proba_store[name]
    all_fpr = np.unique(np.concatenate([roc_curve(Ybin[:, j], proba[:, j])[0] for j in range(K)]))
    mean_tpr = np.zeros_like(all_fpr)
    for j in range(K):
        fpr, tpr, _ = roc_curve(Ybin[:, j], proba[:, j])
        mean_tpr += np.interp(all_fpr, fpr, tpr)
    mean_tpr /= K
    axa.plot(all_fpr, mean_tpr, lw=1.6, color=cmap(i),
             label=f"{LBL[name]} (AUC {res[name]['auc']:.3f})")
axa.plot([0, 1], [0, 1], "k--", lw=0.8)
axa.set_xlim(0, 1)
axa.set_ylim(0, 1.02)
axa.set_xlabel("False positive rate")
axa.set_ylabel("True positive rate")
axa.set_title("(a) Macro-averaged OVR ROC (5-fold CV)")
axa.legend(loc="lower right", frameon=False, fontsize=7)
axa.spines["top"].set_visible(False)
axa.spines["right"].set_visible(False)

xp = np.arange(len(USE))
w = 0.26
axb.bar(xp - w, [res[nm]["acc"] for nm in USE], w, label="Accuracy", color="#5b7fa6")
axb.bar(xp, [res[nm]["f1"] for nm in USE], w, label="Macro-F1", color="#e6a23c")
axb.bar(xp + w, [res[nm]["auc"] * 100 for nm in USE], w, label="AUC×100", color="#c0392b")
for i, nm in enumerate(USE):
    axb.text(i - w, res[nm]["acc"] + 1.4, f"{res[nm]['acc']:.0f}", ha="center", fontsize=6)
    axb.text(i + w, res[nm]["auc"] * 100 + 1.4, f"{res[nm]['auc']:.2f}", ha="center", fontsize=5.6)
axb.axhline(100 / K, ls="--", lw=0.8, color="gray")
axb.set_xticks(xp)
axb.set_xticklabels([LBL[nm] for nm in USE], rotation=22, ha="right", fontsize=7)
axb.set_ylabel("Score (%)")
axb.set_ylim(0, 112)
axb.legend(frameon=False, ncol=3, fontsize=6.8, loc="upper right")
axb.set_title("(b) Metric comparison")
axb.spines["top"].set_visible(False)
axb.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(PAPER, "Fig20_model_comparison.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(PAPER, "Fig20_model_comparison.pdf"), bbox_inches="tight")
plt.close(fig)

# ================= Fig21: misclassified spectra vs class means =================
target = "Cartilage"
mis = np.where((y == target) & (oof_main != target))[0]
mean_true = Xp[y == target].mean(0)
if len(mis) == 0:
    fig, ax = plt.subplots(figsize=(6.0, 2.5))
    ax.axis("off")
    ax.text(0.5, 0.5, f"No misclassified {EN[target]} spectra in 10-fold OOF predictions",
            ha="center", va="center", fontsize=10)
    fig.suptitle(f"Misclassified {EN[target].lower()} spectra (n=0) vs class mean spectra", fontsize=10)
else:
    ncol = min(5, len(mis))
    nrow = int(np.ceil(len(mis) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.2 * ncol + 0.5, 2.1 * nrow),
                             sharex=True, squeeze=False)
    axes = axes.ravel()
    for k, idx in enumerate(mis):
        ax = axes[k]
        pc = oof_main[idx]
        ax.plot(wn, Xp[y == pc].mean(0), lw=1.0, ls="--", color="#78909c", label="pred-class mean")
        ax.plot(wn, mean_true, lw=1.4, color="#c0392b", label=f"{EN[target].lower()} mean")
        ax.plot(wn, Xp[idx], lw=0.8, color="#212121", alpha=0.9, label="this spectrum")
        ax.set_xlim(800, 1800)
        ax.set_title(f"true: {EN[target]} -> pred: {EN[pc]}", fontsize=7.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=6)
        if k % ncol != 0:
            ax.set_yticklabels([])
        else:
            ax.set_ylabel("Intensity", fontsize=7)
    for k in range(len(mis), len(axes)):
        axes[k].axis("off")
    axes[0].legend(fontsize=6, frameon=False, loc="upper right")
    fig.suptitle(f"Misclassified {EN[target].lower()} spectra (n={len(mis)}) vs class mean spectra", fontsize=10)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(os.path.join(PAPER, "Fig21_misclassified_spectra.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(PAPER, "Fig21_misclassified_spectra.pdf"), bbox_inches="tight")
plt.close(fig)

# ================= Fig22: two-model conflict quadrant =================
# P holds one-vs-rest PLS-DA classification scores (softmax-transformed PLS regression
# scores used as ranking scores, not calibrated probabilities).
P = np.zeros((n, K))
for j, c in enumerate(cats):
    yb = (y == c).astype(int)
    for tr, te in skf.split(Xp, yb):
        m = clone(binary[c])
        m.fit(Xp[tr], yb[tr])
        P[te, j] = m.predict_proba(Xp[te])[:, 1]
bin_pred = np.array([cats[i] for i in P.argmax(1)])

if hasattr(final, "decision_function"):
    dec = cross_val_predict(final, Xp, yc, cv=skf, method="decision_function")
    dec = np.asarray(dec)
    if dec.ndim == 1:
        dec = np.column_stack([-dec, dec])
    srt = np.sort(dec, axis=1)
    margin = srt[:, -1] - srt[:, -2]
    margin_label = f"{K}-class model margin (top1 - top2 decision value)"
elif hasattr(final, "predict_proba"):
    proba_oof = np.asarray(cross_val_predict(final, Xp, yc, cv=skf, method="predict_proba"))
    srt = np.sort(proba_oof, axis=1)
    margin = srt[:, -1] - srt[:, -2]
    margin_label = f"{K}-class model margin (top1 - top2 predicted score)"
else:
    raise TypeError("Final model provides neither decision_function nor predict_proba; "
                    "cannot compute the two-model margin.")

maxp = P.max(1)
agree = bin_pred == oof_main

groups4 = {
    "agree": agree,
    "conflict_main_right": (~agree) & (oof_main == y),
    "conflict_bin_right": (~agree) & (bin_pred == y) & (oof_main != y),
    "both_wrong": (~agree) & (oof_main != y) & (bin_pred != y),
}
colmap = {"agree": ("#90a4ae", "Models agree"),
          "conflict_main_right": ("#e6a23c", f"Conflict: {K}-class right"),
          "conflict_bin_right": ("#8e6bbf", "Conflict: one-vs-rest right"),
          "both_wrong": ("#c0392b", "Conflict: both wrong")}

fig, ax = plt.subplots(figsize=(6.8, 4.6))
for k, msk in groups4.items():
    ax.scatter(margin[msk], maxp[msk], s=16, color=colmap[k][0], alpha=0.75,
               edgecolors="none", label=f"{colmap[k][1]} (n={int(msk.sum())})")
ax.axvline(0, color="k", lw=0.7, ls="--")
ax.axhline(1.0 / K, color="k", lw=0.7, ls=":")
ax.set_xlabel(margin_label)
ax.set_ylabel("One-vs-rest max PLS-DA score (softmax)")
ax.set_title("Hard-sample map: where the two models disagree (OOF)")
ax.legend(frameon=False, fontsize=7, loc="upper left")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
fig.tight_layout()
fig.savefig(os.path.join(PAPER, "Fig22_hard_sample_map.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(PAPER, "Fig22_hard_sample_map.pdf"), bbox_inches="tight")
plt.close(fig)

R = {"model_compare": res,
     "misclass_n": int(len(mis)),
     "conflict": {k: int(v.sum()) for k, v in groups4.items()}}
with open(os.path.join(OUT_DIR, "fig_model_results.json"), "w", encoding="utf-8") as f:
    json.dump(R, f, ensure_ascii=False, indent=2)
print("done B")
