# -*- coding: utf-8 -*-
"""Generate the English (Arial) confusion matrix without retraining.

Reuses the saved model bundle and the fixed manifest. The 10-fold stratified CV uses
random_state=SEED (0), matching section E of raman_classifier.py, so the OOF confusion
matrix is identical to the one produced during training.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
import joblib
from src.config import CLASS_ORDER, EN, FIG_DIR, MODEL_DIR, SEED  # noqa: E402
from src.data_loader import load_spectra  # noqa: E402
from src.labels import decode_labels, encode_labels  # noqa: E402
from src.models import PLSDA  # noqa: E402,F401 (required so joblib can deserialize the bundle)
from src.preprocessing import ch_normalize  # noqa: E402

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
bundle = joblib.load(os.path.join(MODEL_DIR, "raman_classifier.joblib"))
final = bundle["model"]
oof = decode_labels(cross_val_predict(
    final, Xp, encode_labels(y), cv=StratifiedKFold(10, shuffle=True, random_state=SEED)))
cm = confusion_matrix(y, oof, labels=cats)
acc = accuracy_score(y, oof)

fig, ax = plt.subplots(figsize=(6.5, 5.6))
im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max())
ax.set_xticks(range(len(cats)))
ax.set_xticklabels([EN[c] for c in cats], rotation=30, ha="right")
ax.set_yticks(range(len(cats)))
ax.set_yticklabels([EN[c] for c in cats])
for i in range(len(cats)):
    for j in range(len(cats)):
        ax.text(j, i, cm[i, j], ha="center", va="center",
                color="white" if cm[i, j] > cm.max() * 0.55 else "black", fontsize=11)
ax.set_xlabel("Predicted class")
ax.set_ylabel("True class")
ax.set_title(f"Confusion matrix (10-fold OOF, accuracy {acc*100:.1f}%)")
fig.colorbar(im, ax=ax)
fig.tight_layout()
os.makedirs(MODEL_DIR, exist_ok=True)
fig.savefig(os.path.join(MODEL_DIR, "confusion_matrix.png"), dpi=200)
PAPER = FIG_DIR
os.makedirs(PAPER, exist_ok=True)
fig.savefig(os.path.join(PAPER, "Fig4_confusion_matrix.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(PAPER, "Fig4_confusion_matrix.pdf"), bbox_inches="tight")
plt.close(fig)
print(f"English confusion matrix saved | accuracy={acc*100:.1f}% | cm shape={cm.shape}")
