# -*- coding: utf-8 -*-
"""One-click reproduction entry point.

Runs the fixed-manifest preparation (only if manifest.csv is missing or
--prepare-manifest is given), the model training script, and every unique
Figure 2-5 script in dependency order. Duplicate wrapper scripts
(Figure_3/Figure_3_plot_new5.py, Figure_4/Figure_4_supp_analysis.py) are not
run separately because they call the same shared implementations and write
the same outputs.

Usage:
    python run_all.py
    python run_all.py --prepare-manifest
    python run_all.py --list
"""
import argparse
import os
import subprocess
import sys
import time

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
from src.config import MANIFEST  # noqa: E402

STEPS = [
    ("Train main model and binary PLS-DA models", "raman_classifier.py"),
    ("Figure 2 core panels (workflow, mean spectra, PCA, misclassification focus)", "Figure_2/Figure_2_plot_paper_figs.py"),
    ("Figures 7-11 (class metrics, PR curves, band distributions, similarity, CV stability)", "Figure_2/Figure_2_plot_new5.py"),
    ("Supplementary analyses (group CV, effect sizes, top-30 bands, band subsets, dual-model cross-check)", "Figure_2/Figure_2_supp_analysis.py"),
    ("Confusion matrix panel", "Figure_3/Figure_3_plot_confusion_en.py"),
    ("One-vs-rest PLS-DA scores and ROC (Figure 4a/4b)", "Figure_3/Figure_3_plot_fig4.py"),
    ("Model comparison, misclassified spectra, hard-sample map (Figures 20-22)", "Figure_3/Figure_3_fig_model.py"),
    ("Spectral panels (annotated mean spectra, peak raincloud, ratio indicators)", "Figure_4/Figure_4_fig_spectral.py"),
    ("PLS-DA VIP plot", "Figure_4/Figure_4_plot_extra_figs.py"),
    ("Within-class deviation analysis and figures (Figure 5)", "Figure_5/Figure_5_plot_within_class_deviation.py"),
]


def run_script(script, label):
    path = os.path.join(BASE, script)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Script not found: {path}")
    print(f"\n===== {label} =====")
    print(f"$ {sys.executable} {script}")
    t0 = time.time()
    subprocess.run([sys.executable, path], cwd=BASE, check=True)
    print(f"----- finished in {time.time() - t0:.1f}s -----")


def main():
    parser = argparse.ArgumentParser(description="Run the full analysis and figure pipeline.")
    parser.add_argument("--prepare-manifest", action="store_true",
                        help="Regenerate manifest.csv with prepare_manifest.py even if it exists")
    parser.add_argument("--list", action="store_true", help="List pipeline steps and exit")
    args = parser.parse_args()

    if args.list:
        for i, (label, script) in enumerate(STEPS, start=1):
            print(f"{i:2d}. {script:<55} {label}")
        return

    if args.prepare_manifest or not os.path.isfile(MANIFEST):
        if not args.prepare_manifest and not os.path.isfile(MANIFEST):
            print(f"Manifest not found ({MANIFEST}); running prepare_manifest.py first.")
        run_script("prepare_manifest.py", "Prepare fixed manifest.csv")
    else:
        print(f"Using existing manifest: {MANIFEST}")

    for label, script in STEPS:
        run_script(script, label)

    print("\nAll steps completed successfully.")
    print("Outputs: model_output/, output/figures/, output/results/, output/figure5/")


if __name__ == "__main__":
    main()
