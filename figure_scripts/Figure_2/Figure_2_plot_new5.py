# -*- coding: utf-8 -*-
"""Additional paper figures (English publication style, 300 dpi PNG + vector PDF):
  Fig7  Per-class precision / recall / F1-score comparison
  Fig8  Precision-recall curves of the one-vs-rest classifiers (with AP; PLS-DA scores)
  Fig9  Distribution of key Raman bands across the classes
  Fig10 Spectral similarity heatmap of the class mean spectra (hierarchical clustering)
  Fig11 Performance stability under repeated stratified CV
Outputs are written to output/figures.

This entry script calls the shared implementation in src/plot_new5.py. The original
Figure_2 and Figure_3 copies were identical; both entry names are kept as thin wrappers.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.plot_new5 import main  # noqa: E402

if __name__ == "__main__":
    main()
