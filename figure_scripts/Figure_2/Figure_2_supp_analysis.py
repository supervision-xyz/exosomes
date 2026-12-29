# -*- coding: utf-8 -*-
"""Supplementary analyses for the six-class exosome/tissue-origin Raman model:
A. Group-aware cross-validation by source (sensitivity analysis; compare with stratified KFold)
B. Between-class differences and effect sizes at key Raman peaks (Hedges' g)
C. z-score heatmap of the top-30 discriminative bands
D. Band-subset comparison (full spectrum / fingerprint / amide / C-H / Phe regions)
E. Cross-check between the main model (SVM) and binary models (one-vs-rest PLS-DA) + conflict cohort
Results are written to output/results and figures to output/figures.

This entry script calls the shared implementation in src/supp_analysis.py. The original
Figure_2 and Figure_4 copies were identical; both entry names are kept as thin wrappers.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.supp_analysis import main  # noqa: E402

if __name__ == "__main__":
    main()
