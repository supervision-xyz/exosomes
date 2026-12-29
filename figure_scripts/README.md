# Exosome Raman Spectroscopy — Six-Class Classification and Figure Reproduction

Analysis, model-training and figure-generation scripts for the manuscript on Raman
spectroscopy-based tissue/cell-of-origin classification of exosome samples
(six broad classes: NK, Fibroblast, Hair follicle, Adipose, Umbilical cord, Cartilage).

The repository contains the main model script (`raman_classifier.py`), the shared
`src/` package, the panel-level scripts for Figures 2–5, example data and unit tests.

> Paper title, author list and citation metadata are not included in this code package;
> add them (and a `LICENSE` / `CITATION.cff`) after author and institutional authorization.
> Raw spectra, internal acquisition identifiers, patient information and trained model
> files are not distributed with the repository.

Note: raw data directory names, input CSV column names and raw class labels are in Chinese.
These identifiers are kept unchanged in the code so that the scripts work directly with the
original dataset; all generated text, labels, outputs and documentation are in English.

## Repository layout

```
.
├── raman_classifier.py              Main model training, OOF evaluation and binary PLS-DA
├── prepare_manifest.py              Build the fixed manifest.csv from legacy manifest / raw pools
├── run_all.py                       One-click end-to-end runner
├── requirements.txt                 Verified dependency versions
├── .gitignore
├── src/
│   ├── config.py                    Paths, SEED, class mapping, constants
│   ├── data_loader.py               Manifest loading, validation and spectrum loading
│   ├── preprocessing.py             C-H peak normalization and first derivative
│   ├── models.py                    PLSDA class and candidate pipelines
│   ├── evaluation.py                Safe metrics and binary baselines
│   ├── plotting.py                  Guarded KDE helper
│   ├── plot_new5.py                 Shared implementation of Figures 7–11
│   └── supp_analysis.py             Shared implementation of supplementary analyses
├── Figure_2/
│   ├── Figure_2_plot_paper_figs.py  Workflow, mean spectra, PCA, misclassification focus
│   ├── Figure_2_plot_new5.py        Wrapper for src/plot_new5.py
│   └── Figure_2_supp_analysis.py    Wrapper for src/supp_analysis.py
├── Figure_3/
│   ├── Figure_3_plot_confusion_en.py  OOF confusion matrix
│   ├── Figure_3_plot_fig4.py        One-vs-rest PLS-DA scores and ROC
│   ├── Figure_3_fig_model.py        Model comparison, misclassified spectra, hard-sample map
│   └── Figure_3_plot_new5.py        Wrapper for src/plot_new5.py (identical to Figure_2 copy)
├── Figure_4/
│   ├── Figure_4_fig_spectral.py     Mean spectra, η² peaks, raincloud, band-mean ratios
│   ├── Figure_4_plot_extra_figs.py  PLS-DA VIP curves and heatmap
│   └── Figure_4_supp_analysis.py    Wrapper for src/supp_analysis.py (identical to Figure_2 copy)
├── Figure_5/
│   └── Figure_5_plot_within_class_deviation.py  Within-class deviation analysis
├── data_example/
│   ├── manifest_example.csv         Synthetic manifest schema example (6 rows)
│   └── example_spectrum.txt         Synthetic two-column spectrum example
└── tests/
    ├── test_data_loader.py          Manifest/spectrum validation and preprocessing tests
    └── test_models.py               PLSDA, pipelines, metrics and KDE tests
```

The original `Figure_2/Figure_2_plot_new5.py` and `Figure_3/Figure_3_plot_new5.py`
were identical, as were `Figure_2/Figure_2_supp_analysis.py` and
`Figure_4/Figure_4_supp_analysis.py`. The implementations now live once in
`src/plot_new5.py` and `src/supp_analysis.py`; the entry scripts are thin wrappers that
produce the same outputs. `run_all.py` runs each shared implementation once.

## Requirements

Verified with Python 3.10.10 on Windows and the versions pinned in `requirements.txt`:

```bash
pip install -r requirements.txt
```

Key versions: numpy 2.2.6, scipy 1.15.3, scikit-learn 1.7.2, matplotlib 3.10.9,
pandas 2.3.3, seaborn 0.13.2, joblib 1.6.0, Pillow 12.3.0.

`src/models.py` defines `PLSDA` as a scikit-learn `ClassifierMixin`/`BaseEstimator`
subclass, so `clone`, `cross_val_predict`, `predict_proba` and joblib serialization work
without relying on the class being defined in `__main__`.

## Data layout and `EXO_DATA_ROOT`

Raw spectra are not included. Place the data under a data root and point `EXO_DATA_ROOT`
to it (defaults to `./data`):

```
<EXO_DATA_ROOT>/
├── manifest.csv                                  Fixed 300-spectrum manifest (created by prepare_manifest.py)
├── 按大类归类/<raw_class>/*.txt                   Pool A raw spectra (228 spectra)
├── 成像拆分单谱/<imaging_folder>/*.txt            Pool B imaging-split spectra (72 spectra)
├── 当前分析集_300条光谱/光谱_基线校正/<raw_class>/*.txt   Baseline-corrected spectra used for analysis (300)
└── 当前分析集_300条光谱_清单_基线校正.csv         Legacy per-spectrum manifest (optional input)
```

Environment variable examples:

```bash
# Linux / macOS
export EXO_DATA_ROOT=/path/to/data

# Windows CMD
set EXO_DATA_ROOT=D:\path\to\data

# Windows PowerShell
$env:EXO_DATA_ROOT = "D:\path\to\data"
```

### Spectrum TXT format

Each spectrum is a two-column whitespace-delimited text file (no header required):

- column 1: Raman shift (cm⁻¹), strictly increasing;
- column 2: intensity (finite values, not all zero, positive maximum in the C-H region).

The analysis crops 400–3000 cm⁻¹ (739 points in the paper dataset) and normalizes by the
maximum intensity in the C-H stretching region 2850–3000 cm⁻¹. Wavenumber axes of all
spectra must match point-by-point.

### Fixed manifest (`manifest.csv`)

All training and plotting scripts read the same fixed manifest. Columns:

| Column | Meaning |
| --- | --- |
| `spectrum_id` | Unique identifier, e.g. `NK/NK717-Spectrum1` |
| `class_label` | One of `NK`, `Fibroblast`, `Hair follicle`, `Adipose`, `Umbilical cord`, `Cartilage` |
| `acquisition_unit_id` | Acquisition unit / imaging folder identifier |
| `data_source` | `A` (raw pool, unchanged) or `B` (imaging-split, baseline-corrected) |
| `relative_path` | Path relative to the baseline-corrected spectra directory |
| `baseline_corrected` | `true` for Pool B, `false` for Pool A |

Generate the manifest (either from the legacy analysis-set CSV or from balanced sampling of
the raw pools):

```bash
python prepare_manifest.py
# or specify paths explicitly
python prepare_manifest.py --data-root /path/to/data --out /path/to/manifest.csv
```

Validation checks 300 spectra, 6 classes × 50 spectra, 72 baseline-corrected spectra,
unique IDs/paths, class-folder consistency, missing files, malformed files, wavenumber
consistency, non-finite values, all-zero spectra and invalid C-H normalization
denominators. Missing baseline-corrected files raise an error; there is no silent fallback
to raw data. Duplicate spectra are reported as a warning and retained (the paper dataset
contains one known duplicate pair: `Adipose/脂肪2-85-Spectrum4.txt` and
`Adipose/脂肪2-85-Spectrum6.txt`; verify before public release).

`data_example/` contains a synthetic spectrum and a synthetic 6-row manifest illustrating
the schema; it is not the analysis dataset and does not pass the 300-spectrum validation.

## Running the pipeline

Set `EXO_DATA_ROOT`, then either run everything with:

```bash
python run_all.py
# regenerate manifest.csv first:
python run_all.py --prepare-manifest
# show the step order:
python run_all.py --list
```

or run scripts individually in this order:

```bash
python prepare_manifest.py                       # only if manifest.csv does not exist yet
python raman_classifier.py
python Figure_2/Figure_2_plot_paper_figs.py
python Figure_2/Figure_2_plot_new5.py
python Figure_2/Figure_2_supp_analysis.py
python Figure_3/Figure_3_plot_confusion_en.py
python Figure_3/Figure_3_plot_fig4.py
python Figure_3/Figure_3_fig_model.py
python Figure_4/Figure_4_fig_spectral.py
python Figure_4/Figure_4_plot_extra_figs.py
python Figure_5/Figure_5_plot_within_class_deviation.py
```

`Figure_3/Figure_3_plot_new5.py` and `Figure_4/Figure_4_supp_analysis.py` are optional
duplicate entry points that call the same shared code as their counterparts.

### Output directories

- `model_output/`: `raman_classifier.joblib`, `model_info.json`, `oof_predictions.tsv`,
  `confusion_matrix.npy`, `class_centroids.npy`, `wavenumbers.npy` and overview PNGs
- `output/figures/`: panel figures (PNG + PDF/SVG)
- `output/results/`: supplementary result tables (JSON/TXT)
- `output/figure5/`: within-class deviation CSVs, figures and `within_class_deviation_README.txt`

## Analysis protocol

- Dataset: 300 single spectra from 6 source classes, 50 spectra per class (each spectrum
  corresponds to one independent source per the study definition). Pool A = 228 spectra
  used as-is; Pool B = 72 imaging-split spectra that were baseline-corrected before
  analysis. The baseline-correction algorithm itself is not part of this code package;
  inputs are the preprocessed baseline-corrected spectra.
- Preprocessing: crop 400–3000 cm⁻¹ (739 points); normalize by the C-H peak maximum
  (2850–3000 cm⁻¹); no baseline subtraction. All figures label this as
  **C-H peak-normalized intensity**. Unit-vector L2 normalization is retained only where
  explicitly used for cosine/angle and unit-vector Euclidean distance in Figure 5.
- Main model: SVM (RBF kernel, C=100, gamma='scale') + StandardScaler + 30-dim PCA
  (`SVM-PCA30`), selected from candidate pipelines by repeated stratified CV
  (5-fold × 6 repeats, `SEED = 0`).
- Evaluation: 10-fold stratified OOF CV (`random_state=0`), repeated stratified CV
  stability, nested CV (inner 5-fold / outer 10-fold) as a supplementary estimate, and
  group-aware CV by acquisition unit as a sensitivity analysis. Model and hyperparameter
  selection used cross-validation results, so ordinary OOF performance is not a fully
  unbiased independent validation; nested CV is provided as a supplementary estimate.
- Binary models: one-vs-rest PLS-DA per class (50 positive / 250 negative spectra).
  `predict_proba` returns a softmax transform of PLS regression scores: these are
  **PLS-DA classification scores** used for ranking (ROC/PR/AUC/AP), not calibrated
  probabilities. Baselines: balanced accuracy 50%, majority-class accuracy 83.33%,
  PR no-skill baseline = prevalence 16.67%.
- Figure 5 within-class deviation: leave-one-out class reference centre, spectral angle,
  Pearson r, unit-vector Euclidean distance, and PCA(5) + Ledoit-Wolf shrinkage
  Mahalanobis T². Unit-vector Euclidean distance and spectral angle are mathematically
  related and are not independent lines of evidence. The 2.5th–97.5th percentile interval
  is the empirical distribution interval of the current dataset; bootstrap intervals are
  descriptive and share the same LOO reference data, so they are not fully independent
  external validation.
- Class order: `NK`, `Fibroblast`, `Hair follicle`, `Adipose`, `Umbilical cord`,
  `Cartilage`; class counts and titles are generated dynamically from the data.
  For cross-validation splits, labels are encoded as integer codes in this class order
  (`src/labels.py`) before calling `StratifiedKFold`/`cross_val_predict`. This preserves
  the original fold assignment of the Chinese-label analysis (scikit-learn sorts class
  labels internally; alphabetical sorting of English labels would otherwise change the
  folds) while all outputs remain in English.

### Verified reproduction run

With the pinned environment, the fixed manifest (300 spectra, 72 baseline-corrected) and
`SEED = 0`, the verified run gives:

- Main model `SVM-PCA30`: repeated 5-fold × 6 CV accuracy 85.0% ± 4.71; 10-fold OOF
  accuracy 85.33% (256/300), balanced accuracy 85.33%; nested CV accuracy 84.67%.
- One-vs-rest PLS-DA OOF AUC: NK 0.999, Fibroblast 0.806, Hair follicle 0.964,
  Adipose 0.913, Umbilical cord 0.942, Cartilage 0.904.
- PR average precision: NK 0.996, Fibroblast 0.513, Hair follicle 0.824, Adipose 0.582,
  Umbilical cord 0.756, Cartilage 0.532.
- Key effect size: NK Amide III (~1240 cm⁻¹) Hedges' g = 2.11.
- Warnings printed during the run: one retained duplicate spectrum pair
  (`Adipose/脂肪2-85-Spectrum4.txt` == `Adipose/脂肪2-85-Spectrum6.txt`), and for the
  Amide I / Amide III ratio 18 spectra have a non-positive band-mean denominator (ratios
  retained and flagged in `fig_spectral_results.json`; the y-axis is cropped to the
  1st–99th percentile).

The original 85.33% OOF result is reproduced exactly; the confusion matrix and per-class
metrics also match the archived baseline-corrected run.

## Script-to-panel mapping

| Script | Main outputs | Paper panel (per project notes) |
| --- | --- | --- |
| `raman_classifier.py` | `model_output/*`, `confusion_matrix.png`, `class_mean_spectra.png`, `PCA_scatter.png`, `model_performance_comparison.png`, `binary_classifier_performance.png` | Model training / supporting panels |
| `Figure_2/Figure_2_plot_paper_figs.py` | `Fig1_workflow`, `Fig2_mean_spectra`, `Fig3_pca`, `Fig5_misclass` | Fig 2a; supporting workflow/PCA/misclassification panels |
| `Figure_2/Figure_2_plot_new5.py` | `Fig7_class_metrics`, `Fig8_pr_curves`, `Fig9_band_distribution`, `Fig10_similarity_heatmap`, `Fig11_cv_stability` | Fig 3b, 3g; Fig 2c; supporting panels |
| `Figure_2/Figure_2_supp_analysis.py` | `Fig12_top_bands_heatmap`, `Fig13_band_subset`, `Fig14_dual_model`, `Fig15_difference_spectra`; `supp_results.*` | Fig 2f, 4d; supporting panels |
| `Figure_3/Figure_3_plot_confusion_en.py` | `Fig4_confusion_matrix` | Fig 3a |
| `Figure_3/Figure_3_plot_fig4.py` | `Fig4a_scores`, `Fig4b_roc` | Fig 3e, 3f |
| `Figure_3/Figure_3_fig_model.py` | `Fig20_model_comparison`, `Fig21_misclassified_spectra`, `Fig22_hard_sample_map` | Fig 3c/d, 3h; supporting hard-sample map |
| `Figure_4/Figure_4_fig_spectral.py` | `Fig12_mean_spectra_annotated`, `Fig17_peak_raincloud`, `Fig18_ratio_indicators` | Fig 4a/b, 4c; supporting ratio panel |
| `Figure_4/Figure_4_plot_extra_figs.py` | `Fig6_vip` | Fig 4e/f |
| `Figure_5/Figure_5_plot_within_class_deviation.py` | `FigR1`–`FigR4`, CSVs | Fig 5a–i |

## Tests

Run the unit tests (no real data required):

```bash
python -m unittest discover -s tests -v
```

The tests cover manifest validation (counts, duplicates, class labels, correction flags),
spectrum loading errors (missing files, wavenumber mismatch, wrong point count, NaN,
all-zero spectra, invalid C-H denominator), duplicate-spectrum warnings, C-H normalization,
PLSDA clone/CV/joblib round-trip for binary and multiclass tasks, metric helpers and KDE
guards.

## Code availability and license

This repository provides the analysis and figure-generation code only. Raw spectra,
internal acquisition identifiers, patient information and trained model files are not
publicly distributed. A `LICENSE` and `CITATION.cff` should be added after confirmation by
the authors and the relevant institution/company.
