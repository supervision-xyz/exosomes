# -*- coding: utf-8 -*-
"""Project-wide paths, constants and class-label mappings."""
import os

# Project root (parent of src/)
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data root. Raw data are not distributed with the repository.
DATA_ROOT = os.environ.get("EXO_DATA_ROOT", os.path.join(BASE, "data"))
ROOT = os.path.join(DATA_ROOT, "按大类归类")
NEW_DIR = os.path.join(DATA_ROOT, "成像拆分单谱")
CORR_DIR = os.path.join(DATA_ROOT, "当前分析集_300条光谱", "光谱_基线校正")
LEGACY_MANIFEST = os.path.join(DATA_ROOT, "当前分析集_300条光谱_清单_基线校正.csv")
MANIFEST = os.environ.get("EXO_MANIFEST", os.path.join(DATA_ROOT, "manifest.csv"))

# Output locations
MODEL_DIR = os.path.join(BASE, "model_output")
OUT = MODEL_DIR  # backwards-compatible alias
FIG_DIR = os.path.join(BASE, "output", "figures")
RESULT_DIR = os.path.join(BASE, "output", "results")
FIG5_DIR = os.path.join(BASE, "output", "figure5")

# Reproducibility and preprocessing constants
SEED = 0
WN_LO, WN_HI = 400.0, 3000.0
CH_LO, CH_HI = 2850.0, 3000.0
N_TOTAL = 300
N_CLASSES = 6
N_PER_CLASS = 50
N_POINTS = 739
N_CORRECTED = 72

# Canonical class order used in all paper figures (raw sorted order mapped to English)
CLASS_ORDER = ["NK", "Fibroblast", "Hair follicle", "Adipose", "Umbilical cord", "Cartilage"]

# Raw class labels (used by the original data folders) -> English display labels
# Only the six paper classes are mapped. Skin imaging splits are merged into Fibroblast
# (see EXTRA_MAP), so "皮肤" is intentionally not a separate display class.
RAW_TO_EN = {
    "NK": "NK",
    "成纤维": "Fibroblast",
    "毛囊": "Hair follicle",
    "脂肪": "Adipose",
    "脐带": "Umbilical cord",
    "软骨": "Cartilage",
}
# English display labels -> raw class folder names
EN_TO_RAW = {
    "NK": "NK",
    "Fibroblast": "成纤维",
    "Hair follicle": "毛囊",
    "Adipose": "脂肪",
    "Umbilical cord": "脐带",
    "Cartilage": "软骨",
}
# Mapping that works for both raw and English keys (identity for English labels)
EN = {**RAW_TO_EN, **{c: c for c in CLASS_ORDER}}

# Imaging-split sample folder -> raw class folder (data-preparation mapping)
EXTRA_MAP = {
    "1-脐带外泌体": "脐带", "2-NK外泌体": "NK", "5-软骨MSC外泌体": "软骨",
    "7-毛囊MSC外泌体": "毛囊", "NK7.17": "NK", "成纤维-糖": "成纤维",
    "成纤维1": "成纤维", "毛囊-糖": "毛囊", "脐带干细胞-糖": "脐带",
    "脐带干细胞-盐水": "脐带", "软骨85": "软骨", "软骨干细胞-糖": "软骨",
    "脂肪1-85": "脂肪", "脂肪2-85": "脂肪", "脂肪4-260928": "脂肪",
    # Skin imaging split - skin has been merged into the fibroblast broad class
    "皮肤Image": "成纤维", "皮肤Image2": "成纤维",
    "皮肤Image4": "成纤维", "皮肤Image5": "成纤维",
}

MANIFEST_FIELDS = [
    "spectrum_id",
    "class_label",
    "acquisition_unit_id",
    "data_source",
    "relative_path",
    "baseline_corrected",
]
