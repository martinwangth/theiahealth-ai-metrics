"""Stratification + ID/category helpers and shared constants.

Canonical, gap-free strata (matching the frozen test-set distribution sheet):
  * Age:      <40 / 40-49 / 50-59 / 60-69 / 70+ (half-open; edges open-ended)
  * CAC-DRS:  0 / 1-99 / 100-299 / >=300
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Vessel label scheme used by CAC GT and prediction masks.
VESSEL_LABELS = {1: "LAD", 2: "LCX", 3: "RCA", 4: "LM"}
FG_LABELS = [1, 2, 3, 4]
N_CLASSES = 5  # background + 4 vessels

CAC_DRS_ORDER = ["CAC-DRS-0", "CAC-DRS-1", "CAC-DRS-2", "CAC-DRS-3"]
AGE_BINS = ["<40", "40-49", "50-59", "60-69", "70+"]
RACE_LEVELS = ["Chinese", "Indian", "Malay", "Others"]

# (display name, dataframe column, fixed level order or None for data-driven)
STRATA = [
    ("Age", "age_group", AGE_BINS),
    ("Sex", "sex_group", ["M", "F"]),
    ("Race", "race_group", RACE_LEVELS),
    ("Severity", "severity_group", CAC_DRS_ORDER),
    ("Scanner", "scanner_group", None),
    ("Center", "center_group", None),
]


def age_group(age) -> str | float:
    try:
        a = float(age)
    except (TypeError, ValueError):
        return np.nan
    if a < 40:
        return "<40"
    if a < 50:
        return "40-49"
    if a < 60:
        return "50-59"
    if a < 70:
        return "60-69"
    return "70+"


def normalize_race(race) -> "str | float":
    """Normalize a free-text Race string to one of {Chinese, Malay, Indian, Others}.

    Missing values (None / NaN / blank / "unknown") return NaN so they are
    excluded from race-stratified analyses (the CIP separately reports an
    "Unknown" demographic bucket; do not bias "Others" with missing data).
    """
    if race is None:
        return np.nan
    if isinstance(race, float) and not np.isfinite(race):
        return np.nan
    if not isinstance(race, str):
        return "Others"
    r = race.strip().lower()
    if r in ("", "nan", "none", "unknown", "n/a"):
        return np.nan
    return {"chinese": "Chinese", "malay": "Malay", "indian": "Indian"}.get(r, "Others")


def cac_drs(score) -> str | float:
    """Canonical CAC-DRS category from an Agatston score: 0 / 1-99 / 100-299 / >=300."""
    try:
        s = float(score)
    except (TypeError, ValueError):
        return np.nan
    if s <= 0:
        return "CAC-DRS-0"
    if s <= 99:
        return "CAC-DRS-1"
    if s <= 299:
        return "CAC-DRS-2"
    return "CAC-DRS-3"


def sanitize_id(x) -> str:
    return "".join(ch for ch in str(x) if ch.isalnum()).upper()


def clean_cat(series: pd.Series) -> pd.Series:
    """Stripped string category; blanks / 'nan' / 'none' -> NaN (excluded from strata)."""
    s = series.astype(str).str.strip()
    return s.where(~s.str.lower().isin(["nan", "none", ""]), np.nan)
