"""Dataset-style summary CSVs for the HSA submission spreadsheet.

These mirror the wide ``DATASE~4-xls.md`` (CAC + EAT, "Dataset" half) so the
submission tables can be copy-pasted from the produced CSVs. Each helper returns
one tidy CSV per concern (stratified stats, voxel confusion, severity confusion,
demographics, study totals) — easier to copy than a single mega-row.

Inputs are the per-case frames already produced by ``cac.py``/``eat.py``:

  CAC:
    per_case (multiclass_dice, binary_dice, kappa_binary, kappa_multiclass_all,
              kappa_multiclass_fg)
    scores   (GT_TOTAL, PRED_TOTAL, gt_severity, pred_severity,
              <strata>_group columns from meta.csv)

  EAT:
    per_case (dice, kappa_binary, gt_eat_vol_cm3, pred_eat_vol_cm3)
    meta     (<strata>_group columns)

All percentage-scale columns are scaled ×100 with 2 decimals so the values land
in the same units the spreadsheet displays.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .stats import bootstrap_kappa_ci, fmt_ci, icc_2_1, mean_ci_t
from .strata import CAC_DRS_ORDER, STRATA, VESSEL_LABELS


# --------------------------------------------------------------------------- #
# Formatting helpers
# --------------------------------------------------------------------------- #
def _pct(x, nd: int = 2):
    """100·x rounded to nd decimals; NaN passthrough."""
    return round(float(x) * 100, nd) if np.isfinite(x) else np.nan


def _sd_pct(values, nd: int = 2):
    v = pd.Series(values, dtype="float64").dropna()
    if v.size < 2:
        return np.nan
    return round(float(v.std(ddof=1)) * 100, nd)


def _ci_pct(lo, hi, nd: int = 2) -> str:
    return fmt_ci(lo, hi, scale=100, nd=nd)


# --------------------------------------------------------------------------- #
# CAC stratified summary table (the "Dataset / CALCIUM" half of the sheet)
# --------------------------------------------------------------------------- #
CAC_STAT_COLUMNS = [
    "Category", "Subcategory", "N",
    "Binary_Dice_pct", "Binary_Dice_95CI_pct", "Binary_Dice_STD_pct",
    "Binary_Kappa_pct", "Binary_Kappa_95CI_pct",
    "ICC_AgatstonTotal_pct", "ICC_AgatstonTotal_95CI_pct",
    "Kappa_voxel_all_pct", "Kappa_voxel_all_95CI_pct",
    "Kappa_voxel_fg_pct", "Kappa_voxel_fg_95CI_pct",
    "CACDRS_kappa_qw_pct", "CACDRS_kappa_qw_95CI_pct",
]


def _cac_row(category: str, subcat, sub: pd.DataFrame) -> dict:
    n = len(sub)
    _, bn, bn_lo, bn_hi = mean_ci_t(sub["binary_dice"])
    _, kb, kb_lo, kb_hi = mean_ci_t(sub["kappa_binary"])
    _, ka, ka_lo, ka_hi = mean_ci_t(sub["kappa_multiclass_all"])
    _, kf, kf_lo, kf_hi = mean_ci_t(sub["kappa_multiclass_fg"])
    icc = icc_2_1(sub["GT_TOTAL"], sub["PRED_TOTAL"]) if "GT_TOTAL" in sub.columns else \
        {"icc": np.nan, "lo": np.nan, "hi": np.nan}
    if "gt_severity" in sub.columns and sub["gt_severity"].notna().sum() >= 2:
        kdrs, kdrs_ci = bootstrap_kappa_ci(
            sub["gt_severity"].to_numpy(), sub["pred_severity"].to_numpy(),
            labels=CAC_DRS_ORDER, weights="quadratic")
    else:
        kdrs, kdrs_ci = (np.nan, (np.nan, np.nan))
    return {
        "Category": category, "Subcategory": subcat, "N": n,
        "Binary_Dice_pct": _pct(bn),
        "Binary_Dice_95CI_pct": _ci_pct(bn_lo, bn_hi),
        "Binary_Dice_STD_pct": _sd_pct(sub["binary_dice"]),
        "Binary_Kappa_pct": _pct(kb),
        "Binary_Kappa_95CI_pct": _ci_pct(kb_lo, kb_hi),
        "ICC_AgatstonTotal_pct": _pct(icc["icc"]),
        "ICC_AgatstonTotal_95CI_pct": _ci_pct(icc["lo"], icc["hi"]),
        "Kappa_voxel_all_pct": _pct(ka),
        "Kappa_voxel_all_95CI_pct": _ci_pct(ka_lo, ka_hi),
        "Kappa_voxel_fg_pct": _pct(kf),
        "Kappa_voxel_fg_95CI_pct": _ci_pct(kf_lo, kf_hi),
        "CACDRS_kappa_qw_pct": _pct(kdrs),
        "CACDRS_kappa_qw_95CI_pct": _ci_pct(kdrs_ci[0], kdrs_ci[1]),
    }


def build_cac_stratified(scores: pd.DataFrame, per_case: pd.DataFrame) -> pd.DataFrame:
    """Wide stats by stratum, mirroring rows S1R4..S1R29 of the spreadsheet."""
    merged = scores.merge(per_case, on="case_id", how="left")
    rows = [_cac_row("ALL", "Total", merged)]
    for category, col, order in STRATA:
        if col not in merged.columns:
            continue
        levels = order if order is not None else \
            sorted(merged[col].dropna().unique().tolist())
        for lvl in levels:
            sub = merged[merged[col] == lvl]
            if len(sub) == 0:
                continue
            rows.append(_cac_row(category, lvl, sub))
    return pd.DataFrame(rows, columns=CAC_STAT_COLUMNS)


# --------------------------------------------------------------------------- #
# EAT stratified summary table
# --------------------------------------------------------------------------- #
EAT_STAT_COLUMNS = [
    "Category", "Subcategory", "N",
    "Dice_pct", "Dice_95CI_pct", "Dice_STD_pct",
    "Kappa_pct", "Kappa_95CI_pct",
    "ICC_volume_pct", "ICC_volume_95CI_pct",
]


def _eat_row(category: str, subcat, sub: pd.DataFrame) -> dict:
    n = len(sub)
    _, d, d_lo, d_hi = mean_ci_t(sub["dice"])
    _, kb, kb_lo, kb_hi = mean_ci_t(sub["kappa_binary"])
    icc = icc_2_1(sub["gt_eat_vol_cm3"], sub["pred_eat_vol_cm3"])

    print("ICC eat :", icc)

    return {
        "Category": category, "Subcategory": subcat, "N": n,
        "Dice_pct": _pct(d),
        "Dice_95CI_pct": _ci_pct(d_lo, d_hi),
        "Dice_STD_pct": _sd_pct(sub["dice"]),
        "Kappa_pct": _pct(kb),
        "Kappa_95CI_pct": _ci_pct(kb_lo, kb_hi),
        "ICC_volume_pct": _pct(icc["icc"]),
        "ICC_volume_95CI_pct": _ci_pct(icc["lo"], icc["hi"]),
    }


def build_eat_stratified(merged: pd.DataFrame) -> pd.DataFrame:
    """Wide stats by stratum, mirroring the EAT half of the spreadsheet."""
    rows = [_eat_row("ALL", "Total", merged)]
    for category, col, order in STRATA:
        if col not in merged.columns:
            continue
        levels = order if order is not None else \
            sorted(merged[col].dropna().unique().tolist())
        for lvl in levels:
            sub = merged[merged[col] == lvl]
            if len(sub) == 0:
                continue
            rows.append(_eat_row(category, lvl, sub))
    return pd.DataFrame(rows, columns=EAT_STAT_COLUMNS)


# --------------------------------------------------------------------------- #
# Demographics breakdown (sample size & percentages per stratum)
# --------------------------------------------------------------------------- #
def build_demographics(meta: pd.DataFrame, present_ids: list[str] | None = None) -> pd.DataFrame:
    """Subject counts per stratum + percentage of total.

    If ``present_ids`` is given, restrict counts to those case ids (lets the CAC
    or EAT pipeline report demographics of the cases that actually contributed
    masks to the metrics). Age/Sex/Race always include an explicit ``Unknown``
    row for CIP demographic reporting; metric stratification remains governed by
    ``STRATA`` and therefore still excludes unknowns from endpoint subgroups.
    """
    df = meta if present_ids is None else meta[meta["case_id"].isin(present_ids)]
    total = len(df)
    rows = [{"Category": "ALL", "Subcategory": "Total",
             "N": total, "Percent": 100.0}]
    unknown_categories = {"Age", "Sex", "Race"}
    for category, col, order in STRATA:
        if col not in df.columns:
            continue
        levels = order if order is not None else             sorted(df[col].dropna().unique().tolist())
        for lvl in levels:
            n = int((df[col] == lvl).sum())
            pct = round(100 * n / total, 2) if total else np.nan
            rows.append({"Category": category, "Subcategory": lvl,
                         "N": n, "Percent": pct})
        if category in unknown_categories and order is not None:
            n = int((~df[col].isin(order)).sum())
            pct = round(100 * n / total, 2) if total else np.nan
            rows.append({"Category": category, "Subcategory": "Unknown",
                         "N": n, "Percent": pct})
    return pd.DataFrame(rows, columns=["Category", "Subcategory", "N", "Percent"])


# --------------------------------------------------------------------------- #
# Confusion matrices as tidy CSVs
# --------------------------------------------------------------------------- #
def voxel_confusion_to_df(
    cm: np.ndarray,
    labels=None,
    normalize: bool = False,
    decimals: int = 2,
) -> pd.DataFrame:
    """
    Convert a voxel confusion matrix to a DataFrame.

    Parameters
    ----------
    cm : np.ndarray
        Confusion matrix (rows=true class, cols=predicted class).
    labels : list[str] | None
        Class labels. If None, uses background + VESSEL_LABELS.
    normalize : bool
        If True, convert each row to percentages that sum to 100.
    decimals : int
        Number of digits after the decimal point.

    Returns
    -------
    pd.DataFrame
    """
    if labels is None:
        labels = ["background"] + [
            VESSEL_LABELS[i] for i in sorted(VESSEL_LABELS)
        ]

    if normalize:
        cm = cm.astype(np.float64)

        row_sums = cm.sum(axis=1, keepdims=True)

        cm = np.divide(
            cm * 100.0,
            row_sums,
            out=np.zeros_like(cm, dtype=np.float64),
            where=row_sums != 0,
        )

        cm = np.round(cm, decimals)

    df = pd.DataFrame(cm, index=labels, columns=labels)
    df.index.name = "True\\Pred"

    return df

def severity_confusion_to_df(cm: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame(cm, index=CAC_DRS_ORDER, columns=CAC_DRS_ORDER)
    df.index.name = "True\\Pred"
    return df


# --------------------------------------------------------------------------- #
# Study totals (training/test split + headline numbers)
# --------------------------------------------------------------------------- #
def build_study_totals(scores: pd.DataFrame, per_case: pd.DataFrame,
                       training_n: int | None = None,
                       study_label: str = "Performance Evaluation") -> pd.DataFrame:
    """One-row headline: N, training/test counts, overall Dice/Kappa/ICC.

    ``training_n`` is informational — left blank if the user has not declared a
    development-set count. Test N is taken from ``per_case``.
    """
    test_n = len(per_case)
    merged = scores.merge(per_case, on="case_id", how="left")
    head = _cac_row("Overall", study_label, merged)
    head["Training_N"] = training_n if training_n is not None else ""
    head["Test_N"] = test_n
    cols = ["Category", "Subcategory", "Training_N", "Test_N"] + CAC_STAT_COLUMNS[3:]
    return pd.DataFrame([head], columns=cols)


# --------------------------------------------------------------------------- #
# CAC dataset bundle writer
# --------------------------------------------------------------------------- #
def write_cac_dataset(out_dir: Path, scores: pd.DataFrame, per_case: pd.DataFrame,
                      meta: pd.DataFrame, cm_voxel: np.ndarray,
                      cm_severity: np.ndarray, training_n: int | None = None) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def _w(name: str, df: pd.DataFrame, index: bool = False):
        p = out_dir / name
        df.to_csv(p, index=index)
        written.append(p)

    _w("dataset_cac_stratified.csv", build_cac_stratified(scores, per_case))
    _w("dataset_cac_study_totals.csv",
       build_study_totals(scores, per_case, training_n=training_n,
                          study_label="CAC Performance Evaluation"))
    _w("dataset_cac_demographics.csv",
       build_demographics(meta, present_ids=per_case["case_id"].tolist()))
    
    _w("dataset_cac_voxel_confusion.csv",
       voxel_confusion_to_df(cm_voxel), index=True)
    
    _w("dataset_cac_voxel_percent_confusion.csv",
       voxel_confusion_to_df(cm_voxel, normalize=True), index=True)
    
    _w("dataset_cac_severity_confusion.csv",
       severity_confusion_to_df(cm_severity), index=True)
    return written


# --------------------------------------------------------------------------- #
# EAT dataset bundle writer
# --------------------------------------------------------------------------- #
def write_eat_dataset(out_dir: Path, per_case: pd.DataFrame, meta: pd.DataFrame,
                      training_n: int | None = None) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    merged = meta.merge(per_case, on="case_id", how="inner")

    def _w(name: str, df: pd.DataFrame, index: bool = False):
        p = out_dir / name
        df.to_csv(p, index=index)
        written.append(p)

    _w("dataset_eat_stratified.csv", build_eat_stratified(merged))
    head = _eat_row("Overall", "EAT Performance Evaluation", merged)
    head["Training_N"] = training_n if training_n is not None else ""
    head["Test_N"] = len(merged)
    cols = ["Category", "Subcategory", "Training_N", "Test_N"] + EAT_STAT_COLUMNS[3:]
    _w("dataset_eat_study_totals.csv", pd.DataFrame([head], columns=cols))
    _w("dataset_eat_demographics.csv",
       build_demographics(meta, present_ids=per_case["case_id"].tolist()))
    return written
