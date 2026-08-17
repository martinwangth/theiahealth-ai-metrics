"""Shared statistical helpers (identical formulas across CAC and EAT).

Dice, Cohen's kappa, ICC(2,1) absolute agreement, t-based mean CIs and the
bootstrap kappa CI all live here so the two pipelines stay consistent.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pingouin as pg
from scipy import stats
from sklearn.metrics import cohen_kappa_score


def dice_from_counts(tp: float, fp: float, fn: float) -> float:
    """Dice = 2TP / (2TP + FP + FN); NaN for the empty/empty (0/0) case."""
    denom = 2 * tp + fp + fn
    return (2 * tp) / denom if denom > 0 else np.nan


def safe_ratio(num: float, denom: float) -> float:
    """num/denom with a zero-denominator guard (returns NaN)."""
    return num / denom if denom > 0 else np.nan


def kappa_from_confusion(cm: np.ndarray) -> float:
    """Cohen's (unweighted) kappa computed directly from a confusion matrix."""
    cm = cm.astype(np.float64)
    n = cm.sum()
    if n == 0:
        return np.nan
    po = np.trace(cm) / n
    pe = (cm.sum(axis=0) * cm.sum(axis=1)).sum() / (n * n)
    return (po - pe) / (1 - pe) if (1 - pe) > 0 else np.nan


def safe_cohen_kappa(y_true, y_pred, labels, weights=None) -> float:
    """Cohen's kappa that returns NaN (no warning) for degenerate inputs.

    sklearn always forms the weight matrix, so a single-category slice divides
    0/0 -> NaN with a RuntimeWarning; we suppress that and normalise to NaN.
    """
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        k = cohen_kappa_score(y_true, y_pred, labels=labels, weights=weights)
    return float(k) if np.isfinite(k) else np.nan


def mean_ci_t(values, confidence: float = 0.95):
    """Mean and Student-t confidence interval. NaNs are dropped.

    Returns (n, mean, lo, hi). For n < 2 the interval is (mean, NaN, NaN).
    """
    v = pd.Series(values, dtype="float64").dropna()
    n = int(v.size)
    if n == 0:
        return 0, np.nan, np.nan, np.nan
    mean = float(v.mean())
    if n < 2:
        return n, mean, np.nan, np.nan
    sem = float(v.std(ddof=1)) / np.sqrt(n)
    tcrit = float(stats.t.ppf(0.5 + confidence / 2, df=n - 1))
    return n, mean, mean - tcrit * sem, mean + tcrit * sem


def icc_2_1(gt, pred, remove_outliers: bool = True):
    """ICC(2,1) absolute agreement (two-way random, single rater) via pingouin.

    Returns dict(icc, lo, hi, pval, n, n_outliers). Uses the consistent outlier
    rule |GT-Pred| > mean(|diff|) + 2*SD(|diff|) when remove_outliers is True.
    """
    gt = np.asarray(gt, dtype="float64")
    pred = np.asarray(pred, dtype="float64")
    mask = np.isfinite(gt) & np.isfinite(pred)
    gt, pred = gt[mask], pred[mask]
    n_out = 0
    if remove_outliers and gt.size > 2:
        diff = np.abs(gt - pred)
        thr = diff.mean() + 2 * diff.std()
        keep = diff <= thr
        n_out = int((~keep).sum())
        gt, pred = gt[keep], pred[keep]
    n = int(gt.size)
    blank = {"icc": np.nan, "lo": np.nan, "hi": np.nan, "pval": np.nan,
             "n": n, "n_outliers": n_out}
    # ICC is undefined without between-subject variance / enough subjects.
    if n < 3 or np.allclose(np.concatenate([gt, pred]), gt[0] if n else 0):
        return blank
    df = pd.DataFrame({
        "subject": list(range(n)) * 2,
        "rater": ["GT"] * n + ["Pred"] * n,
        "score": np.concatenate([gt, pred]),
    })
    try:
        res = pg.intraclass_corr(data=df, targets="subject", raters="rater",
                                 ratings="score", nan_policy="omit")
    except Exception:
        return blank
    row = res[res["Type"] == "ICC(A,1)"]
    if row.empty:
        return blank
    row = row.iloc[0]
    ci = row["CI95"]
    lo, hi = (float(ci[0]), float(ci[1])) if ci is not None and len(ci) == 2 else (np.nan, np.nan)
    return {"icc": float(row["ICC"]), "lo": lo, "hi": hi,
            "pval": float(row["pval"]), "n": n, "n_outliers": n_out}


def bootstrap_kappa_summary(y_true, y_pred, labels, weights=None, n_boot=2000, seed=0):
    """Cohen's kappa, bootstrap CI/SE, and one-sided chance-agreement p-value.

    The p-value is a Wald z test for H0: kappa <= 0 vs H1: kappa > 0 using the
    bootstrap standard error. This is reported for the CIP "agreement beyond
    chance" field; the primary endpoint acceptance remains the point estimate
    plus bootstrap percentile CI.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = y_true.size
    blank = {
        "kappa": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "se": np.nan,
        "p_value_kappa_gt_0": np.nan, "n_pairs": int(n), "n_bootstrap": 0,
        "p_value_method": "one-sided Wald z, H0: kappa <= 0, SE from bootstrap",
    }
    # Kappa is undefined without at least two categories present (degenerate
    # stratum, e.g. all cases in one CAC-DRS bin) -> NaN, no warning.
    if n == 0 or np.unique(np.concatenate([y_true, y_pred])).size < 2:
        return blank
    rng = np.random.default_rng(seed)
    point = safe_cohen_kappa(y_true, y_pred, labels=labels, weights=weights)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if np.unique(np.concatenate([y_true[idx], y_pred[idx]])).size < 2:
            continue
        k = safe_cohen_kappa(y_true[idx], y_pred[idx], labels=labels, weights=weights)
        if np.isfinite(k):
            boots.append(k)
    out = dict(blank)
    out["kappa"] = float(point)
    out["n_bootstrap"] = int(len(boots))
    if len(boots) >= 10:
        arr = np.asarray(boots, dtype="float64")
        lo, hi = np.percentile(arr, [2.5, 97.5])
        out["ci_lo"] = float(lo)
        out["ci_hi"] = float(hi)
        out["se"] = float(arr.std(ddof=1)) if arr.size > 1 else np.nan
    if np.isfinite(out["se"]) and out["se"] > 0 and np.isfinite(point):
        out["p_value_kappa_gt_0"] = float(stats.norm.sf(point / out["se"]))
    elif np.isfinite(point):
        out["p_value_kappa_gt_0"] = 0.0 if point > 0 else 1.0
    return out


def bootstrap_kappa_ci(y_true, y_pred, labels, weights=None, n_boot=2000, seed=0):
    """Cohen's kappa with a bootstrap percentile 95% CI.

    weights: None (unweighted), "linear", or "quadratic".
    """
    s = bootstrap_kappa_summary(y_true, y_pred, labels=labels, weights=weights,
                                n_boot=n_boot, seed=seed)
    return float(s["kappa"]), (float(s["ci_lo"]), float(s["ci_hi"]))


def bland_altman_stats(gt, pred) -> dict:
    """Bland-Altman summary for paired Pred - GT differences."""
    gt = np.asarray(gt, dtype="float64")
    pred = np.asarray(pred, dtype="float64")
    mask = np.isfinite(gt) & np.isfinite(pred)
    diff = pred[mask] - gt[mask]
    n = int(diff.size)
    if n == 0:
        return {"n": 0, "bias": np.nan, "sd_bias": np.nan,
                "loa_lower": np.nan, "loa_upper": np.nan}
    bias = float(diff.mean())
    sd = float(diff.std(ddof=1)) if n > 1 else np.nan
    return {
        "n": n,
        "bias": bias,
        "sd_bias": sd,
        "loa_lower": float(bias - 1.96 * sd) if np.isfinite(sd) else np.nan,
        "loa_upper": float(bias + 1.96 * sd) if np.isfinite(sd) else np.nan,
    }


def ols_regression_summary(x, y) -> dict:
    """OLS summary for y = intercept + slope * x."""
    x = np.asarray(x, dtype="float64")
    y = np.asarray(y, dtype="float64")
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    n = int(x.size)
    blank = {
        "n": n, "slope": np.nan, "intercept": np.nan,
        "residual_standard_error": np.nan, "pearson_r": np.nan,
        "r_squared": np.nan, "p_value_slope": np.nan,
    }
    if n < 2 or np.allclose(x, x[0] if n else 0):
        return blank
    res = stats.linregress(x, y)
    fitted = res.intercept + res.slope * x
    resid = y - fitted
    rse = float(np.sqrt(np.sum(resid ** 2) / (n - 2))) if n > 2 else np.nan
    return {
        "n": n,
        "slope": float(res.slope),
        "intercept": float(res.intercept),
        "residual_standard_error": rse,
        "pearson_r": float(res.rvalue),
        "r_squared": float(res.rvalue ** 2),
        "p_value_slope": float(res.pvalue),
    }


def classification_prf_from_confusion(cm: np.ndarray, labels: list[str]) -> pd.DataFrame:
    """Accuracy/precision/recall/F1 rows from a square confusion matrix."""
    cm = np.asarray(cm, dtype=np.int64)
    total = int(cm.sum())
    rows = []
    for i, label in enumerate(labels):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        tn = int(total - tp - fp - fn)
        prec = safe_ratio(tp, tp + fp)
        rec = safe_ratio(tp, tp + fn)
        f1 = safe_ratio(2 * prec * rec, prec + rec) if np.isfinite(prec) and np.isfinite(rec) else np.nan
        acc = safe_ratio(tp + tn, total)
        rows.append({
            "Class": label,
            "Support": int(cm[i, :].sum()),
            "TP": tp,
            "FP": fp,
            "FN": fn,
            "TN": tn,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1": f1,
        })
    df = pd.DataFrame(rows)
    macro = {
        "Class": "MACRO_AVG",
        "Support": int(df["Support"].sum()),
        "TP": "",
        "FP": "",
        "FN": "",
        "TN": "",
        "Accuracy": float(df["Accuracy"].mean(skipna=True)),
        "Precision": float(df["Precision"].mean(skipna=True)),
        "Recall": float(df["Recall"].mean(skipna=True)),
        "F1": float(df["F1"].mean(skipna=True)),
    }
    overall_acc = safe_ratio(int(np.trace(cm)), total)
    overall = {
        "Class": "OVERALL",
        "Support": total,
        "TP": int(np.trace(cm)),
        "FP": "",
        "FN": "",
        "TN": "",
        "Accuracy": overall_acc,
        "Precision": overall_acc,
        "Recall": overall_acc,
        "F1": overall_acc,
    }
    return pd.concat([df, pd.DataFrame([macro, overall])], ignore_index=True)


def fmt_ci(lo, hi, scale=1.0, nd=2):
    if lo is None or hi is None or not np.isfinite(lo) or not np.isfinite(hi):
        return ""
    return f"[{lo * scale:.{nd}f}, {hi * scale:.{nd}f}]"
