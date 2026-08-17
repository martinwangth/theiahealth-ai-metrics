"""EAT (Epicardial Adipose Tissue) evaluation pipeline.

EAT segmentation is binary (any voxel > 0 == EAT); volumes come from the NIfTI
voxel size (product of header zooms) in cm^3. No DICOM/HU or Agatston here -- the
"Severity" stratum uses the patient's CAC-DRS from the CSV GT_TOTAL purely as a
covariate.

  PER-CASE   GT/pred EAT volume, Dice, over/under-seg volume, rel. error, kappa
  OVERALL    ICC(2,1) on volume + CI, Pearson r, Bland-Altman, pooled confusion
  STRATIFIED per Age/Sex/Race/Severity/Scanner/Center subgroup
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .dataio import load_meta, series_to_pd_from_meta
from .dataset_csv import write_eat_dataset
from .segmentation import eat_per_case_metrics
from .stats import (bland_altman_stats, fmt_ci, icc_2_1, mean_ci_t,
                    ols_regression_summary, safe_ratio)
from .strata import STRATA, cac_drs


def stratified_metrics(merged: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def one_row(category, subcat, sub):
        _, dice, d_lo, d_hi = mean_ci_t(sub["dice"])
        _, kap, k_lo, k_hi = mean_ci_t(sub["kappa_binary"])
        icc = icc_2_1(sub["gt_eat_vol_cm3"], sub["pred_eat_vol_cm3"])
        return {
            "Category": category, "Subcategory": subcat, "N": len(sub),
            "Dice_%": round(dice * 100, 2) if np.isfinite(dice) else np.nan,
            "Dice_95CI": fmt_ci(d_lo, d_hi, 100),
            "ICC_vol_%": round(icc["icc"] * 100, 2) if np.isfinite(icc["icc"]) else np.nan,
            "ICC_95CI": fmt_ci(icc["lo"], icc["hi"], 100),
            "N_outliers": icc["n_outliers"],
            "Kappa_%": round(kap * 100, 2) if np.isfinite(kap) else np.nan,
            "Kappa_95CI": fmt_ci(k_lo, k_hi, 100),
        }

    rows.append(one_row("ALL", "ALL", merged))
    for category, col, order in STRATA:
        levels = order if order is not None else sorted(merged[col].dropna().unique())
        for lvl in levels:
            sub = merged[merged[col] == lvl]
            if len(sub) == 0:
                continue
            rows.append(one_row(category, lvl, sub))
    return pd.DataFrame(rows)


def make_plots(pc: pd.DataFrame, out_dir: Path):
    g = pc["gt_eat_vol_cm3"].to_numpy(float)
    p = pc["pred_eat_vol_cm3"].to_numpy(float)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(g, p, s=18, alpha=0.6)
    lim = [0, max(g.max(), p.max()) * 1.05 if g.size else 1]
    ax.plot(lim, lim, "r--", lw=1, label="identity")
    if g.size > 1:
        b, a = np.polyfit(g, p, 1)
        xs = np.array(lim)
        ax.plot(xs, a + b * xs, "g-", lw=1, label=f"fit: y={b:.2f}x+{a:.1f}")
    ax.set_xlabel("GT EAT volume (cm^3)")
    ax.set_ylabel("Pred EAT volume (cm^3)")
    ax.set_title("EAT volume: GT vs Pred")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "eat_regression.png", dpi=150)
    plt.close(fig)

    mean_s = (g + p) / 2
    diff = p - g
    md, sd = diff.mean(), diff.std(ddof=1)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(mean_s, diff, s=18, alpha=0.6)
    for y, ls in [(md, "-"), (md + 1.96 * sd, "--"), (md - 1.96 * sd, "--")]:
        ax.axhline(y, color="r", ls=ls, lw=1)
    ax.set_xlabel("Mean of GT & Pred EAT volume (cm^3)")
    ax.set_ylabel("Pred - GT (cm^3)")
    ax.set_title(f"Bland-Altman (bias={md:.2f}, LoA=[{md-1.96*sd:.2f}, {md+1.96*sd:.2f}])")
    fig.tight_layout()
    fig.savefig(out_dir / "eat_bland_altman.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.hist(g, bins=25, alpha=0.7)
    ax.set_xlabel("GT EAT volume (cm^3)")
    ax.set_ylabel("Cases")
    ax.set_title("GT EAT volume distribution")
    fig.tight_layout()
    fig.savefig(out_dir / "eat_volume_dist.png", dpi=150)
    plt.close(fig)


def primary_endpoint_tuples(pc: pd.DataFrame) -> dict:
    """Return (point, lo, hi) on the [0,1] scale for the EAT primary endpoints.

      * EAT segmentation DICE (per-case mean + 95% t-CI).
      * EAT volume ICC (ICC(2,1) absolute agreement, CI from pingouin).
    """
    _, d, d_lo, d_hi = mean_ci_t(pc["dice"])
    icc = icc_2_1(pc["gt_eat_vol_cm3"], pc["pred_eat_vol_cm3"])
    return {
        "EAT segmentation DICE": (float(d), float(d_lo), float(d_hi)),
        "EAT volume ICC": (float(icc["icc"]), float(icc["lo"]), float(icc["hi"])),
    }


def run_eat(gt_dir: Path, pred_dir: Path, info_csv: Path, out_dir: Path,
            dcm_root: Path | None = None):
    
    data_dir, plots_dir, md_dir = out_dir / "data", out_dir / "plots", out_dir / "md"
    for d in (out_dir, data_dir, plots_dir, md_dir):
        d.mkdir(parents=True, exist_ok=True)
    print(f"EAT metrics -> {out_dir}  (data/, plots/, md/eat_report.md)")

    meta = load_meta(info_csv)
    series_to_pd = series_to_pd_from_meta(meta)

    print(f"Loaded metadata: {len(meta)} rows from {info_csv}")
    
    print("\n[1/3] Per-case mask metrics ...")
    pc = eat_per_case_metrics(gt_dir, pred_dir, meta_dict=series_to_pd, dcm_root=dcm_root)
    if not pc.empty:
        pc.insert(1, "pd", pc["case_id"].map(series_to_pd))
    print(f"      processed {len(pc)} cases")
    pc.drop(columns=[c for c in pc.columns if c.startswith("_")]).to_csv(
        data_dir / "eat_per_case_metrics.csv", index=False)

    print("[2/3] Overall agreement ...")
    icc = icc_2_1(pc["gt_eat_vol_cm3"], pc["pred_eat_vol_cm3"])
    #print('GT_VOL',pc["gt_eat_vol_cm3"])
    #print('PRED_VOL',pc["pred_eat_vol_cm3"])
    #quit()
    g = pc["gt_eat_vol_cm3"].to_numpy(float)
    p = pc["pred_eat_vol_cm3"].to_numpy(float)

    reg = ols_regression_summary(g, p)
    pear = reg["pearson_r"]
    ba = bland_altman_stats(g, p)
    bias, sd = ba["bias"], ba["sd_bias"]
    pd.DataFrame([reg]).round(6).to_csv(
        data_dir / "eat_regression_summary.csv", index=False)
    pd.DataFrame([ba]).round(6).to_csv(
        data_dir / "eat_bland_altman.csv", index=False)
    TP = int(pc["_tp"].sum()); FP = int(pc["_fp"].sum())
    FN = int(pc["_fn"].sum()); TN = int(pc["_tn"].sum())
    tot = TP + FP + FN + TN

    print("[3/3] Stratified metrics ...")
    meta_strat = meta.copy()
    meta_strat["severity_group"] = meta_strat["GT_TOTAL"].map(cac_drs)  # CAC-DRS from CSV
    merged = meta_strat.merge(pc, on="case_id", how="inner")
    strat = stratified_metrics(merged)
    strat.to_csv(data_dir / "eat_stratified_metrics.csv", index=False)

    # Submission-style dataset CSVs (DATASE~4-xls layout).
    ds_dir = out_dir / "dataset"
    written = write_eat_dataset(ds_dir, per_case=pc, meta=meta)
    print(f"      dataset CSVs ({len(written)}): {ds_dir}")

    make_plots(pc, plots_dir)

    endpoints = primary_endpoint_tuples(pc)

    report = md_dir / "eat_report.md"
    def _fmt_num(x, nd=4):
        return "" if x is None or not np.isfinite(float(x)) else f"{float(x):.{nd}f}"

    L = []
    L.append("# EAT Evaluation Metrics\n")
    L.append(f"**Cases (masks):** {len(pc)}  **Matched to metadata:** {len(merged)}\n")

    from .acceptance import markdown_table
    from .sample_size import sample_size_markdown_lines
    L.append("## Primary Endpoints (CIP acceptance)\n")
    L.extend(markdown_table(endpoints))
    L.append("")

    L.extend(sample_size_markdown_lines())
    L.append("")

    L.append("## EAT Volume Agreement\n")
    L.append("| Metric | Value |")
    L.append("| --- | --- |")
    L.append(f"| ICC(2,1) absolute agreement | {icc['icc']:.4f}  CI95 = {fmt_ci(icc['lo'], icc['hi'])}  "
             f"n = {icc['n']} (outliers removed: {icc['n_outliers']}) |")
    L.append(f"| Pearson r | {_fmt_num(pear, 4)} |")
    L.append(f"| Bland-Altman bias (Pred - GT) | {_fmt_num(bias, 3)} cm3 |")
    L.append(f"| Bland-Altman SD of bias | {_fmt_num(sd, 3)} cm3 |")
    L.append(f"| Bland-Altman 95% LoA | [{_fmt_num(ba['loa_lower'], 2)}, "
             f"{_fmt_num(ba['loa_upper'], 2)}] cm3 |\n")

    L.append("## EAT Volume Regression\n")
    L.append("| n | Slope | Intercept | Residual SE | Pearson r | R^2 |")
    L.append("| --- | --- | --- | --- | --- | --- |")
    L.append(f"| {reg['n']} | {_fmt_num(reg['slope'], 4)} | "
             f"{_fmt_num(reg['intercept'], 4)} | "
             f"{_fmt_num(reg['residual_standard_error'], 4)} | "
             f"{_fmt_num(reg['pearson_r'], 4)} | "
             f"{_fmt_num(reg['r_squared'], 4)} |\n")

    L.append("## Volume Error\n")
    L.append("| Metric | Value |")
    L.append("| --- | --- |")
    L.append(f"| Mean GT volume | {pc['gt_eat_vol_cm3'].mean():.2f} cm3 |")
    L.append(f"| Mean Pred volume | {pc['pred_eat_vol_cm3'].mean():.2f} cm3 |")
    L.append(f"| Mean abs error | {pc['abs_vol_diff_cm3'].mean():.3f} cm3 |")
    L.append(f"| Mean relative error | {pc['relative_vol_error_pct'].mean(skipna=True):.2f} %  "
             f"(n = {int(pc['relative_vol_error_pct'].notna().sum())} with GT > 0) |\n")

    L.append("## Dice / Kappa\n")
    L.append("| Metric | Value |")
    L.append("| --- | --- |")
    L.append(f"| Mean Dice | {pc['dice'].mean(skipna=True):.4f} |")
    L.append(f"| Mean voxel kappa | {pc['kappa_binary'].mean(skipna=True):.4f} |")
    L.append(f"| Mean over-seg volume | {pc['over_vol_cm3'].mean():.3f} cm3 |")
    L.append(f"| Mean under-seg volume | {pc['under_vol_cm3'].mean():.3f} cm3 |\n")

    L.append("## Pooled Voxel Confusion (%)\n")
    L.append("| TP | FP | FN | TN |")
    L.append("| --- | --- | --- | --- |")
    L.append(f"| {100*TP/tot:.3f} | {100*FP/tot:.3f} | {100*FN/tot:.3f} | {100*TN/tot:.3f} |\n")
    L.append(f"**Voxel Dice (pooled):** {safe_ratio(2*TP, 2*TP+FP+FN):.4f}\n")


    P = TP + FN
    N = TN + FP

    L.append("## Normalized Voxel Confusion Matrix (%)\n")
    L.append("| | Pred + | Pred - |\n")
    L.append("| --- | --- | --- |\n")
    L.append(f"| Actual + | {100*TP/P:.2f} | {100*FN/P:.2f} |\n")
    L.append(f"| Actual - | {100*FP/N:.2f} | {100*TN/N:.2f} |\n")

    L.append("## Outputs Written\n")
    for p_ in sorted(out_dir.rglob("*")):
        if p_.is_file():
            L.append(f"- `{p_.relative_to(out_dir)}`")
    report.write_text("\n".join(L) + "\n")
    print(f"Report: {report}")

    import json
    (out_dir / "primary_endpoints.json").write_text(
        json.dumps({k: list(v) for k, v in endpoints.items()}, indent=2))
    return endpoints
