"""CAC (Coronary Artery Calcium) evaluation pipeline.

Segmentation metrics come from the NIfTI masks; Agatston scores are computed
from the DICOM CT + masks via the authoritative vendored lib (medclarity_metrics.agaston,
driven by medclarity_metrics.agatston_eval) for BOTH the GT and predicted masks -- the CSV
GT_*/PRED_* columns are no longer used as the score source.

  SEGMENTATION  multiclass/binary Dice, voxel kappas, confusion matrices
  AGATSTON      ICC(2,1) per vessel + total, Pearson r, CAC-DRS kappa + PRF
  STRATIFIED    per Age/Sex/Race/Severity/Scanner/Center subgroup
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from .agatston_eval import compute_agatston_scores
from .dataio import load_meta, series_to_pd_from_meta
from .dataset_csv import write_cac_dataset
from .lesions import lesion_confusion, lesion_vessel_kappa_summary
from .segmentation import cac_segmentation_metrics
from .stats import (bootstrap_kappa_ci, bland_altman_stats,
                    classification_prf_from_confusion, fmt_ci, icc_2_1,
                    mean_ci_t, safe_ratio)
from .strata import CAC_DRS_ORDER, STRATA


# --------------------------------------------------------------------------- #
# Agatston score agreement (from computed GT/pred scores)
# --------------------------------------------------------------------------- #
def agatston_metrics(scores: pd.DataFrame) -> dict:
    out = {"icc": {}, "kappa": {}, "severity_prf": None}
    for name in ["LAD", "LCX", "RCA", "LM", "TOTAL"]:
        out["icc"][name] = icc_2_1(scores[f"GT_{name}"], scores[f"PRED_{name}"])
    g, p = scores["GT_TOTAL"].to_numpy(float), scores["PRED_TOTAL"].to_numpy(float)
    m = np.isfinite(g) & np.isfinite(p)
    out["pearson_r_total"] = float(stats.pearsonr(g[m], p[m])[0]) if m.sum() > 1 else np.nan

    yt = scores["gt_severity"].to_numpy()
    yp = scores["pred_severity"].to_numpy()
    out["kappa"]["unweighted"] = bootstrap_kappa_ci(yt, yp, labels=CAC_DRS_ORDER, weights=None)
    out["kappa"]["quadratic"] = bootstrap_kappa_ci(yt, yp, labels=CAC_DRS_ORDER, weights="quadratic")

    idx = {c: i for i, c in enumerate(CAC_DRS_ORDER)}
    cm = np.zeros((4, 4), dtype=np.int64)
    for t, p_ in zip(yt, yp):
        if t in idx and p_ in idx:
            cm[idx[t], idx[p_]] += 1
    prf_rows = []
    for c in CAC_DRS_ORDER:
        i = idx[c]
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        prec = safe_ratio(tp, tp + fp)
        rec = safe_ratio(tp, tp + fn)
        f1 = safe_ratio(2 * prec * rec, prec + rec) if np.isfinite(prec) and np.isfinite(rec) else np.nan
        prf_rows.append({"Category": c, "TP": int(tp), "FP": int(fp), "FN": int(fn),
                         "Precision": prec, "Recall": rec, "F1": f1})
    prf = pd.DataFrame(prf_rows)
    macro = {"Category": "MACRO_AVG", "TP": "", "FP": "", "FN": "",
             "Precision": prf["Precision"].mean(skipna=True),
             "Recall": prf["Recall"].mean(skipna=True),
             "F1": prf["F1"].mean(skipna=True)}
    out["severity_prf"] = pd.concat([prf, pd.DataFrame([macro])], ignore_index=True)
    out["severity_cm"] = cm
    return out


# --------------------------------------------------------------------------- #
# Stratified metrics
# --------------------------------------------------------------------------- #
def stratified_metrics(scores: pd.DataFrame, per_case: pd.DataFrame) -> pd.DataFrame:
    merged = scores.merge(per_case, on="case_id", how="left")
    rows = []

    def one_row(category, subcat, sub):
        n = len(sub)
        _, mc, mc_lo, mc_hi = mean_ci_t(sub["multiclass_dice"])
        _, bn, bn_lo, bn_hi = mean_ci_t(sub["binary_dice"])
        icc = icc_2_1(sub["GT_TOTAL"], sub["PRED_TOTAL"])
        if sub["gt_severity"].notna().sum() >= 2:
            kap, kci = bootstrap_kappa_ci(sub["gt_severity"].to_numpy(),
                                          sub["pred_severity"].to_numpy(),
                                          labels=CAC_DRS_ORDER, weights="quadratic")
        else:
            kap, kci = (np.nan, (np.nan, np.nan))
        return {
            "Category": category, "Subcategory": subcat, "N": n,
            "MC_Dice_%": round(mc * 100, 2) if np.isfinite(mc) else np.nan,
            "MC_Dice_95CI": fmt_ci(mc_lo, mc_hi, 100),
            "Bin_Dice_%": round(bn * 100, 2) if np.isfinite(bn) else np.nan,
            "Bin_Dice_95CI": fmt_ci(bn_lo, bn_hi, 100),
            "ICC_total_%": round(icc["icc"] * 100, 2) if np.isfinite(icc["icc"]) else np.nan,
            "ICC_95CI": fmt_ci(icc["lo"], icc["hi"], 100),
            "N_outliers": icc["n_outliers"],
            "CACDRS_kappa_qw_%": round(kap * 100, 2) if np.isfinite(kap) else np.nan,
            "CACDRS_kappa_95CI": fmt_ci(kci[0], kci[1], 100),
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


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def make_plots(scores: pd.DataFrame, out_dir: Path):
    g = scores["GT_TOTAL"].to_numpy(float)
    p = scores["PRED_TOTAL"].to_numpy(float)
    m = np.isfinite(g) & np.isfinite(p)
    g, p = g[m], p[m]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(np.log1p(g), np.log1p(p), s=18, alpha=0.6)
    lim = [0, np.log1p(max(g.max(), p.max()) if g.size else 1)]
    ax.plot(lim, lim, "r--", lw=1, label="identity")
    ax.set_xlabel("log(1+GT Agatston)")
    ax.set_ylabel("log(1+Pred Agatston)")
    ax.set_title("CAC total Agatston: GT vs Pred")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "agatston_scatter.png", dpi=150)
    plt.close(fig)

    mean_s = (g + p) / 2
    diff = p - g
    md, sd = diff.mean(), diff.std(ddof=1)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(mean_s, diff, s=18, alpha=0.6)
    for y, ls in [(md, "-"), (md + 1.96 * sd, "--"), (md - 1.96 * sd, "--")]:
        ax.axhline(y, color="r", ls=ls, lw=1)
    ax.set_xlabel("Mean of GT & Pred Agatston")
    ax.set_ylabel("Pred - GT")
    ax.set_title("Bland-Altman (CAC total Agatston)")
    fig.tight_layout()
    fig.savefig(out_dir / "agatston_bland_altman.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def write_markdown_report(report, out, agg, scores, per_case, ag, endpoints=None,
                          bland_altman=None, multiclass_prf=None,
                          lesion_kappa_summary=None):
    from .acceptance import markdown_table
    from .sample_size import sample_size_markdown_lines
    icc = ag["icc"]
    ku, ciu = ag["kappa"]["unweighted"]
    kq, ciq = ag["kappa"]["quadratic"]
    prf = ag["severity_prf"]
    def _fmt_num(x, nd=4):
        return "" if x is None or not np.isfinite(float(x)) else f"{float(x):.{nd}f}"

    def _fmt_p(x):
        return "" if x is None or not np.isfinite(float(x)) else f"{float(x):.3g}"

    L = []
    L.append("# CAC Evaluation Metrics\n")
    L.append(f"**Cases (segmentation):** {agg['n_cases']}  **Cases (Agatston):** {len(scores)}\n")
    L.append("> Agatston scores computed from DICOM CT + masks via the vendored "
             "`medclarity_metrics/agaston.py` (authoritative), for both GT and predicted masks.\n")

    if endpoints:
        L.append("## Primary Endpoints (CIP acceptance)\n")
        L.extend(markdown_table(endpoints))
        L.append("")

    L.extend(sample_size_markdown_lines())
    L.append("")

    L.append("## Segmentation Dice\n")
    L.append("| Metric | Value |")
    L.append("| --- | --- |")
    L.append(f"| Multiclass macro (per-case) | {agg['mc_macro_per_case']:.4f} |")
    L.append(f"| Multiclass macro (per-label) | {agg['mc_macro_per_label']:.4f} |")
    L.append(f"| Multiclass micro | {agg['mc_micro']:.4f} |")
    L.append(f"| Binary macro (per-case) | {agg['bin_macro_per_case']:.4f} |")
    L.append(f"| Binary micro | {agg['bin_micro_dice']:.4f} |\n")
    L.append("**Per-label Dice (micro):** " +
             ", ".join(f"{k} = {v:.4f}" for k, v in agg["dice_per_label_micro"].items()) + "\n")

    if multiclass_prf is not None:
        L.append("## CAC Multi-class Classification Performance\n")
        L.append("| Class | Support | Accuracy | Precision | Recall | F1 |")
        L.append("| --- | --- | --- | --- | --- | --- |")
        for _, r in multiclass_prf.iterrows():
            label = f"**{r['Class']}**" if r["Class"] in {"MACRO_AVG", "OVERALL"} else r["Class"]
            L.append(f"| {label} | {r['Support']} | {_fmt_num(r['Accuracy'], 3)} | "
                     f"{_fmt_num(r['Precision'], 3)} | {_fmt_num(r['Recall'], 3)} | "
                     f"{_fmt_num(r['F1'], 3)} |")
        L.append("")

    L.append("## Binary Overlap (micro)\n")
    L.append("| IoU | Sens | Prec | Spec |")
    L.append("| --- | --- | --- | --- |")
    L.append(f"| {agg['bin_iou']:.4f} | {agg['bin_sensitivity']:.4f} | "
             f"{agg['bin_precision']:.4f} | {agg['bin_specificity']:.4f} |\n")

    L.append("## Voxel Kappa (mean per-case)\n")
    L.append("| binary | multiclass-all | multiclass-fg |")
    L.append("| --- | --- | --- |")
    L.append(f"| {per_case['kappa_binary'].mean():.4f} | "
             f"{per_case['kappa_multiclass_all'].mean():.4f} | "
             f"{per_case['kappa_multiclass_fg'].mean(skipna=True):.4f} |\n")

    L.append("## Agatston ICC(2,1) Absolute Agreement\n")
    L.append("| Label | ICC | CI95 | n | Outliers removed |")
    L.append("| --- | --- | --- | --- | --- |")
    for k, v in icc.items():
        L.append(f"| {k} | {v['icc']:.4f} | {fmt_ci(v['lo'], v['hi'])} | "
                 f"{v['n']} | {v['n_outliers']} |")
    L.append(f"\n**Pearson r (total):** {ag['pearson_r_total']:.4f}\n")

    if bland_altman is not None:
        L.append("## Total Agatston Bland-Altman\n")
        L.append("| n | Bias (Pred - GT) | SD of bias | 95% LoA lower | 95% LoA upper |")
        L.append("| --- | --- | --- | --- | --- |")
        L.append(f"| {bland_altman['n']} | {_fmt_num(bland_altman['bias'], 4)} | "
                 f"{_fmt_num(bland_altman['sd_bias'], 4)} | "
                 f"{_fmt_num(bland_altman['loa_lower'], 4)} | "
                 f"{_fmt_num(bland_altman['loa_upper'], 4)} |")
        L.append("")

    if lesion_kappa_summary is not None:
        L.append("## Per-lesion Vessel-label Kappa (Primary)\n")
        L.append("| Kappa | SE | 95% CI | p-value | Pairs | Method |")
        L.append("| --- | --- | --- | --- | --- | --- |")
        L.append(f"| {_fmt_num(lesion_kappa_summary['kappa'])} | "
                 f"{_fmt_num(lesion_kappa_summary['se'])} | "
                 f"{fmt_ci(lesion_kappa_summary['ci_lo'], lesion_kappa_summary['ci_hi'])} | "
                 f"{_fmt_p(lesion_kappa_summary['p_value_kappa_gt_0'])} | "
                 f"{lesion_kappa_summary['n_pairs']} | "
                 f"{lesion_kappa_summary['p_value_method']} |")
        L.append("")

    L.append("## CAC-DRS Category Agreement (Cohen's kappa)\n")
    L.append("| Metric | Kappa | CI95 | Notes |")
    L.append("| --- | --- | --- | --- |")
    L.append(f"| Unweighted | {ku:.4f} | {fmt_ci(ciu[0], ciu[1])} | |")
    L.append(f"| Quadratic-weighted | {kq:.4f} | {fmt_ci(ciq[0], ciq[1])} | "
             "recommended for ordinal |\n")
    L.append("### Per-category Precision/Recall/F1\n")
    L.append("| Category | TP | FP | FN | Precision | Recall | F1 |")
    L.append("| --- | --- | --- | --- | --- | --- | --- |")
    def _fmt(x):
        return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.3f}"

    for _, r in prf.iterrows():
        tp = "" if r["TP"] == "" else int(r["TP"])
        fp = "" if r["FP"] == "" else int(r["FP"])
        fn = "" if r["FN"] == "" else int(r["FN"])
        if r["Category"] == "MACRO_AVG":
            L.append(f"| **{r['Category']}** | {tp} | {fp} | {fn} | "
                     f"**{_fmt(r['Precision'])}** | **{_fmt(r['Recall'])}** | **{_fmt(r['F1'])}** |")
        else:
            L.append(f"| {r['Category']} | {tp} | {fp} | {fn} | "
                     f"{_fmt(r['Precision'])} | {_fmt(r['Recall'])} | {_fmt(r['F1'])} |")
    L.append("")

    L.append("## Outputs Written\n")
    for p_ in sorted(out.rglob("*")):
        if p_.is_file():
            L.append(f"- `{p_.relative_to(out)}`")
    report.write_text("\n".join(L) + "\n")


# --------------------------------------------------------------------------- #
# Pipeline entry point
# --------------------------------------------------------------------------- #
def primary_endpoint_tuples(scores: pd.DataFrame, per_case: pd.DataFrame,
                            lesion_kappa: tuple[float, float, float] | None = None) -> dict:
    """Return (point, lo, hi) on the [0,1] scale for the CAC primary endpoints.

    Three endpoints are emitted:
      * CAC segmentation DICE (per-case mean + 95% t-CI on binary Dice).
      * CAC vessel-label Kappa (per-LESION categorical Cohen's kappa pooled
        across cases, with bootstrap 95% CI). Pass ``lesion_kappa=(point,lo,hi)``
        precomputed via ``medclarity_metrics.lesions.lesion_vessel_kappa``; the legacy
        per-voxel kappa is reported separately as ``CAC voxel-fg Kappa``.
      * Total Agatston ICC (ICC(2,1) absolute agreement, CI from pingouin).
    """
    _, bn, bn_lo, bn_hi = mean_ci_t(per_case["binary_dice"])
    _, kf, kf_lo, kf_hi = mean_ci_t(per_case["kappa_multiclass_fg"])
    icc = icc_2_1(scores["GT_TOTAL"], scores["PRED_TOTAL"])
    out = {
        "CAC segmentation DICE": (float(bn), float(bn_lo), float(bn_hi)),
        "Total Agatston ICC": (float(icc["icc"]), float(icc["lo"]), float(icc["hi"])),
        "CAC voxel-fg Kappa": (float(kf), float(kf_lo), float(kf_hi)),
    }
    if lesion_kappa is not None and all(np.isfinite(lesion_kappa)):
        out["CAC vessel-label Kappa"] = tuple(float(v) for v in lesion_kappa)
    else:
        # Fallback to voxel kappa if the per-lesion run produced nothing.
        out["CAC vessel-label Kappa"] = (float(kf), float(kf_lo), float(kf_hi))
    return out


def run_cac(gt_dir: Path, pred_dir: Path, dcm_root: Path, info_csv: Path,
            out_dir: Path):
    data_dir, plots_dir, md_dir = out_dir / "data", out_dir / "plots", out_dir / "md"
    for d in (out_dir, data_dir, plots_dir, md_dir):
        d.mkdir(parents=True, exist_ok=True)
    print(f"CAC metrics -> {out_dir}  (data/, plots/, md/cac_report.md)")

    meta = load_meta(info_csv)

    series_to_pd = series_to_pd_from_meta(meta)
  
    print(f"Loaded metadata: {len(meta)} rows from {info_csv}")

    print("\n[1/5] Segmentation metrics from masks ...")
    per_case, agg, cm = cac_segmentation_metrics(gt_dir, pred_dir, meta_dict=series_to_pd, dcm_root=dcm_root)
   
  
    if not per_case.empty:
        per_case.insert(1, "pd", per_case["case_id"].map(series_to_pd))
    print(f"      processed {agg['n_cases']} cases (skipped {agg['n_skipped']})")
    per_case.to_csv(data_dir / "cac_per_case_segmentation.csv", index=False)

    print("[2/5] Agatston scores from DICOM + masks (vendored lib) ...")
    ag_scores, warns = compute_agatston_scores(
        dcm_root, gt_dir, pred_dir, per_case["case_id"].tolist())
    for w in warns:
        print(f"  WARN: {w}")
    group_cols = ["case_id", "pd_id", "age_group", "race_group", "sex_group",
                  "scanner_group", "center_group"]
    scores = ag_scores.merge(meta[group_cols], on="case_id", how="left")
    scores["severity_group"] = scores["gt_severity"]  # stratify by computed GT severity
    scores.to_csv(data_dir / "cac_per_case_agatston.csv", index=False)
    print(f"      scored {len(scores)} cases")

    print("[3/5] Agatston agreement + CAC-DRS ...")
    ag = agatston_metrics(scores)

    print("[4/5] Stratified metrics ...")
    strat = stratified_metrics(scores, per_case)
    strat.to_csv(data_dir / "cac_stratified_metrics.csv", index=False)

    pd.DataFrame(cm, index=["bg", "LAD", "LCX", "RCA", "LM"],
                 columns=["bg", "LAD", "LCX", "RCA", "LM"]).to_csv(
        data_dir / "cac_confusion_matrix.csv")
    multiclass_prf = classification_prf_from_confusion(
        cm, labels=["background", "LAD", "LCX", "RCA", "LM"])
    multiclass_prf.round(6).to_csv(data_dir / "cac_multiclass_prf.csv", index=False)



     # Overall voxel-level confusion matrix (all cases)
    cm_df = pd.DataFrame(
        cm,
        index=["bg", "LAD", "LCX", "RCA", "LM"],
        columns=["bg", "LAD", "LCX", "RCA", "LM"],
    )
    cm_df.to_csv(data_dir / "cac_confusion_matrix.csv")

    # Row-normalized confusion matrix (%)
    cm_percent = cm_df.div(
        cm_df.sum(axis=1).replace(0, np.nan),
        axis=0,
    ) * 100
    cm_percent = cm_percent.fillna(0).round(2)
    cm_percent.to_csv(data_dir / "cac_confusion_matrix_percent.csv")

    multiclass_prf = classification_prf_from_confusion(
        cm, labels=["background", "LAD", "LCX", "RCA", "LM"])



    ag["severity_prf"].round(4).to_csv(data_dir / "cac_severity_prf.csv", index=False)
    pd.DataFrame(ag["severity_cm"], index=CAC_DRS_ORDER, columns=CAC_DRS_ORDER).to_csv(
        data_dir / "cac_severity_confusion_matrix.csv")
    icc_rows = [{"Vessel": k, "ICC_2_1": v["icc"], "CI95": fmt_ci(v["lo"], v["hi"]),
                 "pval": v["pval"], "N": v["n"], "N_outliers": v["n_outliers"]}
                for k, v in ag["icc"].items()]
    pd.DataFrame(icc_rows).round(4).to_csv(data_dir / "cac_agatston_icc.csv", index=False)
    agatston_ba = bland_altman_stats(scores["GT_TOTAL"], scores["PRED_TOTAL"])
    pd.DataFrame([agatston_ba]).round(6).to_csv(
        data_dir / "cac_agatston_bland_altman.csv", index=False)

    make_plots(scores, plots_dir)

    # Per-lesion vessel-label kappa (CIP P79/P183 primary endpoint).
    print("[5/5] Per-lesion vessel-label kappa ...")
    lesion_summary, lesion_per_case = lesion_vessel_kappa_summary(
        gt_dir, pred_dir, dcm_root=dcm_root)
    pd.DataFrame([lesion_summary]).round(6).to_csv(
        data_dir / "cac_lesion_kappa_summary.csv", index=False)
    if not lesion_per_case.empty:
        lesion_per_case.to_csv(data_dir / "cac_per_case_lesions.csv", index=False)
    lesion_confusion(gt_dir, pred_dir, dcm_root=dcm_root).to_csv(
        data_dir / "cac_lesion_confusion_matrix.csv")

    # Submission-style dataset CSVs (DATASE~4-xls layout, multiple narrow CSVs).
    ds_dir = out_dir / "dataset"
    written = write_cac_dataset(ds_dir, scores=scores, per_case=per_case,
                                meta=meta, cm_voxel=cm,
                                cm_severity=ag["severity_cm"])
    print(f"      dataset CSVs ({len(written)}): {ds_dir}")

    # Primary-endpoint tuples (point, lo, hi) for the acceptance evaluator.
    endpoints = primary_endpoint_tuples(
        scores, per_case,
        lesion_kappa=(lesion_summary["kappa"], lesion_summary["ci_lo"],
                      lesion_summary["ci_hi"])
        if np.isfinite(lesion_summary["kappa"]) else None,
    )
    import json
    (out_dir / "primary_endpoints.json").write_text(
        json.dumps({k: list(v) for k, v in endpoints.items()}, indent=2))

    report = md_dir / "cac_report.md"
    write_markdown_report(report, out_dir, agg, scores, per_case, ag, endpoints,
                          bland_altman=agatston_ba,
                          multiclass_prf=multiclass_prf,
                          lesion_kappa_summary=lesion_summary)
    print(f"Report: {report}")
    return endpoints
