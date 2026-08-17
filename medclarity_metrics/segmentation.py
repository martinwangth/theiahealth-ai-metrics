"""Mask-based segmentation metrics (no DICOM / HU needed).

* CAC: multiclass (LAD/LCX/RCA/LM) and binary foreground Dice, voxel kappas,
  pooled confusion matrices and micro overlap stats.
* EAT: binary EAT volume (cm^3 from mask zooms), Dice, over/under-seg
  volume, relative volume error and voxel kappa.

Cases are matched GT<->pred by identical case id. Masks may be NIfTI, Slicer
NRRD, or DICOM-SEG when a DICOM CT root is supplied.
"""

from __future__ import annotations
from tqdm import tqdm
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from .maskio import find_mask, list_masks, load_mask, strip_mask_suffix
from .stats import (
    dice_from_counts,
    kappa_from_confusion,
    safe_cohen_kappa,
    safe_ratio,
)
from .strata import FG_LABELS, N_CLASSES, VESSEL_LABELS


# ---------------------------------------------------------------------------
# Per-case worker
# ---------------------------------------------------------------------------

def _process_cac_case(
    pf: Path,
    gt_dir: Path,
    meta_dict: Dict,
    dcm_root: Path | None = None,
):
    """
    Process one CAC case.

    Returns:
        {
            "status": "ok" | "not_in_meta" | "missing_gt" | "shape_mismatch",
            "case_id": str,
            "row": dict | None,
            "case_cm": np.ndarray | None,
            "global_bin": dict | None,
            "global_mc": dict | None,
            "per_label_dice": dict | None,
        }
    """

    case_id = strip_mask_suffix(pf)

    # ------------------------------------------------------------
    # Metadata check
    # ------------------------------------------------------------
    if case_id not in meta_dict:
        return {
            "status": "not_in_meta",
            "case_id": case_id,
            "row": None,
            "case_cm": None,
            "global_bin": None,
            "global_mc": None,
            "per_label_dice": None,
        }

    # ------------------------------------------------------------
    # Find GT
    # ------------------------------------------------------------
    gf = find_mask(gt_dir, case_id)

    if gf is None:
        return {
            "status": "missing_gt",
            "case_id": case_id,
            "row": None,
            "case_cm": None,
            "global_bin": None,
            "global_mc": None,
            "per_label_dice": None,
        }

    # ------------------------------------------------------------
    # Load masks
    # ------------------------------------------------------------
    dicom_dir = (
        Path(dcm_root) / case_id
        if dcm_root is not None
        else None
    )

    pred = load_mask(
        pf,
        kind="cac",
        dicom_dir=dicom_dir,
    ).data.astype(np.int16, copy=False)

    ref = load_mask(
        gf,
        kind="cac",
        dicom_dir=dicom_dir,
    ).data.astype(np.int16, copy=False)

    if pred.shape != ref.shape:
        return {
            "status": "shape_mismatch",
            "case_id": case_id,
            "row": None,
            "case_cm": None,
            "global_bin": None,
            "global_mc": None,
            "per_label_dice": None,
        }

    # ------------------------------------------------------------
    # Multiclass confusion matrix
    #
    # Rows    = GT
    # Columns = prediction
    # ------------------------------------------------------------
    case_cm = np.bincount(
        ref.ravel().astype(np.int64) * N_CLASSES
        + pred.ravel().astype(np.int64),
        minlength=N_CLASSES * N_CLASSES,
    ).reshape(N_CLASSES, N_CLASSES).astype(np.int64, copy=False)

    # ------------------------------------------------------------
    # Per-label statistics
    # ------------------------------------------------------------
    global_mc = {
        l: {"tp": 0, "fp": 0, "fn": 0}
        for l in FG_LABELS
    }

    per_label_dice = {
        l: np.nan
        for l in FG_LABELS
    }

    label_dices = []

    for lbl in FG_LABELS:
        tp = int(case_cm[lbl, lbl])
        fp = int(case_cm[:, lbl].sum() - tp)
        fn = int(case_cm[lbl, :].sum() - tp)

        global_mc[lbl]["tp"] = tp
        global_mc[lbl]["fp"] = fp
        global_mc[lbl]["fn"] = fn

        # Preserve original behavior: don't calculate Dice for
        # a case with no GT foreground.
        if np.count_nonzero(ref) > 0:
            d = dice_from_counts(tp, fp, fn)

            if not np.isnan(d):
                per_label_dice[lbl] = d
                label_dices.append(d)

    mc_case_dice = (
        float(np.mean(label_dices))
        if label_dices
        else np.nan
    )

    # ------------------------------------------------------------
    # Binary foreground vs background
    # ------------------------------------------------------------
    ref_fg = ref > 0
    pred_fg = pred > 0

    b_tp = int(np.count_nonzero(ref_fg & pred_fg))
    b_fp = int(np.count_nonzero(~ref_fg & pred_fg))
    b_fn = int(np.count_nonzero(ref_fg & ~pred_fg))
    b_tn = int(np.count_nonzero(~ref_fg & ~pred_fg))

    global_bin = {
        "tp": b_tp,
        "fp": b_fp,
        "fn": b_fn,
        "tn": b_tn,
    }

    if np.count_nonzero(ref) > 0:
        bin_case_dice = dice_from_counts(
            b_tp,
            b_fp,
            b_fn,
        )
    else:
        bin_case_dice = np.nan

    # ------------------------------------------------------------
    # Voxel kappas
    # ------------------------------------------------------------
    bin_cm = np.array(
        [
            [b_tn, b_fp],
            [b_fn, b_tp],
        ],
        dtype=np.float64,
    )

    kappa_bin = kappa_from_confusion(bin_cm)
    kappa_mc_all = kappa_from_confusion(case_cm)

    # Foreground multiclass kappa
    fg_mask = np.isin(ref, FG_LABELS)

    if (
        fg_mask.any()
        and np.unique(
            np.concatenate([
                ref[fg_mask],
                pred[fg_mask],
            ])
        ).size >= 2
    ):
        kappa_mc_fg = safe_cohen_kappa(
            ref[fg_mask],
            pred[fg_mask],
            labels=FG_LABELS,
        )
    else:
        kappa_mc_fg = np.nan

    # ------------------------------------------------------------
    # Per-case result
    # ------------------------------------------------------------
    row = {
        "case_id": case_id,
        "multiclass_dice": mc_case_dice,
        "binary_dice": bin_case_dice,
        "kappa_binary": kappa_bin,
        "kappa_multiclass_all": kappa_mc_all,
        "kappa_multiclass_fg": kappa_mc_fg,
    }

    return {
        "status": "ok",
        "case_id": case_id,
        "row": row,
        "case_cm": case_cm,
        "global_bin": global_bin,
        "global_mc": global_mc,
        "per_label_dice": per_label_dice,
    }




def _process_eat_case(
    pf: Path,
    gt_dir: Path,
    meta_dict: Dict,
    dcm_root: Path | None = None,
):
    """
    Process one EAT case.

    Returns:
        {
            "status": "ok"
                | "not_in_meta"
                | "missing_gt"
                | "shape_mismatch"
                | "voxel_mismatch",
            "case_id": str,
            "row": dict | None,
        }
    """

    case_id = strip_mask_suffix(pf)

    # ---------------------------------------------------------
    # Metadata
    # ---------------------------------------------------------

    if case_id not in meta_dict:
        return {
            "status": "not_in_meta",
            "case_id": case_id,
            "row": None,
        }

    # ---------------------------------------------------------
    # GT
    # ---------------------------------------------------------

    gf = find_mask(gt_dir, case_id)

    if gf is None:
        return {
            "status": "missing_gt",
            "case_id": case_id,
            "row": None,
        }

    # ---------------------------------------------------------
    # Load masks
    # ---------------------------------------------------------

    dicom_dir = (
        Path(dcm_root) / case_id
        if dcm_root is not None
        else None
    )

    p_mask = load_mask(
        pf,
        kind="eat",
        dicom_dir=dicom_dir,
    )

    g_mask = load_mask(
        gf,
        kind="eat",
        dicom_dir=dicom_dir,
    )

    pred = np.asarray(p_mask.data) > 0
    gt = np.asarray(g_mask.data) > 0

    # ---------------------------------------------------------
    # Shape
    # ---------------------------------------------------------

    if pred.shape != gt.shape:
        return {
            "status": "shape_mismatch",
            "case_id": case_id,
            "row": None,
        }

    # ---------------------------------------------------------
    # Voxel spacing
    # ---------------------------------------------------------

    gz = g_mask.zooms
    pz = p_mask.zooms

    if not np.allclose(gz, pz, rtol=1e-4):
        return {
            "status": "voxel_mismatch",
            "case_id": case_id,
            "row": None,
        }

    # ---------------------------------------------------------
    # Voxel volume
    # ---------------------------------------------------------

    vox_cm3 = voxel_volume_cm3(gz)

    # ---------------------------------------------------------
    # Confusion counts
    # ---------------------------------------------------------

    tp = int(np.count_nonzero(gt & pred))
    fp = int(np.count_nonzero(~gt & pred))
    fn = int(np.count_nonzero(gt & ~pred))

    # TN can be obtained without another full boolean operation.
    tn = gt.size - tp - fp - fn

    # ---------------------------------------------------------
    # Volumes
    # ---------------------------------------------------------

    gt_vol = (tp + fn) * vox_cm3
    pred_vol = (tp + fp) * vox_cm3

    union = (
        (tp + fn)
        + (tp + fp)
    )

    dice = (
        (2.0 * tp) / union
        if union > 0
        else np.nan
    )

    rel_err = (
        abs(pred_vol - gt_vol)
        / gt_vol
        * 100.0
        if gt_vol > 0
        else np.nan
    )

    # ---------------------------------------------------------
    # Kappa
    # ---------------------------------------------------------

    kappa = kappa_from_confusion(
        np.array(
            [
                [tn, fp],
                [fn, tp],
            ],
            dtype=np.float64,
        )
    )

    # ---------------------------------------------------------
    # Result
    # ---------------------------------------------------------

    row = {
        "case_id": case_id,
        "gt_eat_vol_cm3": gt_vol,
        "pred_eat_vol_cm3": pred_vol,
        "abs_vol_diff_cm3": abs(pred_vol - gt_vol),
        "relative_vol_error_pct": rel_err,
        "dice": dice,
        "over_vol_cm3": fp * vox_cm3,
        "under_vol_cm3": fn * vox_cm3,
        "kappa_binary": kappa,
        "_tp": tp,
        "_fp": fp,
        "_fn": fn,
        "_tn": tn,
    }

    return {
        "status": "ok",
        "case_id": case_id,
        "row": row,
    }




# ---------------------------------------------------------------------------
# CAC segmentation
# ---------------------------------------------------------------------------

def cac_segmentation_metrics(
    gt_dir: Path,
    pred_dir: Path,
    meta_dict: Dict,
    dcm_root: Path | None = None,
    max_workers: int | None = None,
):
    """
    Return:
        per_case_df,
        aggregates dict,
        pooled 5x5 confusion matrix

    Cases are processed in parallel, while aggregation is performed
    serially to avoid synchronization issues.
    """
    """
    max_workers=None:
        Use available CPU threads minus one, capped at 16.
    """

    if max_workers is None:
        max_workers = min(
            16,
            max(1, (os.cpu_count() or 1) - 1),
        )

    print(f"Using {max_workers} worker threads")

    pred_files = list_masks(pred_dir)

    #print("len prediction files:", len(pred_files))

    # ------------------------------------------------------------------
    # Parallel per-case processing
    # ------------------------------------------------------------------

    rows = []

    cm_multiclass = np.zeros(
        (N_CLASSES, N_CLASSES),
        dtype=np.int64,
    )

    global_bin = {
        "tp": 0,
        "fp": 0,
        "fn": 0,
        "tn": 0,
    }

    global_mc = {
        l: {
            "tp": 0,
            "fp": 0,
            "fn": 0,
        }
        for l in FG_LABELS
    }

    per_label_case_dice = {
        l: []
        for l in FG_LABELS
    }

    skipped = 0

    # ThreadPoolExecutor.map preserves the order of pred_files.
    # That makes the resulting DataFrame ordering deterministic.
    with ThreadPoolExecutor(
        max_workers=max_workers,
        thread_name_prefix="cac",
    ) as executor:

        results = executor.map(
            _process_cac_case,
            pred_files,
            [gt_dir] * len(pred_files),
            [meta_dict] * len(pred_files),
            [dcm_root] * len(pred_files),
        )

        for result in tqdm(
            results,
            total = len(pred_files),
            desc  =   "CAC seg. metrics",
            unit  =     "iteration",
            dynamic_ncols = True,):


            status = result["status"]

            # ----------------------------------------------------------
            # Skipped cases
            ## ----------------------------------------------------------
            #if status != "ok":
            #    skipped += 1
#
            #    if status == "not_in_meta":
            #        #print(
            #        #    f"{result['case_id']} "
            #        #    "NOT IN META DICT, SKIP"
            #        #)
#
            #    elif status == "shape_mismatch":
            #        #print(
            #        #    f"shape mismatch, skipping "
            #        #    f"{result['case_id']}"
            #        #)
#
            #    continue

            if status != "ok":
                skipped += 1
                continue

            # ----------------------------------------------------------
            # Aggregate successful case
            # ----------------------------------------------------------
            rows.append(result["row"])

            case_cm = np.asarray(
                    result["case_cm"],
                    dtype=np.int64,
                )

            cm_multiclass += case_cm

            # Binary
            case_bin = result["global_bin"]

            for k in global_bin:
                global_bin[k] += case_bin[k]

            # Multiclass
            case_mc = result["global_mc"]

            for lbl in FG_LABELS:
                global_mc[lbl]["tp"] += case_mc[lbl]["tp"]
                global_mc[lbl]["fp"] += case_mc[lbl]["fp"]
                global_mc[lbl]["fn"] += case_mc[lbl]["fn"]

            # Per-label case Dice
            case_dice = result["per_label_dice"]

            for lbl in FG_LABELS:
                d = case_dice[lbl]

                if not np.isnan(d):
                    per_label_case_dice[lbl].append(d)

    # ------------------------------------------------------------------
    # Per-case dataframe
    # ------------------------------------------------------------------

    per_case = pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Aggregates
    # ------------------------------------------------------------------

    agg = {}

    agg["n_cases"] = len(per_case)
    agg["n_skipped"] = skipped

    agg["mc_macro_per_case"] = (
        float(per_case["multiclass_dice"].mean(skipna=True))
        if len(per_case)
        else np.nan
    )

    agg["bin_macro_per_case"] = (
        float(per_case["binary_dice"].mean(skipna=True))
        if len(per_case)
        else np.nan
    )

    # ------------------------------------------------------------------
    # Macro Dice across labels
    # ------------------------------------------------------------------

    per_label_mean = {
        l: (
            float(np.mean(per_label_case_dice[l]))
            if per_label_case_dice[l]
            else np.nan
        )
        for l in FG_LABELS
    }

    agg["per_label_macro"] = per_label_mean

    valid_label_means = [
        x for x in per_label_mean.values()
        if not np.isnan(x)
    ]

    agg["mc_macro_per_label"] = (
        float(np.mean(valid_label_means))
        if valid_label_means
        else np.nan
    )

    # ------------------------------------------------------------------
    # Micro multiclass Dice
    # ------------------------------------------------------------------

    tot_tp = sum(
        global_mc[l]["tp"]
        for l in FG_LABELS
    )

    tot_fp = sum(
        global_mc[l]["fp"]
        for l in FG_LABELS
    )

    tot_fn = sum(
        global_mc[l]["fn"]
        for l in FG_LABELS
    )

    agg["mc_micro"] = dice_from_counts(
        tot_tp,
        tot_fp,
        tot_fn,
    )

    # ------------------------------------------------------------------
    # Binary micro metrics
    # ------------------------------------------------------------------

    agg["bin_micro_dice"] = dice_from_counts(
        global_bin["tp"],
        global_bin["fp"],
        global_bin["fn"],
    )

    agg["bin_iou"] = safe_ratio(
        global_bin["tp"],
        global_bin["tp"]
        + global_bin["fp"]
        + global_bin["fn"],
    )

    agg["bin_sensitivity"] = safe_ratio(
        global_bin["tp"],
        global_bin["tp"]
        + global_bin["fn"],
    )

    agg["bin_precision"] = safe_ratio(
        global_bin["tp"],
        global_bin["tp"]
        + global_bin["fp"],
    )

    agg["bin_specificity"] = safe_ratio(
        global_bin["tn"],
        global_bin["tn"]
        + global_bin["fp"],
    )

    agg["global_binary"] = global_bin

    # ------------------------------------------------------------------
    # Micro Dice per vessel
    # ------------------------------------------------------------------

    dice_per_label_micro = {}

    for lbl in FG_LABELS:
        tp = cm_multiclass[lbl, lbl]
        fp = cm_multiclass[:, lbl].sum() - tp
        fn = cm_multiclass[lbl, :].sum() - tp

        dice_per_label_micro[
            VESSEL_LABELS[lbl]
        ] = dice_from_counts(
            tp,
            fp,
            fn,
        )

    agg["dice_per_label_micro"] = dice_per_label_micro

    return per_case, agg, cm_multiclass

# --------------------------------------------------------------------------- #
# EAT per-case volume metrics
# --------------------------------------------------------------------------- #
def voxel_volume_cm3(zooms: tuple[float, float, float]) -> float:
    """cm^3 per voxel from mask zooms (mm) -> /1000."""
    return float(np.prod([float(z) for z in zooms])) / 1000.0


def eat_per_case_metrics(
    gt_dir: Path,
    pred_dir: Path,
    meta_dict: Dict,
    dcm_root: Path | None = None,
    max_workers: int | None = None,
) -> pd.DataFrame:
    """
    Calculate EAT per-case metrics in parallel.

    Returns
    -------
    pd.DataFrame
        One row per successfully processed case.

    Processing is parallelized across cases.
    tqdm advances as each case completes.
    """

    # ---------------------------------------------------------
    # Workers
    # ---------------------------------------------------------

    if max_workers is None:
        max_workers = min(
            16,
            max(
                1,
                (os.cpu_count() or 1) - 1,
            ),
        )

    pred_files = list_masks(pred_dir)

    n_cases = len(pred_files)

    print(
        f"Using {max_workers} worker threads "
        f"for EAT ({n_cases} cases)"
    )

    if n_cases == 0:
        return pd.DataFrame()

    # ---------------------------------------------------------
    # Results
    # ---------------------------------------------------------

    rows = []

    skipped = 0

    # ---------------------------------------------------------
    # Parallel processing
    # ---------------------------------------------------------

    with ThreadPoolExecutor(
        max_workers=max_workers,
        thread_name_prefix="eat",
    ) as executor:

        futures = {
            executor.submit(
                _process_eat_case,
                pf,
                gt_dir,
                meta_dict,
                dcm_root,
            ): pf
            for pf in pred_files
        }

        # -----------------------------------------------------
        # tqdm
        # -----------------------------------------------------

        with tqdm(
            total=n_cases,
            desc="EAT seg. metrics",
            unit=" ",
            dynamic_ncols=True,
            smoothing=0.05,
        ) as pbar:

            for future in as_completed(futures):

                pf = futures[future]

                try:
                    result = future.result()

                except Exception as exc:

                    case_id = strip_mask_suffix(pf)

                    skipped += 1

                    tqdm.write(
                        f"[ERROR] {case_id}: {exc}"
                    )

                    pbar.update(1)

                    continue

                # -------------------------------------------------
                # Progress immediately when this case finishes
                # -------------------------------------------------

                pbar.update(1)

                status = result["status"]

                # -------------------------------------------------
                # Skipped
                # -------------------------------------------------

                if status != "ok":
                    skipped += 1
                    continue

                # -------------------------------------------------
                # Successful
                # -------------------------------------------------

                rows.append(
                    result["row"]
                )

    # ---------------------------------------------------------
    # DataFrame
    # ---------------------------------------------------------

    per_case = pd.DataFrame(rows)

    # as_completed() returns completion order,
    # so restore deterministic case ordering.
    if not per_case.empty:
        per_case = (
            per_case
            .sort_values("case_id")
            .reset_index(drop=True)
        )

    print(
        f"EAT complete: "
        f"{len(per_case)}/{n_cases} cases processed"
        f" ({skipped} skipped)"
    )

    return per_case



def eat_per_case_metrics_from_arrays(
    gt: np.ndarray,
    pred: np.ndarray,
    zooms: tuple[float, float, float],
) -> pd.DataFrame:
    """
    In-memory equivalent of eat_per_case_metrics(gt_dir, pred_dir).
    Fully matches output schema and computations.
    """

    gt = gt.astype(bool)
    pred = pred.astype(bool)

    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: {gt.shape} vs {pred.shape}")

    # -----------------------------------------------------
    # voxel volume (cm^3)
    # -----------------------------------------------------
    def voxel_volume_cm3(z):
        return float(np.prod([float(v) for v in z])) / 1000.0

    vox_cm3 = voxel_volume_cm3(zooms)

    # -----------------------------------------------------
    # confusion counts
    # -----------------------------------------------------
    tp = int(np.count_nonzero(gt & pred))
    fp = int(np.count_nonzero(~gt & pred))
    fn = int(np.count_nonzero(gt & ~pred))
    tn = int(np.count_nonzero(~gt & ~pred))

    # -----------------------------------------------------
    # volumes
    # -----------------------------------------------------
    gt_vol = (tp + fn) * vox_cm3
    pred_vol = (tp + fp) * vox_cm3

    union = (tp + fn) + (tp + fp)
    dice = (2.0 * tp) / union if union > 0 else np.nan

    rel_err = (
        abs(pred_vol - gt_vol) / gt_vol * 100.0
        if gt_vol > 0
        else np.nan
    )

    kappa = kappa_from_confusion(
        np.array([[tn, fp], [fn, tp]], dtype=np.float64)
    )


    return pd.DataFrame([{
        "gt_eat_vol_cm3": gt_vol,
        "pred_eat_vol_cm3": pred_vol,
        "abs_vol_diff_cm3": abs(pred_vol - gt_vol),
        "relative_vol_error_pct": rel_err,
        "dice": dice,
        "over_vol_cm3": fp * vox_cm3,
        "under_vol_cm3": fn * vox_cm3,
        "kappa_binary": kappa,
        "_tp": tp,
        "_fp": fp,
        "_fn": fn,
        "_tn": tn,
    }])

def cac_segmentation_metrics_from_arrays(
    gt: np.ndarray,
    pred: np.ndarray,
):
    """
    In-memory version of cac_segmentation_metrics (no I/O).
    Returns:
        per_case_df (1 row),
        aggregates dict,
        confusion matrix (5x5)
    """

    if gt.shape != pred.shape:
        raise ValueError(f"Shape mismatch: {gt.shape} vs {pred.shape}")

    N_CLASSES = 5
    FG_LABELS = [1, 2, 3, 4]

    cm_multiclass = np.zeros((N_CLASSES, N_CLASSES), dtype=np.int64)
    global_bin = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}

    per_label_dices = []
    per_label_case_dice = {}

    gt_flat = gt.ravel()
    pred_flat = pred.ravel()

    # ---------------------------------------------------------
    # multiclass confusion matrix (5x5)
    # ---------------------------------------------------------
    for t in range(N_CLASSES):
        gt_t = gt_flat == t
        for p in range(N_CLASSES):
            cm_multiclass[t, p] = np.count_nonzero(gt_t & (pred_flat == p))

    # ---------------------------------------------------------
    # per-label dice + micro stats
    # ---------------------------------------------------------
    global_mc = {l: {"tp": 0, "fp": 0, "fn": 0} for l in FG_LABELS}

    for lbl in FG_LABELS:
        tp = int(cm_multiclass[lbl, lbl])
        fp = int(cm_multiclass[:, lbl].sum() - tp)
        fn = int(cm_multiclass[lbl, :].sum() - tp)

        global_mc[lbl]["tp"] += tp
        global_mc[lbl]["fp"] += fp
        global_mc[lbl]["fn"] += fn

        d = dice_from_counts(tp, fp, fn)
        per_label_case_dice[lbl] = d

        if not np.isnan(d):
            per_label_dices.append(d)

    mc_case_dice = float(np.mean(per_label_dices)) if per_label_dices else np.nan

    # ---------------------------------------------------------
    # binary metrics
    # ---------------------------------------------------------
    gt_fg = gt > 0
    pred_fg = pred > 0

    b_tp = int(np.count_nonzero(gt_fg & pred_fg))
    b_fp = int(np.count_nonzero(~gt_fg & pred_fg))
    b_fn = int(np.count_nonzero(gt_fg & ~pred_fg))
    b_tn = int(np.count_nonzero(~gt_fg & ~pred_fg))

    global_bin["tp"] = b_tp
    global_bin["fp"] = b_fp
    global_bin["fn"] = b_fn
    global_bin["tn"] = b_tn

    bin_case_dice = dice_from_counts(b_tp, b_fp, b_fn)

    bin_cm = np.array([[b_tn, b_fp], [b_fn, b_tp]], dtype=np.float64)
    kappa_bin = kappa_from_confusion(bin_cm)

    # multiclass kappa (all labels)
    kappa_mc_all = kappa_from_confusion(cm_multiclass)

    # fg kappa (safe)
    fg_mask = np.isin(gt, FG_LABELS)
    if fg_mask.any() and np.unique(np.concatenate([gt[fg_mask], pred[fg_mask]])).size >= 2:
        kappa_mc_fg = safe_cohen_kappa(gt[fg_mask], pred[fg_mask], labels=FG_LABELS)
    else:
        kappa_mc_fg = np.nan

    # ---------------------------------------------------------
    # per-case dataframe (same structure as file version)
    # ---------------------------------------------------------
    per_case = pd.DataFrame([{
        "multiclass_dice": mc_case_dice,
        "binary_dice": bin_case_dice,
        "kappa_binary": kappa_bin,
        "kappa_multiclass_all": kappa_mc_all,
        "kappa_multiclass_fg": kappa_mc_fg,
    }])

    # ---------------------------------------------------------
    # aggregates (same spirit as original)
    # ---------------------------------------------------------
    tot_tp = sum(global_mc[l]["tp"] for l in FG_LABELS)
    tot_fp = sum(global_mc[l]["fp"] for l in FG_LABELS)
    tot_fn = sum(global_mc[l]["fn"] for l in FG_LABELS)

    per_label_mean = {
        l: dice_from_counts(
            global_mc[l]["tp"],
            global_mc[l]["fp"],
            global_mc[l]["fn"],
        )
        for l in FG_LABELS
    }

    agg = {
        "mc_macro_per_case": mc_case_dice,
        "bin_macro_per_case": bin_case_dice,
        "per_label_macro": per_label_mean,
        "mc_macro_per_label": float(np.nanmean(list(per_label_mean.values()))),
        "mc_micro": dice_from_counts(tot_tp, tot_fp, tot_fn),
        "bin_micro_dice": dice_from_counts(b_tp, b_fp, b_fn),
        "bin_iou": safe_ratio(b_tp, b_tp + b_fp + b_fn),
        "bin_sensitivity": safe_ratio(b_tp, b_tp + b_fn),
        "bin_precision": safe_ratio(b_tp, b_tp + b_fp),
        "bin_specificity": safe_ratio(b_tn, b_tn + b_fp),
        "global_binary": global_bin,
        "dice_per_label_micro": per_label_mean,
    }

    return per_case, agg, cm_multiclass