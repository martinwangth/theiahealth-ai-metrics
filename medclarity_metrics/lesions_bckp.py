"""Per-lesion vessel-label analysis for the CAC pipeline.

The CIP primary endpoint at P79 / P183 is the kappa of vessel-label
assignment to calcified lesions — i.e. each connected calcified component is
classified as LM / LAD / LCX / RCA. This is a per-lesion categorical
problem, distinct from the per-voxel kappa already reported in
``medclarity_metrics/segmentation.py`` as ``kappa_multiclass_fg``.

This module implements that per-lesion view:

  * lesions are derived from the **binary GT foreground** via
    ``scipy.ndimage.label`` (6-connectivity by default — the same neighbourhood
    convention used by SPSS / nQuery and by upstream CT calcium-scoring tools).
  * each labelled component is assigned a single vessel label from each mask
    by majority voxel vote (NaN if the component has zero voxels in that mask
    — i.e. a false-negative lesion).
  * GT-derived components with no overlap in the predicted mask are still
    counted, with the predicted label taken from the predicted mask at the
    GT component (NaN if absent). False-positive lesions (in predicted only)
    are also enumerated and reported separately.

The point estimate is Cohen's unweighted kappa pooled across lesions from
all cases; the 95% CI is the same non-parametric bootstrap used everywhere
else (``stats.bootstrap_kappa_ci``).

This is the statistic that the CIP P615/P617 acceptance criterion
("kappa lower bound > 0.80") is written against.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

from .maskio import find_mask, list_masks, load_mask, strip_mask_suffix
from .stats import bootstrap_kappa_ci, bootstrap_kappa_summary
from .strata import FG_LABELS, VESSEL_LABELS


# 6-connectivity (face neighbours only) — matches CT calcium tooling.
_CONNECTIVITY = ndimage.generate_binary_structure(3, 1)


def _majority_label(ref_or_pred: np.ndarray, component_mask: np.ndarray) -> "int | float":
    """Return the majority foreground label of ``ref_or_pred`` inside ``component_mask``.

    NaN if the component has no foreground voxels in the input mask.
    """
    vals = ref_or_pred[component_mask]
    fg = vals[np.isin(vals, FG_LABELS)]
    if fg.size == 0:
        return np.nan
    # bincount is fastest; cap at max label + 1.
    counts = np.bincount(fg.astype(np.int64), minlength=max(FG_LABELS) + 1)
    return int(np.argmax(counts))


def lesions_from_case(ref: np.ndarray, pred: np.ndarray,
                      include_missed: bool = False
                      ) -> tuple[list[int], list[int], int, int]:
    """Return (gt_labels, pred_labels, n_missed_lesions, n_fp_lesions) for one case.

    Lesions are connected components of the binary GT foreground. For each
    GT lesion the predicted vessel label is the majority predicted label
    inside the same component; lesions with no predicted foreground voxel
    are counted as ``n_missed_lesions`` and *excluded* from the kappa pair
    list by default (per CIP P79/P183: the endpoint is "assign the correct
    vessel label", which is undefined for a lesion the model never detected
    — those are sensitivity failures, not classification failures).

    Set ``include_missed=True`` to use the strict variant where missed
    lesions enter the pair list with predicted label = 0 (background) so
    kappa is penalised by detection failures as well.

    False-positive lesions (predicted-only components with no GT overlap)
    are always counted and returned separately; they are excluded from the
    kappa because they are also a sensitivity / specificity matter, not a
    vessel-label classification matter.
    """
    if ref.shape != pred.shape:
        raise ValueError(f"shape mismatch: ref {ref.shape} vs pred {pred.shape}")

    ref_fg = np.isin(ref, FG_LABELS)
    pred_fg = np.isin(pred, FG_LABELS)
    if not ref_fg.any():
        n_fp = int(ndimage.label(pred_fg, _CONNECTIVITY)[1])
        return [], [], 0, n_fp

    gt_components, n_gt = ndimage.label(ref_fg, _CONNECTIVITY)
    gt_labels: list[int] = []
    pred_labels: list[int] = []
    n_missed = 0
    for cid in range(1, n_gt + 1):
        comp = gt_components == cid
        g = _majority_label(ref, comp)
        p = _majority_label(pred, comp)
        if not np.isfinite(g):
            continue
        if not np.isfinite(p):
            n_missed += 1
            if include_missed:
                gt_labels.append(int(g))
                pred_labels.append(0)
            continue
        gt_labels.append(int(g))
        pred_labels.append(int(p))

    pred_components, n_pred = ndimage.label(pred_fg, _CONNECTIVITY)
    n_fp = 0
    for cid in range(1, n_pred + 1):
        comp = pred_components == cid
        if not ref_fg[comp].any():
            n_fp += 1
    return gt_labels, pred_labels, n_missed, n_fp


def lesion_vessel_kappa_summary(gt_dir: Path, pred_dir: Path,
                                dcm_root: Path | None = None,
                                include_missed: bool = False,
                                n_boot: int = 2000, seed: int = 0
                                ) -> tuple[dict, pd.DataFrame]:
    """Pooled per-lesion vessel-label kappa summary and per-case audit trail."""
    gt_dir = Path(gt_dir)
    pred_dir = Path(pred_dir)
    all_gt: list[int] = []
    all_pr: list[int] = []
    rows = []
    for pf in list_masks(pred_dir):
        case_id = strip_mask_suffix(pf)
        gf = find_mask(gt_dir, case_id)
        if gf is None:
            continue
        dicom_dir = (Path(dcm_root) / case_id) if dcm_root is not None else None
        ref = load_mask(gf, kind="cac", dicom_dir=dicom_dir).data.astype(np.int16)
        pred = load_mask(pf, kind="cac", dicom_dir=dicom_dir).data.astype(np.int16)
        if ref.shape != pred.shape:
            continue
        gts, prs, n_missed, n_fp = lesions_from_case(
            ref, pred, include_missed=include_missed)
        all_gt.extend(gts)
        all_pr.extend(prs)
        n_match = int(sum(1 for g, p in zip(gts, prs) if g == p))
        n_detected = len(gts) - (n_missed if include_missed else 0)
        rows.append({
            "case_id": case_id,
            "n_gt_lesions": len(gts) + (0 if include_missed else n_missed),
            "n_detected_lesions": n_detected,
            "n_matched_lesions": n_match,
            "n_missed_lesions": n_missed,
            "n_fp_lesions": n_fp,
            "vessel_match_rate": (n_match / max(1, n_detected)) if n_detected else np.nan,
        })
    per_case = pd.DataFrame(rows)
    labels = ([0] + FG_LABELS) if include_missed else list(FG_LABELS)
    if len(all_gt) < 2:
        summary = bootstrap_kappa_summary(
            np.asarray(all_gt), np.asarray(all_pr), labels=labels,
            weights=None, n_boot=n_boot, seed=seed)
    else:
        summary = bootstrap_kappa_summary(
            np.asarray(all_gt), np.asarray(all_pr), labels=labels,
            weights=None, n_boot=n_boot, seed=seed)
    summary.update({
        "include_missed": bool(include_missed),
        "n_cases": int(len(per_case)),
        "n_gt_lesions": int(per_case["n_gt_lesions"].sum()) if not per_case.empty else 0,
        "n_detected_lesions": int(per_case["n_detected_lesions"].sum()) if not per_case.empty else 0,
        "n_missed_lesions": int(per_case["n_missed_lesions"].sum()) if not per_case.empty else 0,
        "n_fp_lesions": int(per_case["n_fp_lesions"].sum()) if not per_case.empty else 0,
    })
    return summary, per_case


def lesion_vessel_kappa(gt_dir: Path, pred_dir: Path,
                        dcm_root: Path | None = None,
                        include_missed: bool = False,
                        n_boot: int = 2000, seed: int = 0
                        ) -> tuple[float, tuple[float, float], pd.DataFrame]:
    """Pooled per-lesion vessel-label Cohen's kappa with bootstrap 95% CI.

    Default (``include_missed=False``) computes kappa over **detected** GT
    lesions only — i.e. it measures vessel-label classification accuracy
    conditional on detection. This matches CIP P79/P183 wording.

    Returns (point, (lo, hi), per_case_df). The per-case frame carries
    n_gt_lesions, n_detected_lesions, n_matched_lesions (correct vessel
    label), n_missed_lesions and n_fp_lesions for the audit trail.
    """
    summary, per_case = lesion_vessel_kappa_summary(
        gt_dir, pred_dir, dcm_root=dcm_root, include_missed=include_missed,
        n_boot=n_boot, seed=seed)
    return (
        float(summary["kappa"]),
        (float(summary["ci_lo"]), float(summary["ci_hi"])),
        per_case,
    )


def lesion_confusion(gt_dir: Path, pred_dir: Path, dcm_root: Path | None = None) -> pd.DataFrame:
    """Return a 5×5 per-lesion confusion matrix (rows = GT, cols = Pred).

    Row/column 0 is the "missed lesion" sentinel (GT lesion with no
    foreground voxel in the prediction).
    """
    cm = np.zeros((5, 5), dtype=np.int64)
    for pf in list_masks(Path(pred_dir)):
        case_id = strip_mask_suffix(pf)
        gf = find_mask(Path(gt_dir), case_id)
        if gf is None:
            continue
        dicom_dir = (Path(dcm_root) / case_id) if dcm_root is not None else None
        ref = load_mask(gf, kind="cac", dicom_dir=dicom_dir).data.astype(np.int16)
        pred = load_mask(pf, kind="cac", dicom_dir=dicom_dir).data.astype(np.int16)
        if ref.shape != pred.shape:
            continue
        # Use the strict variant for the confusion matrix so the
        # missed/background row/column is visible to the auditor.
        gts, prs, _, _ = lesions_from_case(ref, pred, include_missed=True)
        for g, p in zip(gts, prs):
            cm[g, p] += 1
    labels = ["missed/none"] + [VESSEL_LABELS[i] for i in FG_LABELS]
    df = pd.DataFrame(cm, index=labels, columns=labels)
    df.index.name = "True\\Pred"
    return df
