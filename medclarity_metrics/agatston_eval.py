"""Per-case Agatston scoring driven by the vendored authoritative lib.

This is the ONLY place Agatston scores are produced. Both the GT mask
(``gt_nrrd/`` or ``gt_nii/``) and the predicted mask (NIfTI/NRRD or raw
DICOM-SEG) are scored against the same DICOM CT volume
(``image_dcm/<series_uid>/``) using ``agaston.py``.

Orientation: ``agaston.align_nifti_to_dicom`` (locally fixed to a plain
``np.transpose(mask, (1, 0, 2))`` — see medclarity_metrics/agaston.py) maps the nnU-Net
masks to the DICOM CT (H, W, D); validated to reproduce the reference Agatston
totals to corr > 0.999.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from . import agaston
from .maskio import find_mask, load_mask
from .strata import VESSEL_LABELS, cac_drs


def align_mask_to_ct(mask: np.ndarray) -> np.ndarray:
    """Repo mask orientation -> DICOM CT orientation."""
    return agaston.align_nifti_to_dicom(mask)


def report_from_multilabel(ct, pixel_spacing, slice_spacings, mask_multilabel) -> dict:
    """Split a multi-label mask into per-artery binaries and score via the lib."""
    m = align_mask_to_ct(mask_multilabel)
    artery_masks = {name: (m == lbl).astype(np.uint8) for lbl, name in VESSEL_LABELS.items()}
    return agaston.compute_calcium_report(ct, artery_masks, pixel_spacing, slice_spacings)


def _scores_from_report(report: dict, prefix: str) -> dict:
    out = {f"{prefix}_{VESSEL_LABELS[lbl]}": float(report[VESSEL_LABELS[lbl]]["agatston_score"])
           for lbl in VESSEL_LABELS}
    out[f"{prefix}_TOTAL"] = float(report["total_agatston_score"])
    return out


def compute_agatston_scores(dcm_root: Path, gt_dir: Path, pred_dir: Path,
                            case_ids: list[str]) -> tuple[pd.DataFrame, list[str]]:
    """Compute GT and predicted Agatston (per-vessel + total) for each case_id.

    The CT volume is loaded once per case and reused for both masks. Returns
    (scores_df keyed by case_id, warnings). Cases whose DICOM dir is missing or
    whose mask shape does not match the CT are skipped with a warning.
    """
    dcm_root, gt_dir, pred_dir = Path(dcm_root), Path(gt_dir), Path(pred_dir)
    rows, warnings = [], []

    for case_id in tqdm(case_ids, desc="[cac] agatston", unit="case"):
        dicom_dir = dcm_root / case_id
        gt_path = find_mask(gt_dir, case_id)
        pred_path = find_mask(pred_dir, case_id)
        if not dicom_dir.is_dir():
            warnings.append(f"no DICOM dir for {case_id}; Agatston skipped")
            continue
        if gt_path is None or pred_path is None:
            warnings.append(f"missing mask for {case_id}; Agatston skipped")
            continue

        ct, px, sps, _ = agaston.load_dicom_series_from_dir(str(dicom_dir))
        gt_mask = np.asarray(load_mask(gt_path, kind="cac", dicom_dir=dicom_dir).data)
        pred_mask = np.asarray(load_mask(pred_path, kind="cac", dicom_dir=dicom_dir).data)

        if align_mask_to_ct(gt_mask).shape != ct.shape:
            warnings.append(
                f"GT mask {gt_mask.shape} vs CT {ct.shape} mismatch for {case_id}; skipped")
            continue
        if align_mask_to_ct(pred_mask).shape != ct.shape:
            warnings.append(
                f"pred mask {pred_mask.shape} vs CT {ct.shape} mismatch for {case_id}; skipped")
            continue

        gt_rep = report_from_multilabel(ct, px, sps, gt_mask)
        pred_rep = report_from_multilabel(ct, px, sps, pred_mask)

        row = {"case_id": case_id, "n_slices": ct.shape[2]}
        row.update(_scores_from_report(gt_rep, "GT"))
        row.update(_scores_from_report(pred_rep, "PRED"))
        row["gt_severity"] = cac_drs(row["GT_TOTAL"])
        row["pred_severity"] = cac_drs(row["PRED_TOTAL"])
        rows.append(row)

    return pd.DataFrame(rows), warnings
