
from typing import List
from pathlib import Path
import numpy as np

from medclarity_metrics.agaston import (
    load_dicom_series_from_dir,
    compute_calcium_scores_from_arrays,
)

from medclarity_metrics.segmentation import (
    eat_per_case_metrics_from_arrays,
    cac_segmentation_metrics_from_arrays,
)

from .utils import (
    find_mask_file,
    load_mask_or_zero,
)


def check_consensus(
    case_dir: Path,
    series_id: str,
    readers: List[Path],
    shape,
    affine,
    dicom_dir: Path,
    return_masks: bool = False,
) -> dict:
    """
    Check consensus between the three primary readers.

    The consensus logic/results are unchanged.

    Optimization:
        - DICOM series is loaded only once.
        - Each reader's EAT mask is loaded only once.
        - Each reader's CAC mask is loaded only once.
        - The six reader comparisons reuse the loaded arrays.
        - If return_masks=True, the already-loaded masks are returned
          so process_case() does not need to load them again.

    Returns:
        {
            "case_id": ...,
            "series_id": ...,
            "eat_passed": bool,
            "cac_passed": bool,
            "EAT": "...",
            "CAC": "...",
            "failures": [...],
        }

    If return_masks=True, also returns:
        "_eat_masks": [...]
        "_cac_masks": [...]
    """

    # =====================================================
    # READER PAIRS
    # =====================================================

    pairs = [
        (0, 1),
        (0, 2),
        (1, 0),
        (1, 2),
        (2, 0),
        (2, 1),
    ]

    # =====================================================
    # LOAD DICOM ONCE
    # =====================================================

    ct_volume, pixel_spacing, slice_spacings, _ = (
        load_dicom_series_from_dir(
            str(dicom_dir)
        )
    )

    row_spacing, col_spacing = pixel_spacing

    slice_spacing = float(
        np.mean(slice_spacings)
    )

    zooms = (
        row_spacing,
        col_spacing,
        slice_spacing,
    )

    # =====================================================
    # LOAD PRIMARY READER MASKS ONCE
    # =====================================================

    eat_masks = []
    cac_masks = []

    for reader in readers:

        # ---------------------------------------------
        # EAT
        # ---------------------------------------------

        eat_path = find_mask_file(
            reader,
            "EAT",
        )

        eat_mask = load_mask_or_zero(
            eat_path,
            shape,
        )

        eat_masks.append(eat_mask)

        # ---------------------------------------------
        # CAC
        # ---------------------------------------------

        cac_path = find_mask_file(
            reader,
            "Calcium",
        )

        cac_mask = load_mask_or_zero(
            cac_path,
            shape,
        )

        cac_masks.append(cac_mask)

    # =====================================================
    # CONSENSUS
    # =====================================================

    failures = []

    for gt_idx, pred_idx in pairs:

        gt_reader = readers[gt_idx]
        pred_reader = readers[pred_idx]

        # -------------------------------------------------
        # Reuse already loaded masks
        # -------------------------------------------------

        eat_gt = eat_masks[gt_idx]
        eat_pred = eat_masks[pred_idx]

        cac_gt = cac_masks[gt_idx]
        cac_pred = cac_masks[pred_idx]

        # =================================================
        # EAT METRICS
        # =================================================

        eat_df = eat_per_case_metrics_from_arrays(
            eat_gt,
            eat_pred,
            zooms,
        )

        eat_dice = float(
            eat_df.iloc[0]["dice"]
        )

        if eat_dice < 0.86:

            failures.append(
                {
                    "structure": "EAT",
                    "gt_reader": gt_reader.name,
                    "pred_reader": pred_reader.name,
                    "dice": eat_dice,
                    "reason": "Dice < 0.86",
                }
            )

        # =================================================
        # CAC METRICS
        # =================================================

        cac_df, _, _ = (
            cac_segmentation_metrics_from_arrays(
                cac_gt,
                cac_pred,
            )
        )

        cac_dice = float(
            cac_df.iloc[0]["binary_dice"]
        )

        # =================================================
        # AGATSTON
        # =================================================

        agat_gt = round(
            compute_calcium_scores_from_arrays(
                ct_volume=ct_volume,
                mask_volume=cac_gt,
                pixel_spacing=pixel_spacing,
                slice_spacings=slice_spacings,
            )["agatston_score"]
        )

        agat_pred = round(
            compute_calcium_scores_from_arrays(
                ct_volume=ct_volume,
                mask_volume=cac_pred,
                pixel_spacing=pixel_spacing,
                slice_spacings=slice_spacings,
            )["agatston_score"]
        )

        # =================================================
        # CAC FAILURE REASONS
        # =================================================

        reason = []

        if cac_dice < 0.89:
            reason.append(
                "Dice < 0.89"
            )

        if agat_gt != agat_pred:
            reason.append(
                "Agatston mismatch"
            )

        if reason:

            failures.append(
                {
                    "structure": "CAC",
                    "gt_reader": gt_reader.name,
                    "pred_reader": pred_reader.name,
                    "dice": cac_dice,
                    "agatston_gt": agat_gt,
                    "agatston_pred": agat_pred,
                    "reason": "; ".join(reason),
                }
            )

    # =====================================================
    # SUMMARIZE EAT FAILURES
    # =====================================================

    eat_summary = " | ".join(
        f"{f['gt_reader']} vs "
        f"{f['pred_reader']}: "
        f"{f['reason']}"
        for f in failures
        if f["structure"] == "EAT"
    )

    # =====================================================
    # SUMMARIZE CAC FAILURES
    # =====================================================

    cac_summary = " | ".join(
        f"{f['gt_reader']} vs "
        f"{f['pred_reader']}: "
        f"{f['reason']}"
        for f in failures
        if f["structure"] == "CAC"
    )

    # =====================================================
    # PASS / FAIL
    # =====================================================

    eat_passed = not any(
        f["structure"] == "EAT"
        for f in failures
    )

    cac_passed = not any(
        f["structure"] == "CAC"
        for f in failures
    )

    # =====================================================
    # RESULT
    # =====================================================

    result = {
        "case_id": case_dir.name,
        "series_id": series_id,

        "eat_passed": eat_passed,
        "cac_passed": cac_passed,

        "EAT": eat_summary,
        "CAC": cac_summary,

        "failures": failures,
    }

    # =====================================================
    # OPTIONAL INTERNAL MASK RETURN
    # =====================================================
    #
    # Used by process_case() to avoid loading the same
    # masks a second time.
    #
    # These keys are only present when explicitly requested.
    # =====================================================

    if return_masks:

        result["_eat_masks"] = eat_masks
        result["_cac_masks"] = cac_masks

    return result