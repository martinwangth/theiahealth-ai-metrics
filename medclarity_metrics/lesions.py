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

Case-level lesion processing is parallelized with ProcessPoolExecutor.
The public functions remain backwards-compatible with the original API;
``n_workers`` is optional and defaults to a conservative CPU-based value.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from tqdm import tqdm

from .maskio import find_mask, list_masks, load_mask, strip_mask_suffix
from .stats import bootstrap_kappa_summary
from .strata import FG_LABELS, VESSEL_LABELS


# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

# 6-connectivity (face neighbours only) — matches CT calcium tooling.
_CONNECTIVITY = ndimage.generate_binary_structure(3, 1)


# --------------------------------------------------------------------------- #
# Parallel execution helpers
# --------------------------------------------------------------------------- #

def _default_n_workers(n_tasks: int) -> int:
    """Choose a conservative process count for case-level parallelism.

    One CPU is left available for the parent process / operating system.
    The number of workers is also capped by the number of cases.
    """
    if n_tasks <= 1:
        return 1

    cpu = os.cpu_count() or 1

    # Leave one CPU for the parent / OS where possible.
    return max(1, min(n_tasks, max(1, cpu - 1)))


def _process_case(
    task: tuple[Path, Path, str, Path | None, bool],
) -> dict:
    """Process one case for per-lesion vessel-label analysis.

    This function is intentionally module-level so that it can be pickled by
    ProcessPoolExecutor on both Linux and Windows.
    """
    gf, pf, case_id, dcm_root, include_missed = task

    dicom_dir = (
        Path(dcm_root) / case_id
        if dcm_root is not None
        else None
    )

    ref = load_mask(
        gf,
        kind="cac",
        dicom_dir=dicom_dir,
    ).data.astype(np.int16)

    pred = load_mask(
        pf,
        kind="cac",
        dicom_dir=dicom_dir,
    ).data.astype(np.int16)

    if ref.shape != pred.shape:
        return {
            "case_id": case_id,
            "valid": False,
            "gts": [],
            "prs": [],
            "n_gt_lesions": 0,
            "n_detected_lesions": 0,
            "n_matched_lesions": 0,
            "n_missed_lesions": 0,
            "n_fp_lesions": 0,
            "vessel_match_rate": np.nan,
        }

    gts, prs, n_missed, n_fp = lesions_from_case(
        ref,
        pred,
        include_missed=include_missed,
    )

    n_match = int(
        sum(
            1
            for g, p in zip(gts, prs)
            if g == p
        )
    )

    # With include_missed=False, missed lesions are excluded from gts/prs.
    # With include_missed=True, missed lesions are included with prediction 0.
    n_detected = (
        len(gts) - n_missed
        if include_missed
        else len(gts)
    )

    # Number of GT lesions is explicitly reconstructed from detected +
    # missed, rather than relying on the representation in gts.
    n_gt_lesions = n_detected + n_missed

    return {
        "case_id": case_id,
        "valid": True,
        "gts": gts,
        "prs": prs,
        "n_gt_lesions": int(n_gt_lesions),
        "n_detected_lesions": int(n_detected),
        "n_matched_lesions": int(n_match),
        "n_missed_lesions": int(n_missed),
        "n_fp_lesions": int(n_fp),
        "vessel_match_rate": (
            n_match / n_detected
            if n_detected > 0
            else np.nan
        ),
    }


def _run_case_tasks(
    tasks: list[tuple[Path, Path, str, Path | None, bool]],
    n_workers: int | None = None,
) -> list[dict]:

    if not tasks:
        return []

    if n_workers is None:
        n_workers = _default_n_workers(len(tasks))

    n_workers = max(
        1,
        min(int(n_workers), len(tasks)),
    )

    if n_workers == 1:
        return [
            _process_case(task)
            for task in tqdm(
                tasks,
                desc="Per-lesion analysis",
                unit="case",
                dynamic_ncols=True,
            )
        ]

    with ProcessPoolExecutor(
        max_workers=n_workers,
    ) as executor:

        results = executor.map(
            _process_case,
            tasks,
        )

        return list(
            tqdm(
                results,
                total=len(tasks),
                desc="Per-lesion analysis",
                unit="case",
                dynamic_ncols=True,
            )
        )


def _process_confusion_case(
    task: tuple[Path, Path, str, Path | None],
) -> np.ndarray:
    """Build one case's strict per-lesion confusion matrix."""
    gf, pf, case_id, dcm_root = task

    dicom_dir = (
        Path(dcm_root) / case_id
        if dcm_root is not None
        else None
    )

    ref = load_mask(
        gf,
        kind="cac",
        dicom_dir=dicom_dir,
    ).data.astype(np.int16)

    pred = load_mask(
        pf,
        kind="cac",
        dicom_dir=dicom_dir,
    ).data.astype(np.int16)

    # Fixed 5x5 matrix:
    #   0 = missed/none
    #   1..4 = CAC vessel labels
    case_cm = np.zeros(
        (5, 5),
        dtype=np.int64,
    )

    if ref.shape != pred.shape:
        return case_cm

    # Strict variant: missed GT lesions are assigned predicted label 0.
    gts, prs, _, _ = lesions_from_case(
        ref,
        pred,
        include_missed=True,
    )

    for g, p in zip(gts, prs):
        # Guard against unexpected labels. Under normal operation g/p are
        # 0..4 because FG_LABELS contains the vessel labels.
        if 0 <= g < 5 and 0 <= p < 5:
            case_cm[g, p] += 1

    return case_cm


def _run_confusion_tasks(
    tasks: list[tuple[Path, Path, str, Path | None]],
    n_workers: int | None = None,
) -> list[np.ndarray]:
    """Run per-case confusion-matrix tasks in parallel."""
    if not tasks:
        return []

    if n_workers is None:
        n_workers = _default_n_workers(len(tasks))

    n_workers = max(
        1,
        min(int(n_workers), len(tasks)),
    )

    if n_workers == 1:
        return [
            _process_confusion_case(task)
            for task in tasks
        ]

    with ProcessPoolExecutor(
        max_workers=n_workers
    ) as executor:
        return list(
            executor.map(
                _process_confusion_case,
                tasks,
            )
        )


# --------------------------------------------------------------------------- #
# Lesion labelling
# --------------------------------------------------------------------------- #

def _majority_label(
    ref_or_pred: np.ndarray,
    component_mask: np.ndarray,
) -> "int | float":
    """Return the majority foreground label inside a component.

    NaN is returned if the component has no foreground voxels in the input
    mask.
    """
    vals = ref_or_pred[component_mask]

    fg = vals[np.isin(vals, FG_LABELS)]

    if fg.size == 0:
        return np.nan

    # bincount is fast; cap at max label + 1.
    counts = np.bincount(
        fg.astype(np.int64),
        minlength=max(FG_LABELS) + 1,
    )

    return int(np.argmax(counts))


def lesions_from_case(
    ref: np.ndarray,
    pred: np.ndarray,
    include_missed: bool = False,
) -> tuple[list[int], list[int], int, int]:
    """Return lesion-level vessel labels for one case.

    Returns:
        gt_labels:
            GT vessel labels for lesion pairs.
        pred_labels:
            Predicted vessel labels for lesion pairs.
        n_missed_lesions:
            GT lesions with no predicted foreground.
        n_fp_lesions:
            Predicted-only lesions.

    Lesions are connected components of the binary GT foreground.

    For each GT lesion, the predicted vessel label is the majority predicted
    vessel label inside the same GT component.

    With ``include_missed=False`` (default), missed lesions are counted but
    excluded from the kappa pair list. This matches the CIP P79/P183
    interpretation where the endpoint evaluates vessel-label assignment
    conditional on lesion detection.

    With ``include_missed=True``, missed lesions are included with predicted
    label 0 (background / missed sentinel).

    False-positive lesions are always counted separately and are excluded
    from the vessel-label kappa calculation.
    """
    if ref.shape != pred.shape:
        raise ValueError(
            f"shape mismatch: ref {ref.shape} vs pred {pred.shape}"
        )

    ref_fg = np.isin(
        ref,
        FG_LABELS,
    )
    pred_fg = np.isin(
        pred,
        FG_LABELS,
    )

    # No GT lesions: all predicted lesions are false positives.
    if not ref_fg.any():
        n_fp = int(
            ndimage.label(
                pred_fg,
                _CONNECTIVITY,
            )[1]
        )
        return [], [], 0, n_fp

    # ------------------------------------------------------------------ #
    # GT lesions
    # ------------------------------------------------------------------ #

    gt_components, n_gt = ndimage.label(
        ref_fg,
        _CONNECTIVITY,
    )

    gt_labels: list[int] = []
    pred_labels: list[int] = []

    n_missed = 0

    for cid in range(1, n_gt + 1):
        comp = gt_components == cid

        g = _majority_label(
            ref,
            comp,
        )
        p = _majority_label(
            pred,
            comp,
        )

        # Should not normally happen because this component was derived
        # from GT foreground, but retain the defensive check.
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

    # ------------------------------------------------------------------ #
    # Predicted-only lesions
    # ------------------------------------------------------------------ #

    pred_components, n_pred = ndimage.label(
        pred_fg,
        _CONNECTIVITY,
    )

    n_fp = 0

    for cid in range(1, n_pred + 1):
        comp = pred_components == cid

        if not ref_fg[comp].any():
            n_fp += 1

    return (
        gt_labels,
        pred_labels,
        n_missed,
        n_fp,
    )


# --------------------------------------------------------------------------- #
# Pooled per-lesion vessel-label kappa
# --------------------------------------------------------------------------- #

def lesion_vessel_kappa_summary(
    gt_dir: Path,
    pred_dir: Path,
    dcm_root: Path | None = None,
    include_missed: bool = False,
    n_boot: int = 2000,
    seed: int = 0,
    n_workers: int | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Return pooled per-lesion vessel-label kappa and audit trail.

    This function remains backwards-compatible with the original API.

    New optional argument:
        n_workers:
            Number of worker processes used for case-level processing.
            ``None`` automatically selects a conservative CPU-based value.
            ``1`` disables multiprocessing.

    The expensive NIfTI loading, connected-component labelling and
    per-lesion majority voting are performed independently per case.

    Bootstrap kappa estimation is deliberately performed in the parent
    process after aggregation. This preserves a single deterministic RNG
    stream for the bootstrap CI.
    """
    gt_dir = Path(gt_dir)
    pred_dir = Path(pred_dir)

    # ------------------------------------------------------------------ #
    # Build case task list
    # ------------------------------------------------------------------ #

    tasks: list[
        tuple[Path, Path, str, Path | None, bool]
    ] = []

    for pf in list_masks(pred_dir):
        case_id = strip_mask_suffix(pf)

        gf = find_mask(
            gt_dir,
            case_id,
        )

        if gf is None:
            continue

        tasks.append(
            (
                Path(gf),
                Path(pf),
                case_id,
                Path(dcm_root) if dcm_root is not None else None,
                bool(include_missed),
            )
        )

    # ------------------------------------------------------------------ #
    # Parallel case processing
    # ------------------------------------------------------------------ #

    results = _run_case_tasks(
        tasks,
        n_workers=n_workers,
    )

    all_gt: list[int] = []
    all_pr: list[int] = []
    rows = []

    for result in results:
        if not result["valid"]:
            continue

        all_gt.extend(result["gts"])
        all_pr.extend(result["prs"])

        rows.append(
            {
                "case_id": result["case_id"],
                "n_gt_lesions": result["n_gt_lesions"],
                "n_detected_lesions": result["n_detected_lesions"],
                "n_matched_lesions": result["n_matched_lesions"],
                "n_missed_lesions": result["n_missed_lesions"],
                "n_fp_lesions": result["n_fp_lesions"],
                "vessel_match_rate": result["vessel_match_rate"],
            }
        )

    per_case = pd.DataFrame(rows)

    # ------------------------------------------------------------------ #
    # Pooled Cohen's kappa + bootstrap CI
    # ------------------------------------------------------------------ #

    labels = (
        [0] + FG_LABELS
        if include_missed
        else list(FG_LABELS)
    )

    summary = bootstrap_kappa_summary(
        np.asarray(all_gt),
        np.asarray(all_pr),
        labels=labels,
        weights=None,
        n_boot=n_boot,
        seed=seed,
    )

    # ------------------------------------------------------------------ #
    # Audit metadata
    # ------------------------------------------------------------------ #

    summary.update(
        {
            "include_missed": bool(include_missed),
            "n_cases": int(len(per_case)),
            "n_gt_lesions": (
                int(per_case["n_gt_lesions"].sum())
                if not per_case.empty
                else 0
            ),
            "n_detected_lesions": (
                int(per_case["n_detected_lesions"].sum())
                if not per_case.empty
                else 0
            ),
            "n_missed_lesions": (
                int(per_case["n_missed_lesions"].sum())
                if not per_case.empty
                else 0
            ),
            "n_fp_lesions": (
                int(per_case["n_fp_lesions"].sum())
                if not per_case.empty
                else 0
            ),
        }
    )

    return summary, per_case


def lesion_vessel_kappa(
    gt_dir: Path,
    pred_dir: Path,
    dcm_root: Path | None = None,
    include_missed: bool = False,
    n_boot: int = 2000,
    seed: int = 0,
    n_workers: int | None = None,
) -> tuple[float, tuple[float, float], pd.DataFrame]:
    """Return pooled per-lesion vessel-label Cohen's kappa.

    Default (``include_missed=False``) computes kappa over detected GT
    lesions only — i.e. it measures vessel-label classification accuracy
    conditional on detection. This matches CIP P79/P183 wording.

    Returns:
        point:
            Cohen's kappa point estimate.
        (lo, hi):
            Bootstrap 95% CI.
        per_case_df:
            Per-case audit trail.

    ``n_workers`` is optional and does not affect compatibility with callers
    using the original function signature.
    """
    summary, per_case = lesion_vessel_kappa_summary(
        gt_dir,
        pred_dir,
        dcm_root=dcm_root,
        include_missed=include_missed,
        n_boot=n_boot,
        seed=seed,
        n_workers=n_workers,
    )

    return (
        float(summary["kappa"]),
        (
            float(summary["ci_lo"]),
            float(summary["ci_hi"]),
        ),
        per_case,
    )


# --------------------------------------------------------------------------- #
# Per-lesion confusion matrix
# --------------------------------------------------------------------------- #

def lesion_confusion(
    gt_dir: Path,
    pred_dir: Path,
    dcm_root: Path | None = None,
    n_workers: int | None = None,
) -> pd.DataFrame:
    """Return a 5×5 per-lesion confusion matrix.

    Rows = GT
    Columns = Pred

    Row/column 0 is the ``missed/none`` sentinel.

    The confusion matrix deliberately uses the strict variant where missed
    GT lesions are represented as:

        GT vessel -> Pred 0

    This makes lesion detection failures visible to the auditor even though
    the primary vessel-label kappa uses the default conditional-on-detection
    definition.

    ``n_workers`` is optional, so the existing call from ``cac.py`` remains
    valid without modification.
    """
    gt_dir = Path(gt_dir)
    pred_dir = Path(pred_dir)

    tasks: list[
        tuple[Path, Path, str, Path | None]
    ] = []

    for pf in list_masks(pred_dir):
        case_id = strip_mask_suffix(pf)

        gf = find_mask(
            gt_dir,
            case_id,
        )

        if gf is None:
            continue

        tasks.append(
            (
                Path(gf),
                Path(pf),
                case_id,
                Path(dcm_root) if dcm_root is not None else None,
            )
        )

    # ------------------------------------------------------------------ #
    # Parallel case-level confusion matrices
    # ------------------------------------------------------------------ #

    if not tasks:
        cm = np.zeros(
            (5, 5),
            dtype=np.int64,
        )
    else:
        cm_parts = _run_confusion_tasks(
            tasks,
            n_workers=n_workers,
        )

        cm = np.sum(
            cm_parts,
            axis=0,
            dtype=np.int64,
        )

    labels = [
        "missed/none"
    ] + [
        VESSEL_LABELS[i]
        for i in FG_LABELS
    ]

    df = pd.DataFrame(
        cm,
        index=labels,
        columns=labels,
    )

    df.index.name = "True\\Pred"

    return df