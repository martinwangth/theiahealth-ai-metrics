#!/usr/bin/env python3
import os
import json
from pathlib import Path
import re
import shutil
import numpy as np
import nibabel as nib
import pydicom
import nrrd
import pandas as pd
from typing import Literal, List, Dict
from .utils import *
from concurrent.futures import ProcessPoolExecutor, as_completed
from .consensus import check_consensus

# ============================================================
# CONFIG
# ============================================================

READER_REGEX = re.compile(r"(reader\s*\d+|\d+\.\s*reader\s*\d+)", re.IGNORECASE)


# ============================================================
# FUSION
# ============================================================


def majority_vote_fusion_arrays(v1, v2, v3):

    shape = v1.shape
    n = v1.size

    a = v1.ravel()
    b = v2.ravel()
    c = v3.ravel()

    fused = np.empty(n, dtype=np.int16)

    same_ab = a == b
    same_ac = a == c
    same_bc = b == c

    fused[same_ab | same_ac] = a[same_ab | same_ac]

    mask_bc_only = same_bc & ~(same_ab | same_ac)
    fused[mask_bc_only] = b[mask_bc_only]

    disagree = ~(same_ab | same_ac | same_bc)

    if np.any(disagree):

        def pad(v):
            return np.pad(v, 1, mode="edge")

        v1p, v2p, v3p = pad(v1), pad(v2), pad(v3)

        shifts = [
            (slice(0, -2), slice(1, -1), slice(1, -1)),
            (slice(2, None), slice(1, -1), slice(1, -1)),
            (slice(1, -1), slice(0, -2), slice(1, -1)),
            (slice(1, -1), slice(2, None), slice(1, -1)),
            (slice(1, -1), slice(1, -1), slice(0, -2)),
            (slice(1, -1), slice(1, -1), slice(2, None)),
        ]

        neigh = []

        for sl in shifts:
            neigh.append(v1p[sl].ravel())
            neigh.append(v2p[sl].ravel())
            neigh.append(v3p[sl].ravel())

        neigh = np.stack(neigh, axis=0)

        idxs = np.where(disagree)[0]

        for i in idxs:
            fused[i] = np.bincount(neigh[:, i]).argmax()

    return fused.reshape(shape)


# ============================================================
# DICOM FINDER
# ============================================================


def find_dicom_series_folder(case_dir: Path) -> Path:
    """
    Find the DICOM image series directory under medclarity_export.

    Expected structure:

        medclarity_export/
            <export_uid>/
                image/
                    <series_uid>/
                        *.dcm

    Returns:
        Path to the directory containing the DICOM files.
    """
    case_dir = Path(case_dir)

    if not case_dir.is_dir():
        raise FileNotFoundError(case_dir)

    image_dirs = [
        d
        for d in case_dir.rglob("image")
        if d.is_dir() and d.parent.name != case_dir.name
    ]

    if not image_dirs:
        raise FileNotFoundError(f"No 'image' directory found under {case_dir}")

    if len(image_dirs) > 1:
        raise ValueError(f"Expected one 'image' directory, found {len(image_dirs)}")

    image_dir = image_dirs[0]

    series_dirs = [d for d in image_dir.iterdir() if d.is_dir()]

    if len(series_dirs) != 1:
        raise ValueError(
            f"{image_dir}: expected one series directory, got {len(series_dirs)}"
        )

    return series_dirs[0]


# ============================================================
# PARALLEL WRAPPER
# ============================================================


def _process_case_wrapper(args):
    case_dir, out_root, caseid_to_seriesuid = args
    try:
        result = process_case(case_dir, out_root, caseid_to_seriesuid)
        return (case_dir.name, result, None)

    except Exception as e:
        return (case_dir.name, None, str(e))


# ============================================================
# RUN (LIMITED CPU PARALLEL)
# ============================================================


def get_masks_of_primary_readers(structure: Literal["EAT", "Calcium"], reader_dirs: List[str], shape) -> List[np.ndarray]:
    masks = []
    if len(reader_dirs) < 3:
        raise ValueError("Missing one or more directories of primary readers")
    for reader in reader_dirs:
        p = find_mask_file(reader, structure)
        m = load_mask_or_zero(p, shape)
        masks.append(m)

    return masks


def process_case(
    case_dir: Path,
    out_root: Path,
    caseid_to_seriesuid: dict,
):
    caseid = case_dir.name

    # =====================================================
    # DICOM / GEOMETRY
    # =====================================================

    series_folder = find_dicom_series_folder(
        case_dir
    )

    series_id = caseid_to_seriesuid[caseid]

    affine, spacing = get_dicom_affine(
        series_folder
    )

    shape, _ = get_reference_geometry(
        case_dir
    )

    # =====================================================
    # READERS
    # =====================================================

    readers = detect_reader_folders(
        case_dir
    )

    # =====================================================
    # FIND READER 4
    # =====================================================

    final_reader_consensus_idx = next(
        (
            i
            for i, p in enumerate(readers)
            if "Reader 4" in p.name
        ),
        None,
    )

    has_reader4 = (
        final_reader_consensus_idx is not None
    )

    if has_reader4:

        reader4 = readers[
            final_reader_consensus_idx
        ]

        primary_readers = [
            reader
            for i, reader in enumerate(readers)
            if i != final_reader_consensus_idx
        ]

        print(
            f"[{caseid}] Reader 4 found: "
            f"{reader4}"
        )

    else:

        reader4 = None
        primary_readers = readers

    # =====================================================
    # INITIAL RESULT
    # =====================================================

    consensus_result = {
        "case_id": caseid,
        "series_id": series_id,
        "eat_passed": False,
        "cac_passed": False,
    }

    eat_fused = None
    cac_fused = None

    saved = {
        "eat_saved": False,
        "cac_saved": False,
        "has_cac_reader4_consensus": False,
        "has_eat_reader4_consensus": False,
    }

    # =====================================================
    # CASE 1
    #
    # READER 4 EXISTS
    #
    # Reader 4 takes precedence.
    # =====================================================

    if has_reader4:

        # =================================================
        # FIND READER 4 MASKS
        # =================================================

        eat_reader4_path = find_mask_file(
            reader4,
            "EAT",
        )

        cac_reader4_path = find_mask_file(
            reader4,
            "Calcium",
        )

        # =================================================
        # READER 4 EAT
        # =================================================

        if eat_reader4_path:

            print(
                f"[{caseid}] Using Reader 4 EAT: "
                f"{eat_reader4_path}"
            )

            try:

                eat_fused = load_mask_or_zero(
                    eat_reader4_path,
                    shape,
                )

                if eat_fused.shape == shape:

                    saved[
                        "has_eat_reader4_consensus"
                    ] = True

                    consensus_result[
                        "eat_passed"
                    ] = True

                    consensus_result[
                        "EAT"
                    ] = "Consensus with reader 4"

                else:

                    consensus_result[
                        "EAT"
                    ] = (
                        "Reader 4 shape mismatch: "
                        f"{eat_fused.shape} != "
                        f"{shape}"
                    )

            except Exception as e:

                consensus_result[
                    "EAT"
                ] = (
                    f"Reader 4 EAT error: {e}"
                )

        # =================================================
        # READER 4 CAC
        # =================================================

        if cac_reader4_path:

            print(
                f"[{caseid}] Using Reader 4 CAC: "
                f"{cac_reader4_path}"
            )

            try:

                cac_fused = load_mask_or_zero(
                    cac_reader4_path,
                    shape,
                )

                if cac_fused.shape == shape:

                    saved[
                        "has_cac_reader4_consensus"
                    ] = True

                    consensus_result[
                        "cac_passed"
                    ] = True

                    consensus_result[
                        "CAC"
                    ] = "Consensus with reader 4"

                else:

                    consensus_result[
                        "CAC"
                    ] = (
                        "Reader 4 shape mismatch: "
                        f"{cac_fused.shape} != "
                        f"{shape}"
                    )

            except Exception as e:

                consensus_result[
                    "CAC"
                ] = (
                    f"Reader 4 CAC error: {e}"
                )

        # =================================================
        # DETERMINE WHICH STRUCTURES NEED FALLBACK
        # =================================================

        need_primary_eat = not saved[
            "has_eat_reader4_consensus"
        ]

        need_primary_cac = not saved[
            "has_cac_reader4_consensus"
        ]

        # =================================================
        # PRIMARY READER FALLBACK
        #
        # Only call check_consensus() if at least one
        # structure needs primary-reader consensus.
        # =================================================

        if (
            need_primary_eat
            or need_primary_cac
        ):

            print(
                f"[{caseid}] Running primary-reader "
                f"consensus for missing/invalid "
                f"Reader 4 structures."
            )

            primary_consensus = check_consensus(
                case_dir=case_dir,
                series_id=series_id,
                readers=primary_readers,
                shape=shape,
                affine=affine,
                dicom_dir=series_folder,
                return_masks=True,
            )

            # =================================================
            # GET ALREADY-LOADED MASKS
            #
            # IMPORTANT:
            # We do NOT call get_masks_of_primary_readers()
            # here. check_consensus() already loaded them.
            # =================================================

            primary_eat_masks = (
                primary_consensus["_eat_masks"]
            )

            primary_cac_masks = (
                primary_consensus["_cac_masks"]
            )

            # =================================================
            # EAT FALLBACK
            # =================================================

            if need_primary_eat:

                if primary_consensus[
                    "eat_passed"
                ]:

                    if len(
                        primary_eat_masks
                    ) > 1:

                        eat_fused = (
                            majority_vote_fusion_arrays(
                                *primary_eat_masks
                            )
                        )

                    elif len(
                        primary_eat_masks
                    ) == 1:

                        eat_fused = (
                            primary_eat_masks[0]
                        )

                    else:

                        raise ValueError(
                            "No EAT masks found "
                            "for primary readers"
                        )

                    if (
                        eat_fused.shape
                        == shape
                    ):

                        consensus_result[
                            "eat_passed"
                        ] = True

                        consensus_result[
                            "EAT"
                        ] = (
                            "Primary reader consensus"
                        )

                else:

                    consensus_result[
                        "eat_passed"
                    ] = False

                    consensus_result[
                        "EAT"
                    ] = (
                        primary_consensus.get(
                            "EAT"
                        )
                        or primary_consensus.get(
                            "failures"
                        )
                        or
                        "Primary reader EAT "
                        "consensus failed"
                    )

            # =================================================
            # CAC FALLBACK
            # =================================================

            if need_primary_cac:

                if primary_consensus[
                    "cac_passed"
                ]:

                    if len(
                        primary_cac_masks
                    ) > 1:

                        cac_fused = (
                            majority_vote_fusion_arrays(
                                *primary_cac_masks
                            )
                        )

                    elif len(
                        primary_cac_masks
                    ) == 1:

                        cac_fused = (
                            primary_cac_masks[0]
                        )

                    else:

                        raise ValueError(
                            "No CAC masks found "
                            "for primary readers"
                        )

                    if (
                        cac_fused.shape
                        == shape
                    ):

                        consensus_result[
                            "cac_passed"
                        ] = True

                        consensus_result[
                            "CAC"
                        ] = (
                            "Primary reader consensus"
                        )

                else:

                    consensus_result[
                        "cac_passed"
                    ] = False

                    consensus_result[
                        "CAC"
                    ] = (
                        primary_consensus.get(
                            "CAC"
                        )
                        or primary_consensus.get(
                            "failures"
                        )
                        or
                        "Primary reader CAC "
                        "consensus failed"
                    )

    # =====================================================
    # CASE 2
    #
    # NO READER 4
    #
    # Original primary-reader consensus behavior.
    #
    # But now we reuse the masks loaded by
    # check_consensus().
    # =====================================================

    else:

        primary_consensus = check_consensus(
            case_dir=case_dir,
            series_id=series_id,
            readers=primary_readers,
            shape=shape,
            affine=affine,
            dicom_dir=series_folder,
            return_masks=True,
        )

        # -------------------------------------------------
        # Copy the normal consensus result
        # -------------------------------------------------

        consensus_result = {
            "case_id": primary_consensus[
                "case_id"
            ],
            "series_id": primary_consensus[
                "series_id"
            ],
            "eat_passed": primary_consensus[
                "eat_passed"
            ],
            "cac_passed": primary_consensus[
                "cac_passed"
            ],
            "EAT": primary_consensus[
                "EAT"
            ],
            "CAC": primary_consensus[
                "CAC"
            ],
            "failures": primary_consensus[
                "failures"
            ],
        }

        # -------------------------------------------------
        # Reuse masks
        # -------------------------------------------------

        eat_masks = primary_consensus[
            "_eat_masks"
        ]

        cac_masks = primary_consensus[
            "_cac_masks"
        ]

        # -------------------------------------------------
        # EAT fusion
        # -------------------------------------------------

        if len(eat_masks) > 1:

            eat_fused = (
                majority_vote_fusion_arrays(
                    *eat_masks
                )
            )

        elif len(eat_masks) == 1:

            eat_fused = eat_masks[0]

        else:

            raise ValueError(
                "No EAT masks found "
                "for consensus checking"
            )

        # -------------------------------------------------
        # CAC fusion
        # -------------------------------------------------

        if len(cac_masks) > 1:

            cac_fused = (
                majority_vote_fusion_arrays(
                    *cac_masks
                )
            )

        elif len(cac_masks) == 1:

            cac_fused = cac_masks[0]

        else:

            raise ValueError(
                "No CAC masks found "
                "for consensus checking"
            )

    # =====================================================
    # SAVE EAT
    # =====================================================

    if consensus_result["eat_passed"]:

        if eat_fused is None:

            consensus_result[
                "eat_passed"
            ] = False

            consensus_result[
                "EAT"
            ] = (
                "EAT consensus passed but "
                "no fused mask available"
            )

        elif eat_fused.shape != shape:

            consensus_result[
                "eat_passed"
            ] = False

            consensus_result[
                "EAT"
            ] = (
                "GT shape mismatch: "
                f"{eat_fused.shape} != "
                f"{shape}"
            )

        else:

            save_nifti(
                eat_fused,
                (
                    out_root
                    / "eat"
                    / "gt_nii"
                    / f"{series_id}.nii.gz"
                ),
                affine,
            )

            shutil.copytree(
                series_folder,
                (
                    out_root
                    / "eat"
                    / "image_dcm"
                    / series_id
                ),
                dirs_exist_ok=True,
            )

            saved[
                "eat_saved"
            ] = True

    # =====================================================
    # SAVE CAC
    # =====================================================

    if consensus_result["cac_passed"]:

        if cac_fused is None:

            consensus_result[
                "cac_passed"
            ] = False

            consensus_result[
                "CAC"
            ] = (
                "CAC consensus passed but "
                "no fused mask available"
            )

        elif cac_fused.shape != shape:

            consensus_result[
                "cac_passed"
            ] = False

            consensus_result[
                "CAC"
            ] = (
                "GT shape mismatch: "
                f"{cac_fused.shape} != "
                f"{shape}"
            )

        else:

            save_nifti(
                cac_fused,
                (
                    out_root
                    / "cac"
                    / "gt_nii"
                    / f"{series_id}.nii.gz"
                ),
                affine,
            )

            shutil.copytree(
                series_folder,
                (
                    out_root
                    / "cac"
                    / "image_dcm"
                    / series_id
                ),
                dirs_exist_ok=True,
            )

            saved[
                "cac_saved"
            ] = True

    # =====================================================
    # FINAL RESULT
    # =====================================================

    consensus_result.update(
        saved
    )

    return consensus_result
def run(data_raw_root: Path, out_root: Path, workers: int | None = None):

    data_raw_root = Path(data_raw_root)
    if not data_raw_root.exists():
        raise FileNotFoundError(f"Data-raw directory not found: {data_raw_root}")
    out_root = Path(out_root)
    meta_path = data_raw_root / "meta_dicom_series.csv"

    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata file not found: {meta_path}")

    meta = pd.read_csv(meta_path)

    caseid_to_seriesuid = dict(
        zip(
            meta["ID"].astype(str).str.strip(),
            meta["SeriesUID"].astype(str).str.strip(),
        )
    )



    cases = [c for c in sorted(data_raw_root.iterdir()) if c.is_dir()]

    cpu_count = os.cpu_count() or 4

    if workers is None:
        workers = min(8, max(4, cpu_count))

    workers = min(workers, len(cases))

    print(f"\n[INFO] Cases: {len(cases)}")
    print(f"[INFO] Workers: {workers}\n")

    all_results = []
    errors = []

    # =====================================================
    # PARALLEL PROCESSING
    # =====================================================

    with ProcessPoolExecutor(max_workers=workers) as executor:

        futures = [
            executor.submit(_process_case_wrapper, (case, out_root,caseid_to_seriesuid)) for case in cases
        ]

        for f in as_completed(futures):

            name, result, err = f.result()

            # -------------------------
            # Runtime errors
            # -------------------------
            if err:

                print(f"[ERROR] {name}: {err}")

                errors.append(
                    {
                        "case_id": name,
                        "error": err,
                    }
                )

                continue

            # -------------------------
            # No result
            # -------------------------
            if result is None:

                print(f"[REJECTED] {name}")

                continue

            all_results.append(result)

            status = "PASSED" if (result["eat_passed"] or result["cac_passed"]) else "REJECTED"

            print(f"[{status}] {name}")

    # =====================================================
    # OUTPUT PATHS
    # =====================================================

    out_root.mkdir(parents=True, exist_ok=True)

    results_path = out_root / "consensus_results.json"

    errors_path = out_root / "consensus_errors.json"

    summary_path = out_root / "consensus_summary.json"

    failed_cases_cac_csv_path = out_root / "failed_consensus_cases_cac.csv"

    failed_cases_eat_csv_path = out_root / "failed_consensus_cases_eat.csv"

    # =====================================================
    # SAVE JSON RESULTS
    # =====================================================

    with open(results_path, "w") as f:
        json.dump(all_results, f, indent=2)

    with open(errors_path, "w") as f:
        json.dump(errors, f, indent=2)

    # =====================================================
    # FAILURE CSV (ONE ROW PER CASE)
    # =====================================================
    failed_rows_cac = []
    failed_rows_eat = []
    failed_rows = []

    # -------------------------
    # Consensus failures
    # -------------------------
    for result in all_results:

        # Skip passed cases
        if result["cac_passed"] and result["eat_passed"]:
            continue

        if not result["cac_passed"]:
            failed_rows_cac.append({
                "case_id": result["case_id"],
                "series_id": result["series_id"],
                "CAC": result.get("CAC"),
                "cac_saved": result.get("cac_saved"),
                "error": result.get("failures"),
            })

        if not result["eat_passed"]:
            failed_rows_eat.append({
                "case_id": result["case_id"],
                "series_id": result["series_id"],
                "EAT": result.get("EAT"),
                "eat_saved": result.get("eat_saved"),
                "error": result.get("failures"),
            })
        # failed_rows.append(
        #     {
        #         "case_id": result["case_id"],
        #         "series_id": result["series_id"],
        #         "EAT": result.get("EAT", ""),
        #         "CAC": result.get("CAC", ""),
        #         "eat_saved": result.get("eat_saved", False),
        #         "cac_saved": result.get("cac_saved", False),
        #         "error": "",
        #     }
        # )

    # -------------------------
    # Processing errors
    # -------------------------
    for err in errors:

        failed_rows_cac.append(
            {
                "case_id": err["case_id"],
                "series_id": "",
                "CAC": "",
                "cac_saved": False,
                "error": err["error"],
            }
        )
        failed_rows_eat.append({
                "case_id": err["case_id"],
                "series_id": "",
                "EAT": "",
                "eat_saved": False,
                "error": err["error"],
            })

    failed_df_cac = pd.DataFrame(
        failed_rows_cac,
        columns=[
            "case_id",
            "series_id",
            "CAC",
            "cac_saved",
            "error",
        ],
    ).sort_values("case_id").drop_duplicates(subset=["case_id"],keep="first",).reset_index(drop=True)

    failed_df_eat = pd.DataFrame(
        failed_rows_eat,
        columns=[
            "case_id",
            "series_id",
            "EAT",
            "eat_saved",
            "error",
        ],
    ).sort_values("case_id").drop_duplicates(subset=["case_id"],keep="first",).reset_index(drop=True)

    failed_df_cac.to_csv(
        failed_cases_cac_csv_path,
        index=False,
    )
    failed_df_eat.to_csv(failed_cases_eat_csv_path, index=False)

    # =====================================================
    # SUMMARY
    # =====================================================

    df = pd.DataFrame(all_results)

    summary = {
        "n_cases": len(cases),
        "n_processed": len(df),
        "n_cac_passed": int(df["cac_passed"].sum()) if len(df) else 0,
        "n_eat_passed": int(df["eat_passed"].sum()) if len(df) else 0,
        "n_cac_rejected": int((~df["cac_passed"]).sum()) if len(df) else 0,
        "n_eat_rejected": int((~df["eat_passed"]).sum()) if len(df) else 0,
        "n_errors": len(errors),
    }

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n==============================")
    print("[DONE] Consensus pipeline finished")
    print(f"Results    : {results_path}")
    print(f"Failed CSV (CAC) : {failed_cases_cac_csv_path}")
    print(f"Failed CSV (EAT) : {failed_cases_eat_csv_path}")
    print(f"Errors     : {errors_path}")
    print(f"Summary    : {summary_path}")
    print("==============================\n")

    return df, summary


# ============================================================
# MAIN
# ============================================================


def main():
    import argparse

    parser = argparse.ArgumentParser()

    parser.add_argument("--data-raw-root", type=Path, default=Path("Data-raw"))
    parser.add_argument("--out-root", type=Path, default=Path("Data"))
    parser.add_argument("--workers", type=int, default=None)

    args = parser.parse_args()

    df_results, _ = run(args.data_raw_root, args.out_root, args.workers)
    # csv_path = out_root / "consensus_results.csv"
    # df_results.to_csv(csv_path, index=False)


if __name__ == "__main__":
    main()
