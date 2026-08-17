#!/usr/bin/env python3

"""
Recover majority-vote consensus masks for failed consensus cases.

Given a failed_consensus.csv, this script:

- Reads every case_id.
- Finds the three reader folders.
- Loads the three EAT masks and three Calcium masks.
- Computes the majority-vote fusion.
- Copies the original DICOM series.
- Saves the fused masks as NIfTI.

Output:

Recovered/
└── <case_id>/
    ├── DICOM/
    ├── EAT.nii.gz
    └── Calcium.nii.gz
"""

from pathlib import Path
import argparse
import shutil

import nibabel as nib
import pandas as pd

from data_preparation.utils import (
    detect_reader_folders,
    find_mask_file,
    load_mask_or_zero,
    get_reference_geometry,
    get_dicom_affine,
)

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
from data_preparation.utils import (
    detect_reader_folders,
    find_mask_file,
    load_mask_or_zero,
    get_reference_geometry,
    get_dicom_affine,
)
from concurrent.futures import ProcessPoolExecutor, as_completed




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
    Find the directory containing the DICOM series.

    Assumptions:
      - Every case contains a folder named "1. DICOM".
      - The DICOM files may have no extension (e.g. I0, I1, ...).
      - The series is the deepest directory under "1. DICOM"
        that contains at least one file.
    """
    case_dir = Path(case_dir)

    if not case_dir.is_dir():
        raise FileNotFoundError(case_dir)

    # Find the "1. DICOM" folder
    if case_dir.name == "1. DICOM":
        dicom_root = case_dir
    else:
        matches = [d for d in case_dir.rglob("*")
                   if d.is_dir() and d.name == "1. DICOM"]

        if not matches:
            raise FileNotFoundError(
                f"No '1. DICOM' folder found under {case_dir}"
            )

        dicom_root = matches[0]

    best = None
    best_depth = -1

    # Search recursively inside 1. DICOM
    for d in [dicom_root] + list(dicom_root.rglob("*")):
        if not d.is_dir():
            continue

        # Does this directory contain any files?
        if any(f.is_file() for f in d.iterdir()):
            depth = len(d.parts)
            if depth > best_depth:
                best = d
                best_depth = depth

    if best is None:
        raise FileNotFoundError(
            f"No DICOM files found under {dicom_root}"
        )

    return best


def save_nifti(volume, affine, out_path: Path):
    """Save a numpy array as NIfTI."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    img = nib.Nifti1Image(volume.astype("uint8"), affine)
    nib.save(img, str(out_path))


def process_case(case_dir: Path, out_root: Path):

    print(f"[INFO] {case_dir.name}")

    # ----------------------------------------------------
    # Geometry
    # ----------------------------------------------------

    shape, _ = get_reference_geometry(case_dir)

    dicom_dir = find_dicom_series_folder(case_dir)

    affine, _ = get_dicom_affine(dicom_dir)

    readers = detect_reader_folders(case_dir)

    if len(readers) != 3:
        raise RuntimeError(
            f"Expected 3 reader folders, found {len(readers)}"
        )

    # ----------------------------------------------------
    # Output directory
    # ----------------------------------------------------

    out_case = out_root / case_dir.name
    out_case.mkdir(parents=True, exist_ok=True)

    # ----------------------------------------------------
    # Copy DICOM
    # ----------------------------------------------------

    shutil.copytree(
        dicom_dir,
        out_case / "DICOM",
        dirs_exist_ok=True,
    )

    # ====================================================
    # EAT
    # ====================================================

    eat_masks = []

    for reader in readers:

        mask = load_mask_or_zero(
            find_mask_file(reader, "EAT"),
            shape,
        )

        eat_masks.append(mask)

    eat_consensus = majority_vote_fusion_arrays(*eat_masks)

    save_nifti(
        eat_consensus,
        affine,
        out_case / "EAT.nii.gz",
    )

    # ====================================================
    # Calcium
    # ====================================================

    cac_masks = []

    for reader in readers:

        mask = load_mask_or_zero(
            find_mask_file(reader, "Calcium"),
            shape,
        )

        cac_masks.append(mask)

    cac_consensus = majority_vote_fusion_arrays(*cac_masks)

    save_nifti(
        cac_consensus,
        affine,
        out_case / "Calcium.nii.gz",
    )

    print(f"  -> saved to {out_case}")


def main():

    parser = argparse.ArgumentParser(
        description="Recover consensus masks from failed_consensus.csv"
    )

    parser.add_argument(
        "--csv",
        required=True,
        help="failed_consensus.csv",
    )

    parser.add_argument(
        "--data-root",
        required=True,
        help="Data-raw directory",
    )

    parser.add_argument(
        "--out",
        required=True,
        help="Output directory",
    )

    args = parser.parse_args()

    csv_path = Path(args.csv)
    data_root = Path(args.data_root)
    out_root = Path(args.out)

    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    if not data_root.exists():
        raise FileNotFoundError(data_root)

    out_root.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)

    if "case_id" not in df.columns:
        raise RuntimeError("CSV must contain a 'case_id' column.")

    total = len(df)

    print(f"\nFound {total} cases.\n")

    succeeded = 0
    failed = 0

    for idx, case_id in enumerate(df["case_id"], start=1):

        print("=" * 70)
        print(f"[{idx}/{total}] {case_id}")

        case_dir = data_root / str(case_id)

        if not case_dir.exists():
            print(f"[ERROR] Missing directory: {case_dir}")
            failed += 1
            continue

        try:
            process_case(case_dir, out_root)
            succeeded += 1

        except Exception as e:
            failed += 1
            print(f"[FAILED] {case_id}")
            print(e)

    print("\n" + "=" * 70)
    print("Finished")
    print(f"Recovered : {succeeded}")
    print(f"Failed    : {failed}")
    print("=" * 70)


if __name__ == "__main__":
    main()
