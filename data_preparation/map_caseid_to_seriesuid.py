import argparse
import csv
import os
import re
from pathlib import Path
from typing import Optional

import pydicom
from pydicom.tag import Tag

# Only read the tag we need
T_SERIES = Tag(0x0020, 0x000E)  # SeriesInstanceUID
SPECIFIC_TAGS = [T_SERIES]


def is_dicom_dir(dirname: str) -> bool:
    """
    Robust DICOM directory detection.

    Matches:
        DICOM
        dicom
        1.Dicom
        1Dicom
        1dicom
        2_DICOM
        my_dicom
        dicom_data
    """
    normalized = re.sub(r"[^a-z0-9]", "", dirname.lower())
    return "dicom" in normalized


def find_dicom_dirs(case_dir: Path):
    """Find all candidate DICOM directories recursively."""
    dicom_dirs = []

    for root, dirs, _ in os.walk(case_dir):
        for d in dirs:
            if is_dicom_dir(d):
                dicom_dirs.append(Path(root) / d)

    return sorted(dicom_dirs)


def read_series_uid(path: Path) -> str:
    """Safely read SeriesInstanceUID from a DICOM file."""
    try:
        ds = pydicom.dcmread(str(path), stop_before_pixels=True, force=False)
        return getattr(ds, "SeriesInstanceUID", "")
    except Exception:
        return ""


def get_series_uid(dicom_dirs) -> Optional[str]:
    """
    Returns the single SeriesInstanceUID for a case.

    Returns None if:
      - no valid DICOM files are found
      - more than one SeriesInstanceUID exists
    """
    uids = set()

    for d in dicom_dirs:
        for root, _, files in os.walk(d):
            for fname in files:
                path = Path(root) / fname

                uid = read_series_uid(path)
                if uid:
                    uids.add(uid)

                    # More than one SeriesInstanceUID -> invalid case
                    if len(uids) > 1:
                        return None

    if not uids:
        return None

    return next(iter(uids))


def run(root_dir: Path):
    """
    Generate:
        meta_dicom_series.csv
        meta_dicom_series_failed.csv
    """
    root_dir = Path(root_dir)

    out_csv = root_dir / "meta_dicom_series.csv"
    failed_csv = root_dir / "meta_dicom_series_failed.csv"

    rows = []
    failed_rows = []

    case_dirs = sorted(p for p in root_dir.iterdir() if p.is_dir())

    for case_dir in case_dirs:
        case_id = case_dir.name

        dicom_dirs = find_dicom_dirs(case_dir)

        if not dicom_dirs:
            rows.append([case_id, ""])
            failed_rows.append([case_id, "NO_DICOM_DIRECTORY", ""])
            print(f"{case_id}: no DICOM directory found")
            continue

        series_uid = get_series_uid(dicom_dirs)

        rows.append([case_id, series_uid])

        if series_uid is None:
            failed_rows.append([case_id, "INVALID_OR_MULTIPLE_SERIES_UID", ""])
            print(f"{case_id}: INVALID_OR_MULTIPLE_SERIES_UID")
        else:
            print(f"{case_id}: {series_uid}")

    # Keep only unique + valid SeriesUID cases
    seen_uids = set()
    filtered_rows = []

    for case_id, uid in rows:
        if not uid:
            # Already logged above
            continue

        if uid in seen_uids:
            print(f"[DROP DUPLICATE] {case_id} -> {uid}")
            failed_rows.append([case_id, "DUPLICATE_SERIES_UID", uid])
            continue

        seen_uids.add(uid)
        filtered_rows.append([case_id, uid])

    # Save valid cases
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "SeriesUID"])
        writer.writerows(filtered_rows)

    # Save failed cases
    with open(failed_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ID", "Reason", "SeriesUID"])
        writer.writerows(failed_rows)

    print(f"\nSaved valid cases:  {out_csv}")
    print(f"Saved failed cases: {failed_csv}")

    print(f"\nValid cases : {len(filtered_rows)}")
    print(f"Failed cases: {len(failed_rows)}")

    return out_csv


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Extract SeriesInstanceUID from DICOM cases."
    )
    parser.add_argument(
        "root_dir",
        type=Path,
        help="Root directory containing case folders.",
    )

    args = parser.parse_args()
    run(args.root_dir)
