#!/usr/bin/env python3

import argparse
import csv
import os
import shutil
from pathlib import Path


def find_dataset_root(root: Path, series_uid: str):
    """
    Find dataset root that contains:

        dataset_root/image/<series_uid>
    """
    for dirpath, dirnames, _ in os.walk(root):
        if "image" in dirnames:
            candidate = Path(dirpath) / "image" / series_uid
            if candidate.is_dir():
                return Path(dirpath)

    return None


def safe_mkdir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def copy_dataset_flat(src_root: Path, dest_folder: Path):
    """
    Copy dataset while preserving internal structure,
    but WITHOUT duplicating dataset root folder.
    """
    dest_folder.mkdir(parents=True, exist_ok=True)

    for item in src_root.iterdir():
        dst_item = dest_folder / item.name

        if item.is_dir():
            shutil.copytree(item, dst_item, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dst_item)


def run(reader_dir: Path, medclarity_dir: Path):
    """
    Copy MedClarity exports into reader case folders.

    Expects:
        reader_dir/meta_dicom_series.csv

    Creates:
        reader_dir/<ID>/medclarity_export/<SeriesUID>/
    """
    reader_dir = Path(reader_dir)
    medclarity_dir = Path(medclarity_dir)

    csv_path = reader_dir / "meta_dicom_series.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"meta_dicom_series.csv not found: {csv_path}")

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            case_id = row["ID"].strip()
            series_uid = row["SeriesUID"].strip()

            if not series_uid:
                print(f"[SKIP] {case_id}: empty SeriesUID")
                continue

            case_folder = reader_dir / case_id
            medclarity_folder = case_folder / "medclarity_export"

            if not medclarity_folder.is_dir():
                print(f"[MISSING] medclarity-export for case {case_id}")

            safe_mkdir(medclarity_folder)

            src_root = find_dataset_root(
                medclarity_dir,
                series_uid,
            )

            if not src_root:
                print(f"[MISSING] {case_id} -> {series_uid}")
                continue

            dest_folder = medclarity_folder / series_uid

            if dest_folder.is_dir():
                print(f"[SKIP] {case_id} -> {series_uid}")
                continue

            try:
                copy_dataset_flat(src_root, dest_folder)
                print(f"[OK] {case_id} -> {series_uid}")
            except Exception as e:
                print(f"[ERROR] {case_id} -> {series_uid}: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Copy MedClarity exports into reader folders."
    )

    parser.add_argument(
        "--reader-dir",
        type=Path,
        required=True,
        help="Reader root directory containing meta_dicom_series.csv",
    )

    parser.add_argument(
        "--medclarity-dir",
        type=Path,
        required=True,
        help="Root MedClarity export directory",
    )

    args = parser.parse_args()

    run(
        reader_dir=args.reader_dir,
        medclarity_dir=args.medclarity_dir,
    )


if __name__ == "__main__":
    main()
