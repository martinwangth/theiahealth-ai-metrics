#!/usr/bin/env python3

from pathlib import Path
import re

import pandas as pd


def clean_id(x):
    """
    Keep only letters and numbers for matching.
    """
    if pd.isna(x):
        return ""

    return re.sub(r"[^A-Za-z0-9]", "", str(x))


def create_meta(
    cohort,
    meta,
    failed,
    structure,
):
    """
    Create metadata for EAT or CAC.
    Remove only failed cases belonging to that structure.
    """

    structure = structure.upper().strip()

    cohort = cohort.copy()
    meta = meta.copy()
    failed = failed.copy()

    # ---------------------------------------
    # Normalize IDs
    # ---------------------------------------
    cohort["ID_clean"] = cohort["ID"].apply(clean_id)

    meta["ID_clean"] = meta["ID"].apply(clean_id)

    failed["ID_clean"] = failed["case_id"].apply(clean_id)

    # ---------------------------------------
    # Failed IDs for this structure only
    # ---------------------------------------

    if structure == "EAT":

        failed_ids = set(
            failed.loc[
                ~failed["eat_saved"],
                "ID_clean",
            ]
            .dropna()
            .unique()
        )

    elif structure == "CAC":

        failed_ids = set(
            failed.loc[
                ~failed["cac_saved"],
                "ID_clean",
            ]
            .dropna()
            .unique()
        )

    else:

        raise ValueError(f"Unknown structure: {structure}")

    print("\n==============================")
    print("Processing:", structure)
    print("Failed IDs:")
    print(sorted(failed_ids))

    # ---------------------------------------
    # Remove failed cases from cohort
    # ---------------------------------------
    before = len(cohort)

    filtered_cohort = cohort[~cohort["ID_clean"].isin(failed_ids)].copy()

    removed = before - len(filtered_cohort)

    print("Removed from cohort:", removed)

    # ---------------------------------------
    # Merge SeriesUID
    # ---------------------------------------
    merged = filtered_cohort.merge(
        meta[["ID_clean", "SeriesUID"]],
        on="ID_clean",
        how="inner",
    )

    # ---------------------------------------
    # Remove failed cases again after merge
    # ---------------------------------------
    before_check = len(merged)

    merged = merged[~merged["ID_clean"].isin(failed_ids)].copy()

    removed_after_merge = before_check - len(merged)

    if removed_after_merge:
        print("Removed after merge:", removed_after_merge)

    # ---------------------------------------
    # Final verification
    # ---------------------------------------
    remaining = merged[merged["ID_clean"].isin(failed_ids)]

    if len(remaining) > 0:

        print("FAILED CASES STILL PRESENT:")

        print(remaining["ID"].tolist())

        raise RuntimeError(f"{structure}: failed cases remain")

    else:

        print("Verification OK")

    # ---------------------------------------
    # Remove helper column
    # ---------------------------------------
    merged.drop(columns=["ID_clean"], inplace=True)

    # ---------------------------------------
    # Put SeriesUID after ID
    # ---------------------------------------
    cols = merged.columns.tolist()

    if "SeriesUID" in cols and "ID" in cols:

        cols.remove("SeriesUID")

        idx = cols.index("ID") + 1

        cols = cols[:idx] + ["SeriesUID"] + cols[idx:]

        merged = merged[cols]

    print(f"{structure} final rows:", len(merged))

    print("==============================\n")

    return (
        merged,
        len(failed_ids),
        removed,
    )


def run(
    data_root: Path = Path("Data"),
    data_raw_root: Path = Path("Data-raw"),
):
    data_root = Path(data_root)
    data_raw_root = Path(data_raw_root)

    cohort_file = data_root / "380cohort.csv"

    meta_file = data_raw_root / "meta_dicom_series.csv"

    failed_consensus_file_cac = data_root / "failed_consensus_cases_cac.csv"

    failed_consensus_file_eat = data_root / "failed_consensus_cases_eat.csv"

    output_file_eat = data_root / "eat" / "meta.csv"

    output_file_cac = data_root / "cac" / "meta.csv"

    # ---------------------------------------
    # Check files
    # ---------------------------------------
    for f in [
        cohort_file,
        meta_file,
        failed_consensus_file_cac,
        failed_consensus_file_eat,
    ]:

        if not f.exists():
            raise FileNotFoundError(f)

    # ---------------------------------------
    # Load
    # ---------------------------------------
    cohort = pd.read_csv(cohort_file)
    meta = pd.read_csv(meta_file)
    failed_cac = pd.read_csv(failed_consensus_file_cac)
    failed_eat = pd.read_csv(failed_consensus_file_eat)

    # ---------------------------------------
    # Create metadata
    # ---------------------------------------
    eat_meta, eat_failed, eat_removed = create_meta(
        cohort,
        meta,
        failed_eat,
        "EAT",
    )

    cac_meta, cac_failed, cac_removed = create_meta(
        cohort,
        meta,
        failed_cac,
        "CAC",
    )

    # ---------------------------------------
    # Save
    # ---------------------------------------
    # output_file_eat.parent.mkdir(
    #     parents=True,
    #     exist_ok=True
    # )

    # output_file_cac.parent.mkdir(
    #     parents=True,
    #     exist_ok=True
    # )

    eat_meta.to_csv(output_file_eat, index=False)

    cac_meta.to_csv(output_file_cac, index=False)

    # ---------------------------------------
    # Summary
    # ---------------------------------------
    print("==============================")
    print("Original cohort:", len(cohort))

    print()

    print("EAT failed:", eat_failed)

    print("EAT removed:", eat_removed)

    print("EAT final:", len(eat_meta))

    print()

    print("CAC failed:", cac_failed)

    print("CAC removed:", cac_removed)

    print("CAC final:", len(cac_meta))

    print()

    print("Saved:", output_file_eat)

    print("Saved:", output_file_cac)

    print("==============================")

    return eat_meta, cac_meta


def main():

    import argparse

    parser = argparse.ArgumentParser(
        description=("Generate EAT/CAC metadata " "excluding consensus failures")
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("Data"),
    )

    parser.add_argument(
        "--data-raw-root",
        type=Path,
        default=Path("Data-raw"),
    )

    args = parser.parse_args()

    run(
        data_root=args.data_root,
        data_raw_root=args.data_raw_root,
    )


if __name__ == "__main__":
    main()
