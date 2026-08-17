#!/usr/bin/env python3

import argparse
from pathlib import Path
import pandas as pd


def get_readers(case_dir: Path):
    """
    Extract reader names from reader folders using *.txt files.
    """
    readers = []

    for d in sorted(case_dir.iterdir()):
        if not d.is_dir():
            continue

        if d.name.startswith(("3. Reader", "4. Reader", "5. Reader")):
            for txt in sorted(d.glob("*.txt")):
                readers.append(txt.stem)

    return " | ".join(readers)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--csv", required=True,
                        help="Path to fail_consensus.csv")
    parser.add_argument("--root", required=True,
                        help="Root directory containing case folders")
    parser.add_argument("--out_prefix", default="fail_consensus",
                        help="Output file prefix")

    args = parser.parse_args()

    df = pd.read_csv(args.csv)
    root = Path(args.root)

    # Add readers
    readers = []

    for case_id in df["case_id"]:
        case_dir = root / str(case_id)

        if not case_dir.exists():
            print(f"[WARN] Missing folder: {case_id}")
            readers.append("")
            continue

        readers.append(get_readers(case_dir))

    df["readers"] = readers

    # Save enriched full CSV
    full_output = f"{args.out_prefix}_with_readers.csv"
    df.to_csv(full_output, index=False)

    # Split errors vs consensus failures
    has_error = (
        df["error"]
        .fillna("")
        .astype(str)
        .str.strip()
        .ne("")
    )

    errors_df = df[has_error]
    consensus_fail_df = df[~has_error]

    errors_output = f"{args.out_prefix}_errors.csv"
    consensus_output = f"{args.out_prefix}_failed_consensus.csv"

    errors_df.to_csv(errors_output, index=False)
    consensus_fail_df.to_csv(consensus_output, index=False)

    print(f"Saved:")
    print(f"  - {full_output} ({len(df)} cases)")
    print(f"  - {consensus_output} ({len(consensus_fail_df)} consensus failures)")
    print(f"  - {errors_output} ({len(errors_df)} errors)")


if __name__ == "__main__":
    main()
