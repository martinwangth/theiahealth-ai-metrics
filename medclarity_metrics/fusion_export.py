#!/usr/bin/env python3

from pathlib import Path
import shutil
import pydicom


# ============================================================
# DICOM SERIES ID EXTRACTION
# ============================================================

def get_dicom_series_id(dicom_dir: Path) -> str:
    """
    Extract a stable identifier for mapping GT masks to DICOM series.

    Priority:
    1. SeriesInstanceUID (preferred, DICOM standard)
    2. SeriesNumber (fallback)
    """

    dicom_files = sorted(dicom_dir.glob("*.dcm"))

    if not dicom_files:
        raise RuntimeError(f"No DICOM files found in {dicom_dir}")

    ds = pydicom.dcmread(str(dicom_files[0]), stop_before_pixels=True)

    if hasattr(ds, "SeriesInstanceUID"):
        return str(ds.SeriesInstanceUID)

    if hasattr(ds, "SeriesNumber"):
        return str(ds.SeriesNumber)

    raise RuntimeError(f"No usable series identifier in {dicom_dir}")


# ============================================================
# CORE EXPORT LOGIC
# ============================================================

def export_fusion_to_data2(
    fusion_root: Path,
    readers_root: Path,
    data2_root: Path,
):
    """
    Moves fused CAC/EAT masks into Data2 structure,
    renamed by DICOM series ID.
    """

    fusion_root = Path(fusion_root)
    readers_root = Path(readers_root)
    data2_root = Path(data2_root)

    cases = sorted([d for d in fusion_root.iterdir() if d.is_dir()])

    print(f"Found {len(cases)} fused cases\n")

    processed = 0
    skipped = 0

    for case_dir in cases:

        case_id = case_dir.name
        dicom_dir = readers_root / case_id / "DICOM"

        print("=" * 70)
        print(f"Case: {case_id}")

        if not dicom_dir.exists():
            print(f"[SKIP] Missing DICOM folder: {dicom_dir}")
            skipped += 1
            continue

        try:
            series_id = get_dicom_series_id(dicom_dir)
        except Exception as e:
            print(f"[ERROR] Cannot read DICOM metadata: {e}")
            skipped += 1
            continue

        print(f"  DICOM Series ID: {series_id}")

        # ====================================================
        # CAC + EAT EXPORT
        # ====================================================

        mappings = [
            ("cac", f"{case_id}_Calcium.nrrd"),
            ("eat", f"{case_id}_EAT.nrrd"),
        ]

        for modality, filename in mappings:

            src = case_dir / modality / filename

            if not src.exists():
                print(f"[MISSING] {src}")
                continue

            if modality == "cac":
                out_dir = data2_root / "cac" / "gt_nrrd"
            else:
                out_dir = data2_root / "eat" / "gt_nrrd"

            out_dir.mkdir(parents=True, exist_ok=True)

            out_file = out_dir / f"{series_id}.nrrd"

            shutil.copyfile(src, out_file)

            print(f"  Saved {modality.upper()} -> {out_file}")

        processed += 1

    # ============================================================
    # SUMMARY
    # ============================================================

    print("\n" + "=" * 70)
    print("EXPORT COMPLETE")
    print(f"Processed: {processed}")
    print(f"Skipped:   {skipped}")
    print("=" * 70)


# ============================================================
# CLI ENTRY POINT
# ============================================================

if __name__ == "__main__":

    ROOT = Path(__file__).resolve().parents[1]

    fusion_root = ROOT / "Data-raw" / "fusion"
    readers_root = ROOT / "Data-raw" / "readers_masks"
    data2_root = ROOT / "Data2"

    export_fusion_to_data2(
        fusion_root=fusion_root,
        readers_root=readers_root,
        data2_root=data2_root,
    )