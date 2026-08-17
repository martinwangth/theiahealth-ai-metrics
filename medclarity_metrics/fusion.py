#!/usr/bin/env python3

from pathlib import Path

import nrrd
import numpy as np


"""
Multi-rater label fusion using:

1. Majority vote among 3 readers
2. 6-connected neighborhood fallback when all readers disagree

Input structure:

Data-raw/
└── readers_masks/
    ├── APNUH00169/
    │   ├── reader1/
    │   │   └── APNUH00169_EAT.nrrd
    │   ├── reader2/
    │   │   ├── APNUH00169_Calcium.nrrd
    │   │   └── APNUH00169_EAT.nrrd
    │   └── reader3/
    │       ├── APNUH00169_Calcium.nrrd
    │       └── APNUH00169_EAT.nrrd
    └── ...

Output structure:

Data-raw/
└── fusion/
    ├── APNUH00169/
    │   ├── cac/
    │   │   └── APNUH00169_Calcium.nrrd
    │   └── eat/
    │       └── APNUH00169_EAT.nrrd
    └── ...

Missing masks are replaced with zero volumes.
EAT masks are used as the geometry reference.
"""


# ============================================================
# LOAD / SAVE
# ============================================================

def load_nrrd(path: Path):
    data, header = nrrd.read(str(path))
    return data.astype(np.int16), header


def save_nrrd(data, header, out_path: Path):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nrrd.write(str(out_path), data.astype(np.uint8), header)


# ============================================================
# REFERENCE GEOMETRY
# ============================================================

def get_reference_geometry(case_dir: Path):
    """
    Use the first available EAT segmentation
    as reference geometry.
    """

    for reader in ("reader1", "reader2", "reader3"):

        p = case_dir / reader / f"{case_dir.name}_EAT.nrrd"

        if p.exists():
            data, header = load_nrrd(p)
            return data.shape, header

    raise RuntimeError(
        f"No EAT reference found for case {case_dir.name}"
    )


# ============================================================
# LOAD OR CREATE ZERO VOLUME
# ============================================================

def load_or_zero(path: Path, ref_shape):
    """
    Load NRRD if present.
    Otherwise return a zero-filled volume.
    """

    if path.exists():

        data, _ = load_nrrd(path)

        if data.shape != ref_shape:
            raise ValueError(
                f"Shape mismatch in {path}: "
                f"{data.shape} != {ref_shape}"
            )

        return data

    print(f"    [MISSING] {path.name} -> using zeros")

    return np.zeros(ref_shape, dtype=np.int16)


# ============================================================
# MAJORITY VOTE + 6-NBHD FALLBACK
# ============================================================

def majority_vote_fusion_arrays(v1, v2, v3):

    if v1.shape != v2.shape or v1.shape != v3.shape:
        raise ValueError(
            f"Shape mismatch: "
            f"{v1.shape}, {v2.shape}, {v3.shape}"
        )

    shape = v1.shape
    n_voxels = v1.size

    a = v1.ravel()
    b = v2.ravel()
    c = v3.ravel()

    fused = np.empty(n_voxels, dtype=np.int16)

    same_ab = a == b
    same_ac = a == c
    same_bc = b == c

    fused[same_ab | same_ac] = a[same_ab | same_ac]

    mask_bc_only = same_bc & ~same_ab & ~same_ac
    fused[mask_bc_only] = b[mask_bc_only]

    disagree = ~(same_ab | same_ac | same_bc)

    if np.any(disagree):

        def pad(v):
            return np.pad(v, 1, mode="edge")

        v1p = pad(v1)
        v2p = pad(v2)
        v3p = pad(v3)

        shifts = [
            (slice(0, -2), slice(1, -1), slice(1, -1)),  # x-
            (slice(2, None), slice(1, -1), slice(1, -1)),  # x+
            (slice(1, -1), slice(0, -2), slice(1, -1)),  # y-
            (slice(1, -1), slice(2, None), slice(1, -1)),  # y+
            (slice(1, -1), slice(1, -1), slice(0, -2)),  # z-
            (slice(1, -1), slice(1, -1), slice(2, None)),  # z+
        ]

        neighbours = []

        for sl in shifts:
            neighbours.append(v1p[sl].ravel())
            neighbours.append(v2p[sl].ravel())
            neighbours.append(v3p[sl].ravel())

        neighbour_stack = np.stack(neighbours, axis=0)

        disagreement_indices = np.where(disagree)[0]

        for idx in disagreement_indices:

            labels = neighbour_stack[:, idx]

            counts = np.bincount(labels)

            fused[idx] = np.argmax(counts)

    return fused.reshape(shape)


# ============================================================
# PROCESS SINGLE STRUCTURE
# ============================================================

def process_structure(
    case_dir: Path,
    structure: str,
    ref_shape,
    ref_header,
    output_dir: Path,
):
    print(f"  Fusing {structure}...")

    paths = [
        case_dir / "reader1" / f"{case_dir.name}_{structure}.nrrd",
        case_dir / "reader2" / f"{case_dir.name}_{structure}.nrrd",
        case_dir / "reader3" / f"{case_dir.name}_{structure}.nrrd",
    ]

    volumes = [
        load_or_zero(paths[0], ref_shape),
        load_or_zero(paths[1], ref_shape),
        load_or_zero(paths[2], ref_shape),
    ]

    fused = majority_vote_fusion_arrays(
        volumes[0],
        volumes[1],
        volumes[2],
    )

    output_file = (
        output_dir /
        f"{case_dir.name}_{structure}.nrrd"
    )

    save_nrrd(
        fused,
        ref_header,
        output_file,
    )

    print(f"    Saved -> {output_file}")


# ============================================================
# PROCESS SINGLE CASE
# ============================================================

def process_case(
    case_dir: Path,
    fusion_root: Path,
):
    ref_shape, ref_header = get_reference_geometry(case_dir)

    case_out = fusion_root / case_dir.name

    cac_dir = case_out / "cac"
    eat_dir = case_out / "eat"

    cac_dir.mkdir(parents=True, exist_ok=True)
    eat_dir.mkdir(parents=True, exist_ok=True)

    process_structure(
        case_dir=case_dir,
        structure="Calcium",
        ref_shape=ref_shape,
        ref_header=ref_header,
        output_dir=cac_dir,
    )

    process_structure(
        case_dir=case_dir,
        structure="EAT",
        ref_shape=ref_shape,
        ref_header=ref_header,
        output_dir=eat_dir,
    )


# ============================================================
# PROCESS ALL CASES
# ============================================================

def process_all_cases(
    readers_root: Path,
    fusion_root: Path,
):
    readers_root = Path(readers_root)
    fusion_root = Path(fusion_root)

    fusion_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    case_dirs = sorted(
        d for d in readers_root.iterdir()
        if d.is_dir()
    )

    print(f"Found {len(case_dirs)} cases\n")

    processed = 0
    failed = 0

    for case_dir in case_dirs:

        if not (case_dir / "reader1").exists():
            continue

        print("=" * 70)
        print(f"Processing {case_dir.name}")
        print("=" * 70)

        try:
            process_case(
                case_dir=case_dir,
                fusion_root=fusion_root,
            )

            processed += 1

        except Exception as e:
            failed += 1
            print(f"[ERROR] {case_dir.name}: {e}")

        print()

    print("=" * 70)
    print(
        f"Fusion complete. "
        f"Processed={processed}, Failed={failed}"
    )

    return {
        "processed": processed,
        "failed": failed,
    }


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[1]

    readers_root = (
        project_root /
        "Data-raw" /
        "readers_masks"
    )

    fusion_root = (
        project_root /
        "Data-raw" /
        "fusion"
    )

    process_all_cases(
        readers_root=readers_root,
        fusion_root=fusion_root,
    )