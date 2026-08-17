#!/usr/bin/env python3
"""
Convert DICOM-SEG predictions into NIfTI layout.

Now pipeline-friendly via:
    run(data_raw_root, out_root, validate=True, num_workers=6)
"""

from __future__ import annotations

import argparse
import glob
import os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import pandas as pd
import nibabel as nib
import numpy as np
import pydicom
import csv 
from medclarity_metrics import agaston
from medclarity_metrics.strata import VESSEL_LABELS

# ============================================================
# CONSTANTS
# ============================================================

ARTERY_TO_LABEL = {name: lbl for lbl, name in VESSEL_LABELS.items()}

# ============================================================
# HELPERS
# ============================================================

def _series_dir(pd_dir: Path) -> Path:
    subs = [Path(p) for p in glob.glob(str(pd_dir / "*")) if os.path.isdir(p)]
    if len(subs) != 1:
        raise ValueError(f"{pd_dir}: expected exactly one series dir, got {len(subs)}")
    return subs[0]


def _image_dir(series_dir: Path) -> Path:
    subs = [Path(p) for p in glob.glob(str(series_dir / "image" / "*")) if os.path.isdir(p)]
    if len(subs) != 1:
        raise ValueError(f"{series_dir}: expected one image dir, got {len(subs)}")
    return subs[0]


def _seg_file(series_dir: Path, kind: str) -> Path | None:
    g = glob.glob(str(series_dir / kind / "**" / "*.dcm"), recursive=True)
    if len(g) > 1:
        raise ValueError(f"{series_dir}/{kind}: expected one SEG, got {len(g)}")
    return Path(g[0]) if g else None


def _ref_sop(frame_group) -> str | None:
    try:
        return str(
            frame_group.DerivationImageSequence[0]
            .SourceImageSequence[0]
            .ReferencedSOPInstanceUID
        )
    except Exception:
        return None


# ============================================================
# VOLUME BUILDERS
# ============================================================

def _eat_volume(seg_path: Path, sop2pos: dict, shape):
    ds = pydicom.dcmread(str(seg_path))
    pa = ds.pixel_array
    if pa.ndim == 2:
        pa = pa[None]

    vol = np.zeros(shape, dtype=np.uint8)
    mapped = 0
    fgs = ds.PerFrameFunctionalGroupsSequence

    for i, fg in enumerate(fgs):
        ref = _ref_sop(fg)
        if ref in sop2pos:
            vol[:, :, sop2pos[ref]] |= (pa[i] > 0).astype(np.uint8)
            mapped += 1

    return vol, mapped, len(fgs)


def _cac_volume(seg_path: Path, sop2pos: dict, shape):
    ds = pydicom.dcmread(str(seg_path))
    pa = ds.pixel_array
    if pa.ndim == 2:
        pa = pa[None]

    seg_to_label = {}
    for seg in getattr(ds, "SegmentSequence", []):
        num = int(seg.SegmentNumber)
        label = str(seg.SegmentLabel).replace("_mask", "").upper()
        if label in ARTERY_TO_LABEL:
            seg_to_label[num] = ARTERY_TO_LABEL[label]

    if not seg_to_label:
        raise ValueError(f"{seg_path}: no valid vessel labels")

    vol = np.zeros(shape, dtype=np.uint8)
    mapped = 0
    fgs = ds.PerFrameFunctionalGroupsSequence

    for i, fg in enumerate(fgs):
        try:
            seg_num = int(fg.SegmentIdentificationSequence[0].ReferencedSegmentNumber)
        except Exception:
            continue

        if seg_num not in seg_to_label:
            continue

        ref = _ref_sop(fg)
        if ref not in sop2pos:
            continue

        z = sop2pos[ref]
        lbl = seg_to_label[seg_num]
        vol[:, :, z][pa[i] > 0] = lbl
        mapped += 1

    return vol, mapped, len(fgs)


def _to_nifti_orientation(vol_hwd: np.ndarray):
    return np.transpose(vol_hwd, (1, 0, 2))


def _build_affine(pixel_spacing, slice_spacings):
    rs, cs = float(pixel_spacing[0]), float(pixel_spacing[1])
    sp = float(np.median(slice_spacings)) if len(slice_spacings) else 1.0

    affine = np.eye(4)
    affine[0, 0] = rs
    affine[1, 1] = cs
    affine[2, 2] = sp

    return affine, (rs, cs, sp)


def _save(arr, uid, out_dir, gt_dir, pred_dir, affine, zooms):
    # Create every directory that may be used
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    

    template = None
    for d in (gt_dir, pred_dir):
        p = d / f"{uid}.nii.gz"
        if p.exists():
            template = nib.load(str(p))
            break

    if template is not None:
        img = nib.Nifti1Image(arr.astype(np.uint8), template.affine, template.header)
        img.header.set_data_dtype(np.uint8)
    else:
        img = nib.Nifti1Image(arr.astype(np.uint8), affine)
        img.header.set_zooms(tuple(float(z) for z in zooms))

    nib.save(img, str(pred_dir / f"{uid}.nii.gz"))


# ============================================================
# CORE CASE PROCESSING
# ============================================================

def convert_case(
    pd_dir: Path,
    data_raw_root: Path,
    out_root: Path,
    validate: bool,
    caseid_to_serieid: dict,
):
    caseid = pd_dir.parent.name
    print("CaseID:", caseid)

    series_dir = _series_dir(pd_dir)
    image_dir = _image_dir(series_dir)

    if caseid not in caseid_to_serieid:
        raise ValueError(
            f"{caseid}: SeriesUID not found in metadata"
        )

    uid = caseid_to_serieid[caseid]

    print("SeriesUID:", uid)

    ct, px, sps, sop2pos = agaston.load_dicom_series_from_dir(str(image_dir))
    shape = ct.shape

    affine, zooms = _build_affine(px, sps)

    results = {"uid": uid, "shape": shape}

    for kind, builder, name in [
        ("eat", _eat_volume, "eat"),
        ("calcium", _cac_volume, "cac"),
    ]:
        seg = _seg_file(series_dir, kind)
        if seg is None:
            results[f"{name}_status"] = "missing"
            continue

        vol, mapped, total = builder(seg, sop2pos, shape)
        nii = _to_nifti_orientation(vol)

        out_dir = out_root / name / "pred_dcmseg"
        gt_dir = out_root / name / "gt_nii"
        pred_dir = out_root / name / "pred_niigz"

        _save(nii, uid, out_dir, gt_dir, pred_dir, affine, zooms)

        results[f"{name}_mapped"] = f"{mapped}/{total}"
        results[f"{name}_sum"] = int((nii > 0).sum())

        # ---------------- VALIDATION ----------------
        if validate:
            ref_path = pred_dir / f"{uid}.nii.gz"
            if ref_path.exists():
                ref = np.asarray(nib.load(str(ref_path)).dataobj)
                if ref.shape == nii.shape:
                    dice = 2 * ((ref > 0) & (nii > 0)).sum() / (
                        (ref > 0).sum() + (nii > 0).sum() + 1e-8
                    )
                    results[f"{name}_dice"] = float(dice)

    return results


# ============================================================
# PARALLEL PIPELINE RUN
# ============================================================

def _run_one(case, data_raw_root, out_root, validate, caseid_to_serieid):
    return convert_case(case / "medclarity_export", data_raw_root, out_root, validate, caseid_to_serieid)


def run(
    data_raw_root: Path,
    out_root: Path,
    validate: bool = True,
    num_workers: int | None = None,
):

    data_raw_root = Path(data_raw_root)
    out_root = Path(out_root)
    meta_caseid_serieid = pd.read_csv(data_raw_root/ "meta_dicom_series.csv")
    caseid_to_seriesuid = dict(
                                zip(
                                    meta_caseid_serieid["ID"],
                                    meta_caseid_serieid["SeriesUID"],
                                )
)

    cases = [
        c for c in sorted(data_raw_root.iterdir())
        if c.is_dir() and (c / "medclarity_export").exists()
    ]

    print(f"[INFO] Converting {len(cases)} cases")

    num_workers = num_workers or max(1, os.cpu_count() - 1)
    num_workers = min(num_workers, 8)

    ok = 0
    failed_cases = []

    future_to_case = {}

    with ProcessPoolExecutor(max_workers=num_workers) as ex:
        for case in cases:
            future = ex.submit(
                _run_one,
                case,
                data_raw_root,
                out_root,
                validate,
                caseid_to_seriesuid,
            )
            future_to_case[future] = case.name

        for fut in as_completed(future_to_case):
            case_id = future_to_case[fut]

            try:
                res = fut.result()
                ok += 1
                print(f"[OK] {res['uid']} {res['shape']}")

            except Exception as e:
                reason = str(e)
                print(f"[ERROR] {case_id}: {reason}")
                failed_cases.append((case_id, reason))

    # Save failures
    csv_path = out_root / "failed_cases.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["caseid", "reason"])
        writer.writerows(failed_cases)

    print(f"\nDone: {ok}/{len(cases)}")
    print(f"Failed: {len(failed_cases)}")
    print(f"Failure log saved to: {csv_path}")

# ============================================================
# CLI WRAPPER
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-raw-root", type=Path, default=Path("Data-raw"))
    ap.add_argument("--out-root", type=Path, default=Path("Data"))
    ap.add_argument("--no-validate", action="store_true")
    ap.add_argument("--workers", type=int, default=None)

    args = ap.parse_args()

    run(
        data_raw_root=args.data_raw_root,
        out_root=args.out_root,
        validate=not args.no_validate,
        num_workers=args.workers,
    )


if __name__ == "__main__":
    main()