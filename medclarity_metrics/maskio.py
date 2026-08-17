"""Mask loading helpers for NIfTI, 3D Slicer NRRD, and DICOM-SEG masks."""

from __future__ import annotations

from dataclasses import dataclass
import gzip
import math
import re
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom

from .strata import VESSEL_LABELS


ARTERY_TO_LABEL = {name: label for label, name in VESSEL_LABELS.items()}
MASK_SUFFIXES = (".dcm", ".nii.gz", ".nii", ".nrrd")


@dataclass(frozen=True)
class Mask:
    data: np.ndarray
    zooms: tuple[float, float, float]


def strip_mask_suffix(path: Path) -> str:
    name = path.name
    for suffix in MASK_SUFFIXES:
        if name.endswith(suffix):
            return name[:-len(suffix)]
    return path.stem


def find_mask(mask_dir: Path, case_id: str) -> Path | None:
    for suffix in MASK_SUFFIXES:
        p = Path(mask_dir) / f"{case_id}{suffix}"
        if p.exists():
            return p
    return None


def list_masks(mask_dir: Path) -> list[Path]:
    """Return one mask per case using ``MASK_SUFFIXES`` priority order."""
    mask_dir = Path(mask_dir)
    selected: dict[str, Path] = {}
    for suffix in MASK_SUFFIXES:
        for path in sorted(mask_dir.glob(f"*{suffix}")):
            selected.setdefault(strip_mask_suffix(path), path)
    return [selected[k] for k in sorted(selected)]


def _read_nifti(path: Path) -> Mask:
    img = nib.load(str(path))
    return Mask(np.asarray(img.dataobj), tuple(float(z) for z in img.header.get_zooms()[:3]))


def _read_nrrd(path: Path, kind: str | None) -> Mask:
    raw = path.read_bytes()
    for sep in (b"\n\n", b"\r\n\r\n"):
        idx = raw.find(sep)
        if idx >= 0:
            header = raw[:idx].decode("latin1")
            payload = raw[idx + len(sep):]
            break
    else:
        raise ValueError(f"{path}: NRRD header terminator not found")

    fields: dict[str, str] = {}
    slicer_meta: dict[str, str] = {}
    for line in header.splitlines():
        m = re.match(r"^(Segment\d+_[^:]+):=(.*)$", line)
        if m:
            slicer_meta[m.group(1)] = m.group(2).strip()
            continue
        if line and not line.startswith("#") and ":" in line:
            key, value = line.split(":", 1)
            fields[key.strip()] = value.strip()

    sizes = tuple(int(x) for x in fields["sizes"].split())
    dtype_name = fields["type"].lower()
    if dtype_name not in {"unsigned char", "uint8", "uchar"}:
        raise ValueError(f"{path}: unsupported NRRD type {fields['type']!r}")

    encoding = fields.get("encoding", "raw").lower()
    if encoding in {"gzip", "gz"}:
        payload = gzip.decompress(payload)
    elif encoding != "raw":
        raise ValueError(f"{path}: unsupported NRRD encoding {encoding!r}")

    arr = np.frombuffer(payload, dtype=np.uint8)
    expected = math.prod(sizes)
    if arr.size != expected:
        raise ValueError(f"{path}: payload has {arr.size} voxels; expected {expected}")

    # 3D Slicer writes NRRD data with axis 0 fastest. Fortran reshape makes
    # array coordinates match Slicer's Segment*_Extent x/y/z coordinates.
    arr = arr.reshape(sizes, order="F").copy()

    if kind == "cac":
        by_segment: dict[int, dict[str, str]] = {}
        for key, value in slicer_meta.items():
            m = re.match(r"Segment(\d+)_(Name|LabelValue)$", key)
            if m:
                by_segment.setdefault(int(m.group(1)), {})[m.group(2)] = value
        remapped = np.zeros(arr.shape, dtype=np.uint8)
        mapped_any = False
        for meta in by_segment.values():
            name = meta.get("Name", "").strip().upper()
            label = ARTERY_TO_LABEL.get(name)
            if label is None or "LabelValue" not in meta:
                continue
            remapped[arr == int(meta["LabelValue"])] = label
            mapped_any = True
        if mapped_any:
            arr = remapped

    directions = re.findall(r"\(([^)]*)\)", fields.get("space directions", ""))
    if len(directions) == 3:
        zooms = tuple(
            float(np.linalg.norm([float(x) for x in group.split(",")]))
            for group in directions
        )
    else:
        zooms = (1.0, 1.0, 1.0)
    return Mask(arr, zooms)


def _ref_sop(frame_group) -> str | None:
    try:
        return str(frame_group.DerivationImageSequence[0]
                   .SourceImageSequence[0].ReferencedSOPInstanceUID)
    except (AttributeError, IndexError):
        return None


def _segment_label(label: str, kind: str | None) -> int | None:
    if kind == "eat":
        return 1
    clean = label.upper().replace("_MASK", "").replace(" MASK", "")
    return ARTERY_TO_LABEL.get(clean)


def _read_dicomseg(path: Path, kind: str | None, dicom_dir: Path | None) -> Mask:
    if dicom_dir is None:
        raise ValueError(f"{path}: DICOM-SEG loading requires the referenced DICOM CT directory")

    from . import agaston

    ct, pixel_spacing, slice_spacings, sop2pos = agaston.load_dicom_series_from_dir(str(dicom_dir))
    ds = pydicom.dcmread(str(path))
    pixels = ds.pixel_array
    if pixels.ndim == 2:
        pixels = pixels[None]

    seg_to_label: dict[int, int] = {}
    for seg in getattr(ds, "SegmentSequence", []):
        label = _segment_label(str(getattr(seg, "SegmentLabel", "")), kind)
        if label is not None:
            seg_to_label[int(seg.SegmentNumber)] = label
    if kind == "cac" and not seg_to_label:
        raise ValueError(f"{path}: no recognized CAC vessel segment labels")

    vol = np.zeros(ct.shape, dtype=np.uint8)
    for i, frame_group in enumerate(ds.PerFrameFunctionalGroupsSequence):
        ref = _ref_sop(frame_group)
        if ref is None or ref not in sop2pos:
            continue
        try:
            seg_num = int(frame_group.SegmentIdentificationSequence[0].ReferencedSegmentNumber)
        except (AttributeError, IndexError):
            continue
        label = seg_to_label.get(seg_num)
        if label is None:
            continue
        z = sop2pos[ref]
        on = pixels[i] > 0
        if kind == "eat":
            vol[:, :, z] |= on.astype(np.uint8)
        else:
            vol[:, :, z][on] = label

    # Repo mask orientation is the same NIfTI-like convention used elsewhere:
    # DICOM CT (H, W, D) -> mask (W, H, D).
    arr = np.transpose(vol, (1, 0, 2))
    slice_spacing = float(np.median(slice_spacings)) if len(slice_spacings) else 1.0
    zooms = (float(pixel_spacing[0]), float(pixel_spacing[1]), slice_spacing)
    return Mask(arr, zooms)


def load_mask(path: Path, kind: str | None = None, dicom_dir: Path | None = None) -> Mask:
    path = Path(path)
    if path.name.endswith((".nii.gz", ".nii")):
        return _read_nifti(path)
    if path.name.endswith(".nrrd"):
        return _read_nrrd(path, kind)
    if path.name.endswith(".dcm"):
        return _read_dicomseg(path, kind, dicom_dir)
    raise ValueError(f"{path}: unsupported mask file extension")
