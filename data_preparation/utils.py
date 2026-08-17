
from pathlib import Path
import shutil
import numpy as np
import nibabel as nib
import pydicom
import nrrd
import re
# ============================================================
# DICOM GEOMETRY (FIXED SPACING)
# ============================================================
READER_REGEX = re.compile(r"(reader\s*\d+|\d+\.\s*reader\s*\d+)", re.IGNORECASE)

def find_dicom_files(dicom_dir: Path):
    """
    Return all valid DICOM files under dicom_dir recursively,
    regardless of filename or extension.
    """
    dicom_dir = Path(dicom_dir)

    files = []

    for f in sorted(dicom_dir.rglob("*")):
        if not f.is_file():
            continue

        try:
            pydicom.dcmread(f, stop_before_pixels=True, force=True)
            files.append(f)
        except Exception:
            pass

    if not files:
        raise RuntimeError(f"No DICOM files found in {dicom_dir}")

    return files


def get_dicom_affine(dicom_dir: Path):
    files = find_dicom_files(dicom_dir)

    slices = [
        pydicom.dcmread(f, stop_before_pixels=True, force=True)
        for f in files
    ]

    # Sort slices if possible
    if all(hasattr(ds, "InstanceNumber") for ds in slices):
        slices.sort(key=lambda ds: int(ds.InstanceNumber))
    elif all(hasattr(ds, "ImagePositionPatient") for ds in slices):
        slices.sort(key=lambda ds: float(ds.ImagePositionPatient[2]))

    px = slices[0].PixelSpacing
    dy = float(px[0])
    dx = float(px[1])

    z = [
        float(ds.ImagePositionPatient[2])
        for ds in slices
        if hasattr(ds, "ImagePositionPatient")
    ]

    if len(z) > 1:
        dz = float(np.median(np.diff(sorted(z))))
    else:
        dz = float(getattr(slices[0], "SliceThickness", 1.0))

    affine = np.eye(4)
    affine[0, 0] = dx
    affine[1, 1] = dy
    affine[2, 2] = dz

    return affine, (dx, dy, dz)


# ============================================================
# DICOM SERIES ID
# ============================================================
def get_dicom_series_id(dicom_dir: Path):
    files = find_dicom_files(dicom_dir)

    ds = pydicom.dcmread(files[0], stop_before_pixels=True, force=True)

    return getattr(
        ds,
        "SeriesInstanceUID",
        str(getattr(ds, "SeriesNumber", ""))
    )
# ============================================================
# COPY DICOM
# ============================================================

def copy_dicom_series(src_dir: Path, dst_dir: Path):
    src_dir = Path(src_dir)
    dst_dir = Path(dst_dir)

    for f in find_dicom_files(src_dir):
        relative = f.relative_to(src_dir)
        target = dst_dir / relative
        target.parent.mkdir(parents=True, exist_ok=True)

        shutil.copy2(f, target)


# ============================================================
# NRRD IO
# ============================================================

def load_nrrd(path: Path):
    data, header = nrrd.read(str(path))
    return data.astype(np.int16), header


def save_nifti(mask: np.ndarray, out_path: Path, affine):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(mask.astype(np.uint8), affine)
    nib.save(img, str(out_path))


# ============================================================
# READER DETECTION
# ============================================================

def detect_reader_folders(case_dir: Path):
    readers = []

    for d in case_dir.iterdir():
        if d.is_dir() and READER_REGEX.search(d.name):
            readers.append(d)

    if not readers:
        raise RuntimeError(f"No reader folders in {case_dir}")

    return sorted(readers, key=lambda x: x.name)


# ============================================================
# SAFE FILE FINDER
# ============================================================

def find_mask_file(reader_dir: Path, structure: str):
    candidates = list(reader_dir.glob(f"*{structure}*.nrrd"))

    if not candidates:
        return None

    return sorted(candidates, key=lambda p: len(p.name))[0]


# ============================================================
# SAFE LOADER
# ============================================================

def load_mask_or_zero(path, shape):
    if path is None:
        return np.zeros(shape, dtype=np.int16)

    data, _ = load_nrrd(path)

    if data.size == 0:
        #print(f"[WARN] Empty mask -> {path}")
        return np.zeros(shape, dtype=np.int16)

    if data.shape == (1, 1, 1):
        #print(f"[WARN] Dummy mask -> {path}")
        return np.zeros(shape, dtype=np.int16)

    if data.shape != shape:
        raise ValueError(f"Shape mismatch {path}: {data.shape} != {shape}")

    return data


# ============================================================
# REFERENCE GEOMETRY
# ============================================================

def get_reference_geometry(case_dir: Path):
    readers = detect_reader_folders(case_dir)

    for r in readers:
        p = find_mask_file(r, "EAT")
        if p is not None:
            data, header = load_nrrd(p)
            return data.shape, header

    raise RuntimeError(f"No EAT reference in {case_dir}")