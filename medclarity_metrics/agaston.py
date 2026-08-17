# =============================================================================
# VENDORED from theiahealth-compute:
#   theiahealth_compute/theiahealth_metrics/calcium_metrics.py
# AUTHORITATIVE Agatston implementation and the single source of truth for
# calcium scoring. The scoring FORMULAS are unchanged from the source.
# Local fix: align_nifti_to_dicom() drops the two axis-flips the source used for
# its DICOM-SEG (R,A,S) masks — those flips misalign the nnU-Net masks used here,
# zeroing the score. The correct transform for this dataset is a plain
# np.transpose(mask, (1, 0, 2)) (validated: reproduces reference totals, corr
# > 0.999). See medclarity_metrics/agatston_eval.py for how this module is driven.
# Also: two cosmetic lint fixes (a spurious f-string prefix, an unused variable)
# with no behavioral change.
# =============================================================================
"""
Filename: calcium_metrics.py

Description:
------------
Computes coronary artery calcium (CAC) scores using the standard Agatston methodology.
This module implements the correct Agatston scoring algorithm as defined in the original
1990 paper and subsequent standardization guidelines.

Key Features:
- 2D slice-by-slice analysis (not 3D volumetric)
- 8-connectivity for connected component analysis
- Density Weighting Factor (DWF) based on maximum HU within each lesion
- Minimum lesion area threshold of 1 mm²
- Per-slice spacing computed from ImagePositionPatient Z coordinates
- Slice spacing correction factor (spacing / AGATSTON_REFERENCE_THICKNESS)

References:
- Agatston AS, et al. J Am Coll Cardiol 1990;15:827-32
- van der Bijl N, et al. Int J Cardiovasc Imaging 2010;26:473-482
- CAC-DRS (Coronary Artery Calcium Data and Reporting System) 2022

Author: TheiaHealth
"""

import base64
import io
import logging
from typing import Dict, List, Optional, Tuple, Union

import nibabel as nib
import numpy as np
import pydicom
from scipy import ndimage

logger = logging.getLogger(__name__)

# =============================================================================
# AGATSTON SCORING CONSTANTS
# =============================================================================

# Minimum HU threshold for calcium detection (Agatston 1990)
HU_THRESHOLD = 130.0

# Minimum lesion area in mm² (to exclude noise)
MIN_AREA_MM2 = 1

# Density Weighting Factor (DWF) thresholds (Agatston 1990)
# DWF 0: < 130 HU (not calcium)
# DWF 1: 130-199 HU
# DWF 2: 200-299 HU
# DWF 3: 300-399 HU
# DWF 4: >= 400 HU
DWF_THRESHOLD_1 = 130  # >= 130 -> DWF 1
DWF_THRESHOLD_2 = 200  # >= 200 -> DWF 2
DWF_THRESHOLD_3 = 300  # >= 300 -> DWF 3
DWF_THRESHOLD_4 = 400  # >= 400 -> DWF 4

# Original Agatston slice thickness reference (mm)
AGATSTON_REFERENCE_THICKNESS = 3.0

# =============================================================================
# ARTERY NAMES AND MASK FILENAMES
# =============================================================================

# Coronary artery names
ARTERY_LAD = "LAD"
ARTERY_LCX = "LCX"
ARTERY_LM = "LM"
ARTERY_RCA = "RCA"

ARTERY_NAMES = [ARTERY_LAD, ARTERY_LCX, ARTERY_LM, ARTERY_RCA]

# DICOM-SEG mask filenames
DICOMSEG_MASK_LAD = "LAD_mask.dcm"
DICOMSEG_MASK_LCX = "LCX_mask.dcm"
DICOMSEG_MASK_LM = "LM_mask.dcm"
DICOMSEG_MASK_RCA = "RCA_mask.dcm"

# NIfTI mask filenames
NIFTI_MASK_LAD = "LAD_mask.nii"
NIFTI_MASK_LCX = "LCX_mask.nii"
NIFTI_MASK_LM = "LM_mask.nii"
NIFTI_MASK_RCA = "RCA_mask.nii"

NIFTI_MASK_LAD_GZ = "LAD_mask.nii.gz"
NIFTI_MASK_LCX_GZ = "LCX_mask.nii.gz"
NIFTI_MASK_LM_GZ = "LM_mask.nii.gz"
NIFTI_MASK_RCA_GZ = "RCA_mask.nii.gz"

# Default mapping: DICOM-SEG filename -> artery name (for individual mask files)
DEFAULT_DICOMSEG_ARTERY_MAP = {
    DICOMSEG_MASK_LAD: ARTERY_LAD,
    DICOMSEG_MASK_LM: ARTERY_LM,
    DICOMSEG_MASK_LCX: ARTERY_LCX,
    DICOMSEG_MASK_RCA: ARTERY_RCA,
}

# Default mapping: segment label -> artery name (for stacked DICOM-SEG)
# Maps SegmentLabel values from stacked DICOM-SEG to canonical artery names
DEFAULT_SEGMENT_LABEL_TO_ARTERY_MAP = {
    "LAD_mask": ARTERY_LAD,
    "LCX_mask": ARTERY_LCX,
    "RCA_mask": ARTERY_RCA,
    "LM_mask": ARTERY_LM,
    # Alternative label formats
    "LAD": ARTERY_LAD,
    "LCX": ARTERY_LCX,
    "RCA": ARTERY_RCA,
    "LM": ARTERY_LM,
}

# Default mapping: artery name -> NIfTI filename
DEFAULT_NIFTI_MASK_MAP = {
    ARTERY_LAD: NIFTI_MASK_LAD,
    ARTERY_LCX: NIFTI_MASK_LCX,
    ARTERY_LM: NIFTI_MASK_LM,
    ARTERY_RCA: NIFTI_MASK_RCA,
}

DEFAULT_NIFTI_MASK_GZ_MAP = {
    ARTERY_LAD: NIFTI_MASK_LAD_GZ,
    ARTERY_LCX: NIFTI_MASK_LCX_GZ,
    ARTERY_LM: NIFTI_MASK_LM_GZ,
    ARTERY_RCA: NIFTI_MASK_RCA_GZ,
}

# =============================================================================
# NON-CONTIGUOUS SLICE HANDLING
# =============================================================================

# Non-contiguous slice handling mode:
# - True: Replace non-contiguous spacings with mode (most frequent) value
# - False: Use mode spacing for ALL slices and log warning
CAP_NON_CONTIGUOUS_SPACING = False


def get_density_weighting_factor(max_hu: float) -> int:
    """
    Get the Density Weighting Factor (DWF) based on the maximum HU value.

    As per Agatston (1990):
    - DWF 0: < DWF_THRESHOLD_1 (not calcium)
    - DWF 1: DWF_THRESHOLD_1 to DWF_THRESHOLD_2-1
    - DWF 2: DWF_THRESHOLD_2 to DWF_THRESHOLD_3-1
    - DWF 3: DWF_THRESHOLD_3 to DWF_THRESHOLD_4-1
    - DWF 4: >= DWF_THRESHOLD_4

    Args:
        max_hu: Maximum Hounsfield Unit value within the lesion

    Returns:
        Integer DWF value (0-4)
    """
    if max_hu >= DWF_THRESHOLD_4:
        return 4
    elif max_hu >= DWF_THRESHOLD_3:
        return 3
    elif max_hu >= DWF_THRESHOLD_2:
        return 2
    elif max_hu >= DWF_THRESHOLD_1:
        return 1
    else:
        return 0


def compute_slice_spacings_from_z_positions(z_positions: List[float]) -> List[float]:
    """
    Compute per-slice spacing from Z positions.

    For each slice, computes the spacing as the distance to the next slice.
    For the last slice, uses the spacing from the previous pair.

    Handles non-contiguous slices based on CAP_NON_CONTIGUOUS_SPACING:
    - If True: Replace non-matching spacings with mode (most frequent) value
    - If False: Use mode spacing for ALL slices and log warning

    Args:
        z_positions: List of Z coordinates (sorted)

    Returns:
        List of spacings, one per slice
    """
    from scipy import stats

    n = len(z_positions)
    if n == 0:
        raise ValueError("Cannot compute slice spacings: no Z positions provided")
    if n == 1:
        raise ValueError(
            "Cannot compute slice spacings: only 1 slice provided, need at least 2 slices"
        )

    # First pass: compute raw spacings
    raw_spacings = []
    for i in range(n):
        if i < n - 1:
            # Use forward difference
            spacing = abs(z_positions[i + 1] - z_positions[i])
        else:
            # Last slice: use the previous spacing
            spacing = abs(z_positions[i] - z_positions[i - 1])
        raw_spacings.append(spacing)

    # Round spacings to 2 decimal places to handle floating point comparison
    rounded_spacings = [round(s, 2) for s in raw_spacings]

    # Find mode (most frequent spacing)
    mode_result = stats.mode(rounded_spacings, keepdims=False)
    mode_spacing = float(mode_result.mode)

    # Detect non-contiguous slices (spacing != mode)
    non_contiguous_indices = [
        i for i, s in enumerate(rounded_spacings) if s != mode_spacing
    ]

    if not non_contiguous_indices:
        # All slices are contiguous
        return raw_spacings

    # Non-contiguous slices detected
    if CAP_NON_CONTIGUOUS_SPACING:
        # Replace non-matching spacings with mode value
        corrected_spacings = [
            mode_spacing if round(s, 2) != mode_spacing else s for s in raw_spacings
        ]
        logger.warning(
            f"Non-contiguous slices detected at indices {non_contiguous_indices}. "
            f"Replacing with mode spacing ({mode_spacing:.2f}mm). "
            f"Original spacings: {[raw_spacings[i] for i in non_contiguous_indices]}"
        )
        return corrected_spacings
    else:
        # Use mode spacing for ALL slices
        logger.warning(
            f"Non-contiguous slices detected at indices {non_contiguous_indices}. "
            f"Using mode spacing ({mode_spacing:.2f}mm) for ALL slices. "
            f"Original spacings: {raw_spacings}"
        )
        return [mode_spacing] * n


def compute_slice_calcium_scores(
    ct_slice: np.ndarray,
    mask_slice: np.ndarray,
    pixel_spacing: Tuple[float, float],
    slice_spacing: float,
    hu_threshold: float = HU_THRESHOLD,
    min_area_mm2: float = MIN_AREA_MM2,
) -> Dict:
    """
    Compute calcium scores for a single 2D slice using 8-connectivity.

    Args:
        ct_slice: 2D numpy array of CT HU values (height x width)
        mask_slice: 2D binary mask indicating calcium regions (height x width)
        pixel_spacing: Tuple of (row_spacing, col_spacing) in mm
        slice_spacing: Spacing for this slice in mm (from Z position difference)
        hu_threshold: Minimum HU threshold (default HU_THRESHOLD)
        min_area_mm2: Minimum lesion area in mm² (default MIN_AREA_MM2)

    Returns:
        Dictionary containing:
        - lesion_count: Number of lesions meeting threshold criteria
        - total_area_mm2: Total area of all valid lesions in mm²
        - agatston_score: Agatston score for this slice (with thickness correction)
        - volume_score: Volume score for this slice in mm³
        - lesion_details: List of dictionaries with details for each lesion
    """
    pixel_area_mm2 = pixel_spacing[0] * pixel_spacing[1]

    # Apply both mask and HU threshold
    # The mask indicates which pixels are labeled as calcium by the model
    # We also ensure the HU value is above threshold
    calcium_binary = (mask_slice > 0) & (ct_slice >= hu_threshold)

    if not np.any(calcium_binary):
        return {
            "lesion_count": 0,
            "total_area_mm2": 0.0,
            "agatston_score": 0.0,
            "volume_score": 0.0,
            "slice_spacing": slice_spacing,
            "lesion_details": [],
        }

    # 8-connectivity connected component analysis (2D)
    # structure defines 8-connectivity: diagonals included
    structure = ndimage.generate_binary_structure(2, 2)  # 8-connectivity
    labeled_array, num_features = ndimage.label(calcium_binary, structure=structure)

    lesion_count = 0
    total_area_mm2 = 0.0
    agatston_score = 0.0
    volume_score = 0.0
    lesion_details = []

    # Correction factor for this slice
    correction_factor = slice_spacing / AGATSTON_REFERENCE_THICKNESS

    for lesion_label in range(1, num_features + 1):
        lesion_mask = labeled_array == lesion_label
        pixel_count = np.sum(lesion_mask)
        lesion_area_mm2 = pixel_count * pixel_area_mm2

        # Skip lesions smaller than 1 mm²
        if lesion_area_mm2 < min_area_mm2:
            continue

        # Get HU values for this lesion
        lesion_hu_values = ct_slice[lesion_mask]
        max_hu = np.max(lesion_hu_values)

        # Only count if max HU is above threshold
        if max_hu < hu_threshold:
            continue

        # Calculate DWF based on maximum HU
        dwf = get_density_weighting_factor(max_hu)

        # Calculate lesion Agatston score with thickness correction
        lesion_agatston = lesion_area_mm2 * dwf * correction_factor

        # Calculate lesion volume
        lesion_volume = lesion_area_mm2 * slice_spacing

        lesion_count += 1
        total_area_mm2 += lesion_area_mm2
        agatston_score += lesion_agatston
        volume_score += lesion_volume

        lesion_details.append(
            {
                "pixel_count": int(pixel_count),
                "area_mm2": float(lesion_area_mm2),
                "max_hu": float(max_hu),
                "mean_hu": float(np.mean(lesion_hu_values)),
                "dwf": dwf,
                "agatston_score": float(lesion_agatston),
                "volume_mm3": float(lesion_volume),
            }
        )

    return {
        "lesion_count": lesion_count,
        "total_area_mm2": total_area_mm2,
        "agatston_score": agatston_score,
        "volume_score": volume_score,
        "slice_spacing": slice_spacing,
        "lesion_details": lesion_details,
    }


def compute_calcium_scores_from_arrays(
    ct_volume: np.ndarray,
    mask_volume: np.ndarray,
    pixel_spacing: Tuple[float, float],
    slice_spacings: List[float],
    hu_threshold: float = HU_THRESHOLD,
    min_area_mm2: float = MIN_AREA_MM2,
) -> Dict:
    """
    Compute calcium scores from CT volume and mask arrays.

    Uses 2D slice-by-slice analysis with 8-connectivity as per the original
    Agatston methodology. Applies per-slice spacing correction factor.

    Args:
        ct_volume: 3D numpy array of CT HU values. Shape (H, W, D)
        mask_volume: 3D binary mask. Must match ct_volume shape.
        pixel_spacing: Tuple of (row_spacing, col_spacing) in mm
        slice_spacings: List of per-slice spacings in mm (one per slice)
        hu_threshold: Minimum HU threshold (default HU_THRESHOLD)
        min_area_mm2: Minimum lesion area in mm² (default MIN_AREA_MM2)

    Returns:
        Dictionary containing:
        - lesion_count: Total number of lesions
        - total_volume_mm3: Total calcium volume in mm³
        - agatston_score: Total Agatston score (with per-slice thickness correction)
        - volume_score: Volume score in mm³
        - per_slice_results: List of per-slice results
    """
    # Ensure volumes have the same shape
    if ct_volume.shape != mask_volume.shape:
        raise ValueError(
            f"CT volume shape {ct_volume.shape} does not match mask shape {mask_volume.shape}"
        )

    num_slices = ct_volume.shape[2]

    if len(slice_spacings) != num_slices:
        raise ValueError(
            f"Number of slice spacings ({len(slice_spacings)}) does not match number of slices ({num_slices})"
        )

    total_lesion_count = 0
    total_agatston = 0.0
    total_volume = 0.0
    per_slice_results = []

    for slice_idx in range(num_slices):
        ct_slice = ct_volume[:, :, slice_idx]
        mask_slice = mask_volume[:, :, slice_idx]
        slice_spacing = slice_spacings[slice_idx]

        slice_result = compute_slice_calcium_scores(
            ct_slice=ct_slice,
            mask_slice=mask_slice,
            pixel_spacing=pixel_spacing,
            slice_spacing=slice_spacing,
            hu_threshold=hu_threshold,
            min_area_mm2=min_area_mm2,
        )

        total_lesion_count += slice_result["lesion_count"]
        total_agatston += slice_result["agatston_score"]
        total_volume += slice_result["volume_score"]

        if slice_result["lesion_count"] > 0:
            per_slice_results.append({"slice_index": slice_idx, **slice_result})

    return {
        "lesion_count": total_lesion_count,
        "total_volume_mm3": total_volume,
        "agatston_score": total_agatston,
        "volume_score": total_volume,
        "per_slice_results": per_slice_results,
    }


def load_dicom_series_from_bytes(
    dicom_files: Dict[str, str],
) -> Tuple[np.ndarray, Tuple[float, float], List[float], Dict]:
    """
    Load DICOM series from base64-encoded files.

    Args:
        dicom_files: Dictionary mapping filename to base64-encoded DICOM data

    Returns:
        Tuple of:
        - ct_volume: 3D numpy array of HU values (H, W, D)
        - pixel_spacing: (row_spacing, col_spacing) in mm
        - slice_spacings: List of per-slice spacings computed from Z positions
        - sop_uid_to_position: Mapping of SOP Instance UID to slice position
    """
    frames = []

    for filename, encoded_data in dicom_files.items():
        dicom_bytes = base64.b64decode(encoded_data)
        ds = pydicom.dcmread(io.BytesIO(dicom_bytes))

        # Get position for ordering
        sop_uid = str(ds.SOPInstanceUID)

        # Get image position for proper ordering (use Z coordinate)
        if not hasattr(ds, "ImagePositionPatient"):
            raise ValueError(
                "DICOM file missing ImagePositionPatient tag (required for Z position)"
            )
        z_position = float(ds.ImagePositionPatient[2])

        frames.append((z_position, sop_uid, ds.pixel_array, ds))

    # Sort by Z position
    frames.sort(key=lambda x: x[0])

    # Extract Z positions and compute per-slice spacings
    z_positions = [f[0] for f in frames]
    slice_spacings = compute_slice_spacings_from_z_positions(z_positions)

    # Build volume and metadata mapping
    pixel_arrays = [f[2] for f in frames]
    sop_uid_to_position = {f[1]: i for i, f in enumerate(frames)}

    # Get metadata from first frame
    first_ds = frames[0][3]

    pixel_spacing = (float(first_ds.PixelSpacing[0]), float(first_ds.PixelSpacing[1]))

    if not hasattr(first_ds, "RescaleSlope"):
        raise ValueError(
            "DICOM file missing RescaleSlope tag (required for HU conversion)"
        )
    if not hasattr(first_ds, "RescaleIntercept"):
        raise ValueError(
            "DICOM file missing RescaleIntercept tag (required for HU conversion)"
        )
    rescale_slope = float(first_ds.RescaleSlope)
    rescale_intercept = float(first_ds.RescaleIntercept)

    # Stack to 3D volume (H, W, D)
    ct_volume = np.stack(pixel_arrays, axis=2)

    # Convert to HU
    ct_volume = ct_volume.astype(np.float32) * rescale_slope + rescale_intercept

    return ct_volume, pixel_spacing, slice_spacings, sop_uid_to_position


def load_dicom_series_from_dir(
    dicom_dir: str,
) -> Tuple[np.ndarray, Tuple[float, float], List[float], Dict]:
    """
    Load DICOM series from a directory path.

    Args:
        dicom_dir: Path to directory containing DICOM files

    Returns:
        Tuple of:
        - ct_volume: 3D numpy array of HU values (H, W, D)
        - pixel_spacing: (row_spacing, col_spacing) in mm
        - slice_spacings: List of per-slice spacings computed from Z positions
        - sop_uid_to_position: Mapping of SOP Instance UID to slice position
    """
    import os

    frames = []

    dicom_files = [
        f
        for f in os.listdir(dicom_dir)
        if not f.startswith(".") and os.path.isfile(os.path.join(dicom_dir, f))
    ]

    for filename in dicom_files:
        filepath = os.path.join(dicom_dir, filename)
        try:
            ds = pydicom.dcmread(filepath)

            # Skip non-image DICOM files
            if not hasattr(ds, "pixel_array"):
                continue

            sop_uid = str(ds.SOPInstanceUID)

            # Get image position for proper ordering
            if not hasattr(ds, "ImagePositionPatient"):
                raise ValueError(
                    f"DICOM file {filename} missing ImagePositionPatient tag (required for Z position)"
                )
            z_position = float(ds.ImagePositionPatient[2])

            frames.append((z_position, sop_uid, ds.pixel_array, ds))
        except Exception:
            continue

    if not frames:
        raise ValueError(f"No valid DICOM files found in {dicom_dir}")

    # Sort by Z position
    frames.sort(key=lambda x: x[0])

    # Extract Z positions and compute per-slice spacings
    z_positions = [f[0] for f in frames]
    slice_spacings = compute_slice_spacings_from_z_positions(z_positions)

    # Build volume and metadata mapping
    pixel_arrays = [f[2] for f in frames]
    sop_uid_to_position = {f[1]: i for i, f in enumerate(frames)}

    # Get metadata from first frame
    first_ds = frames[0][3]

    pixel_spacing = (float(first_ds.PixelSpacing[0]), float(first_ds.PixelSpacing[1]))

    if not hasattr(first_ds, "RescaleSlope"):
        raise ValueError(
            "DICOM file missing RescaleSlope tag (required for HU conversion)"
        )
    if not hasattr(first_ds, "RescaleIntercept"):
        raise ValueError(
            "DICOM file missing RescaleIntercept tag (required for HU conversion)"
        )
    rescale_slope = float(first_ds.RescaleSlope)
    rescale_intercept = float(first_ds.RescaleIntercept)

    # Stack to 3D volume (H, W, D)
    ct_volume = np.stack(pixel_arrays, axis=2)

    # Convert to HU
    ct_volume = ct_volume.astype(np.float32) * rescale_slope + rescale_intercept

    return ct_volume, pixel_spacing, slice_spacings, sop_uid_to_position


def load_nifti_mask_from_file(nifti_path: str) -> np.ndarray:
    """
    Load a NIfTI mask file.

    Args:
        nifti_path: Path to NIfTI file (.nii or .nii.gz)

    Returns:
        3D numpy array of the mask
    """
    nii = nib.load(nifti_path)
    return np.asarray(nii.dataobj)


def load_nifti_mask_from_bytes(encoded_data: str) -> np.ndarray:
    """
    Load a NIfTI mask from base64-encoded data.

    Args:
        encoded_data: Base64-encoded NIfTI file data

    Returns:
        3D numpy array of the mask
    """
    import gzip

    nifti_bytes = base64.b64decode(encoded_data)

    # Try to decompress if gzipped
    try:
        nifti_bytes = gzip.decompress(nifti_bytes)
    except gzip.BadGzipFile:
        pass  # Not gzipped

    # Create a file-like object
    nifti_buffer = io.BytesIO(nifti_bytes)

    # Load with nibabel
    nii = nib.load(nib.FileHolder(fileobj=nifti_buffer))
    return np.asarray(nii.dataobj)


def load_dicomseg_mask_from_bytes(
    dicomseg_data: str,
    sop_uid_to_position: Dict[str, int],
    target_shape: Tuple[int, int, int],
) -> np.ndarray:
    """
    Load a DICOM-SEG mask and map frames to the correct slice positions.

    Args:
        dicomseg_data: Base64-encoded DICOM-SEG data
        sop_uid_to_position: Mapping of SOP Instance UID to slice position
        target_shape: Target volume shape (H, W, D)

    Returns:
        3D numpy array of the mask (H, W, D)
    """
    dicom_bytes = base64.b64decode(dicomseg_data)
    ds = pydicom.dcmread(io.BytesIO(dicom_bytes))

    pixel_array = ds.pixel_array

    # Handle 2D case
    if len(pixel_array.shape) == 2:
        pixel_array = np.expand_dims(pixel_array, axis=0)

    # Create empty volume
    mask_volume = np.zeros(target_shape, dtype=np.uint8)

    # Map frames to correct positions using referenced SOP UIDs
    if hasattr(ds, "PerFrameFunctionalGroupsSequence"):
        for i, frame_group in enumerate(ds.PerFrameFunctionalGroupsSequence):
            try:
                ref_sop_uid = str(
                    frame_group.DerivationImageSequence[0]
                    .SourceImageSequence[0]
                    .ReferencedSOPInstanceUID
                )
                if ref_sop_uid in sop_uid_to_position:
                    slice_idx = sop_uid_to_position[ref_sop_uid]
                    mask_volume[:, :, slice_idx] = pixel_array[i, :, :]
            except (AttributeError, IndexError):
                continue
    else:
        # If no per-frame info, assume direct mapping
        num_frames = pixel_array.shape[0]
        for i in range(min(num_frames, target_shape[2])):
            mask_volume[:, :, i] = pixel_array[i, :, :]

    return mask_volume


def load_stacked_dicomseg_masks_from_bytes(
    dicomseg_data: str,
    sop_uid_to_position: Dict[str, int],
    target_shape: Tuple[int, int, int],
) -> Dict[str, np.ndarray]:
    """
    Load a stacked DICOM-SEG with multiple segments and extract per-artery masks.

    Stacked DICOM-SEG files contain multiple segments (e.g., LAD, LCX, RCA, LM)
    in a single file, with each frame tagged with a segment number.

    Args:
        dicomseg_data: Base64-encoded DICOM-SEG data
        sop_uid_to_position: Mapping of SOP Instance UID to slice position
        target_shape: Target volume shape (H, W, D)

    Returns:
        Dictionary mapping artery name to 3D numpy array mask (H, W, D)
    """
    dicom_bytes = base64.b64decode(dicomseg_data)
    ds = pydicom.dcmread(io.BytesIO(dicom_bytes))

    pixel_array = ds.pixel_array

    # Handle 2D case
    if len(pixel_array.shape) == 2:
        pixel_array = np.expand_dims(pixel_array, axis=0)

    # Build segment number -> artery name mapping from SegmentSequence
    segment_to_artery = {}
    if hasattr(ds, "SegmentSequence"):
        for seg in ds.SegmentSequence:
            seg_num = int(seg.SegmentNumber)
            seg_label = str(seg.SegmentLabel)
            # Use configurable mapping for segment labels
            if seg_label in DEFAULT_SEGMENT_LABEL_TO_ARTERY_MAP:
                segment_to_artery[seg_num] = DEFAULT_SEGMENT_LABEL_TO_ARTERY_MAP[
                    seg_label
                ]
            else:
                # Fallback: try uppercase without _mask suffix
                artery_name = seg_label.replace("_mask", "").upper()
                if artery_name in ARTERY_NAMES:
                    segment_to_artery[seg_num] = artery_name

    if not segment_to_artery:
        raise ValueError(
            "Stacked DICOM-SEG does not contain valid segment labels for calcium arteries"
        )

    # Initialize mask volumes for each artery
    artery_masks = {
        artery: np.zeros(target_shape, dtype=np.uint8)
        for artery in segment_to_artery.values()
    }

    # Map frames to correct positions using segment number and referenced SOP UIDs
    if hasattr(ds, "PerFrameFunctionalGroupsSequence"):
        for i, frame_group in enumerate(ds.PerFrameFunctionalGroupsSequence):
            try:
                # Get segment number for this frame
                seg_num = int(
                    frame_group.SegmentIdentificationSequence[0].ReferencedSegmentNumber
                )
                if seg_num not in segment_to_artery:
                    continue
                artery_name = segment_to_artery[seg_num]

                # Get referenced SOP UID to find slice position
                ref_sop_uid = str(
                    frame_group.DerivationImageSequence[0]
                    .SourceImageSequence[0]
                    .ReferencedSOPInstanceUID
                )
                if ref_sop_uid in sop_uid_to_position:
                    slice_idx = sop_uid_to_position[ref_sop_uid]
                    artery_masks[artery_name][:, :, slice_idx] = pixel_array[i, :, :]
            except (AttributeError, IndexError):
                continue

    return artery_masks


def is_stacked_dicomseg(dicomseg_data: str) -> bool:
    """
    Check if a DICOM-SEG file contains multiple segments (stacked format).

    Args:
        dicomseg_data: Base64-encoded DICOM-SEG data

    Returns:
        True if the DICOM-SEG contains multiple segments, False otherwise
    """
    dicom_bytes = base64.b64decode(dicomseg_data)
    ds = pydicom.dcmread(io.BytesIO(dicom_bytes))

    if hasattr(ds, "SegmentSequence"):
        return len(ds.SegmentSequence) > 1
    return False


def dicom_to_nifti_orientation(data: np.ndarray) -> np.ndarray:
    """
    Convert DICOM pixel data to NIfTI orientation format.
    This matches the transformation used in the existing calcium.py.

    Args:
        data: 3D numpy array in DICOM orientation (H, W, D)

    Returns:
        3D numpy array in NIfTI orientation (D, W, H)
    """
    data = data.copy()
    data = np.flip(data, axis=0)
    data = np.flip(data, axis=2)
    data = np.flip(data, axis=1)
    data = np.transpose(data, (2, 1, 0))
    return data


def nifti_to_dicom_orientation(data: np.ndarray) -> np.ndarray:
    """
    Convert NIfTI orientation back to DICOM orientation.
    Inverse of dicom_to_nifti_orientation.

    Args:
        data: 3D numpy array in NIfTI orientation

    Returns:
        3D numpy array in DICOM orientation (H, W, D)
    """
    data = data.copy()
    # Reverse the transpose first
    data = np.transpose(data, (2, 1, 0))
    # Reverse the flips in reverse order
    data = np.flip(data, axis=1)
    data = np.flip(data, axis=2)
    data = np.flip(data, axis=0)
    return data


def compute_calcium_report(
    ct_volume: np.ndarray,
    artery_masks: Dict[str, np.ndarray],
    pixel_spacing: Tuple[float, float],
    slice_spacings: List[float],
    hu_threshold: float = HU_THRESHOLD,
    min_area_mm2: float = MIN_AREA_MM2,
) -> Dict:
    """
    Compute calcium scores for multiple arteries using the Agatston methodology.

    This function takes pre-loaded numpy arrays for CT volume and artery masks.
    It performs 2D slice-by-slice analysis with 8-connectivity connected component
    labeling and applies per-slice thickness correction (spacing / 3.0mm).

    IMPORTANT: If using NIfTI masks, you must first align them to DICOM orientation
    using align_nifti_to_dicom() before passing to this function. DICOM-SEG masks
    do not require alignment.

    Args:
        ct_volume: 3D numpy array of CT HU values with shape (H, W, D) where:
            - H = height (rows) in pixels
            - W = width (columns) in pixels
            - D = depth (number of slices)
            Values should be in Hounsfield Units (HU).

        artery_masks: Dictionary mapping artery name to 3D binary mask.
            Each mask must have the same shape as ct_volume.
            Example: {"LAD": np.array(...), "RCA": np.array(...), "LCX": np.array(...), "LM": np.array(...)}
            Mask values: 0 = background, >0 = calcium region.

        pixel_spacing: Tuple of (row_spacing, col_spacing) in mm.
            Typically from DICOM PixelSpacing tag.
            Example: (0.358, 0.358)

        slice_spacings: List of per-slice spacings in mm, one value per slice.
            Computed from ImagePositionPatient Z coordinate differences.
            Length must equal ct_volume.shape[2] (number of slices).
            Example: [3.0, 3.0, 3.0, ...] for 3mm slice thickness.

        hu_threshold: Minimum HU threshold for calcium detection (default: 130.0).
            Pixels below this threshold are not considered calcium.

        min_area_mm2: Minimum lesion area in mm² to be counted (default: 1.0).
            Lesions smaller than this are excluded as noise.

    Returns:
        Dictionary containing:
        {
            "LAD": {"lesion_count": int, "total_volume": float, "agatston_score": float},
            "RCA": {"lesion_count": int, "total_volume": float, "agatston_score": float},
            ...
            "total_agatston_score": float  # Sum of all artery scores
        }

    Example:
        >>> from theiahealth_compute.theiahealth_metrics.calcium_metrics import (
        ...     compute_calcium_report, load_dicom_series_from_dir,
        ...     load_nifti_mask_from_file, align_nifti_to_dicom
        ... )
        >>> ct_vol, pixel_sp, slice_sp, _ = load_dicom_series_from_dir("/path/to/dicom")
        >>> lad_mask = align_nifti_to_dicom(load_nifti_mask_from_file("/path/to/LAD_mask.nii"))
        >>> result = compute_calcium_report(ct_vol, {"LAD": lad_mask}, pixel_sp, slice_sp)
        >>> print(result["total_agatston_score"])
    """
    report = {}
    total_agatston = 0.0

    for artery_name, mask_volume in artery_masks.items():
        # Ensure mask matches CT volume shape
        if mask_volume.shape != ct_volume.shape:
            raise ValueError(
                f"Mask shape {mask_volume.shape} for {artery_name} "
                f"does not match CT volume shape {ct_volume.shape}"
            )

        artery_result = compute_calcium_scores_from_arrays(
            ct_volume=ct_volume,
            mask_volume=mask_volume,
            pixel_spacing=pixel_spacing,
            slice_spacings=slice_spacings,
            hu_threshold=hu_threshold,
            min_area_mm2=min_area_mm2,
        )

        report[artery_name] = {
            "lesion_count": artery_result["lesion_count"],
            "total_volume": artery_result["volume_score"],
            "agatston_score": artery_result["agatston_score"],
        }

        total_agatston += artery_result["agatston_score"]

    report["total_agatston_score"] = total_agatston

    return report


def align_nifti_to_dicom(mask_data: np.ndarray) -> np.ndarray:
    """
    Align a NIfTI segmentation mask to the DICOM CT orientation (H, W, D).

    For the nnU-Net masks in this project this is a single transpose of the
    in-plane axes (0 and 1) — no flips.

    NOTE (local fix): the upstream source additionally flipped axes 0 and 1 for
    its DICOM-SEG (R, A, S) masks. Those flips misalign the nnU-Net masks used
    here (mask voxels land on background, so the Agatston score collapses to 0).
    Removing them was validated against the reference scores to corr > 0.999.

    Args:
        mask_data: 3D numpy array from a NIfTI file (H, W, D)

    Returns:
        3D numpy array aligned with the DICOM CT orientation
    """
    mask_data = np.transpose(mask_data, (1, 0, 2))
    return mask_data


def compute_calcium_report_nifti(
    dicom_dir: str,
    mask_paths: Dict[str, str],
) -> Dict:
    """
    Compute calcium scores from DICOM series and NIfTI mask files.

    This is the main entry point for computing calcium scores when you have
    the original DICOM files and NIfTI segmentation masks.

    Args:
        dicom_dir: Path to directory containing DICOM files
        mask_paths: Dictionary mapping artery name to NIfTI mask file path
                   e.g., {'LAD': '/path/to/LAD_mask.nii.gz', ...}

    Returns:
        Calcium report dictionary with per-artery and total scores
    """
    # Load DICOM series (H, W, D)
    ct_volume, pixel_spacing, slice_spacings, _ = load_dicom_series_from_dir(dicom_dir)

    # Load masks and align NIfTI orientation to DICOM CT orientation
    artery_masks = {}
    for artery_name, mask_path in mask_paths.items():
        mask_data = load_nifti_mask_from_file(mask_path)
        mask_data = align_nifti_to_dicom(mask_data)
        artery_masks[artery_name] = mask_data

    # Compute report
    return compute_calcium_report(
        ct_volume=ct_volume,
        artery_masks=artery_masks,
        pixel_spacing=pixel_spacing,
        slice_spacings=slice_spacings,
    )


def compute_calcium_report_dicomseg_bytes(
    ncct_dicom_enc_d: Dict[str, str],
    calcium_dicomseg_enc_d: Dict[str, str],
    artery_label_reference: Optional[Dict[str, str]] = None,
) -> Dict:
    """
    Compute calcium scores from base64-encoded DICOM series and DICOM-SEG masks.

    This function handles two formats:
    1. Multiple individual binary mask files (LAD_mask.dcm, LCX_mask.dcm, etc.)
    2. A single stacked DICOM-SEG file with multiple segments (calcium_mask_stacked.dcm)

    Args:
        ncct_dicom_enc_d: Dictionary mapping filename to base64-encoded DICOM data
        calcium_dicomseg_enc_d: Dictionary mapping mask filename to base64-encoded DICOM-SEG.
                               Can be either:
                               - Multiple files: {"LAD_mask.dcm": ..., "LCX_mask.dcm": ...}
                               - Single stacked: {"calcium_mask_stacked.dcm": ...}
        artery_label_reference: Optional mapping of DICOM-SEG filename to artery name
                               Default: DEFAULT_DICOMSEG_ARTERY_MAP (used for individual masks)

    Returns:
        Calcium report dictionary with per-artery and total scores
    """
    if artery_label_reference is None:
        artery_label_reference = DEFAULT_DICOMSEG_ARTERY_MAP

    # Load DICOM series (H, W, D)
    ct_volume, pixel_spacing, slice_spacings, sop_uid_to_position = (
        load_dicom_series_from_bytes(ncct_dicom_enc_d)
    )

    # Detect if we have a stacked DICOM-SEG or individual masks
    artery_masks = {}

    for mask_filename, encoded_data in calcium_dicomseg_enc_d.items():
        # Check if this is a stacked DICOM-SEG (has multiple segments)
        if is_stacked_dicomseg(encoded_data):
            logger.info(
                f"Detected stacked DICOM-SEG: {mask_filename}, loading multi-segment masks"
            )
            stacked_masks = load_stacked_dicomseg_masks_from_bytes(
                encoded_data,
                sop_uid_to_position,
                ct_volume.shape,
            )
            artery_masks.update(stacked_masks)
            logger.info(
                f"Loaded arteries from stacked mask: {list(stacked_masks.keys())}"
            )
        elif mask_filename in artery_label_reference:
            # Individual binary mask file
            artery_name = artery_label_reference[mask_filename]
            mask_volume = load_dicomseg_mask_from_bytes(
                encoded_data,
                sop_uid_to_position,
                ct_volume.shape,
            )
            artery_masks[artery_name] = mask_volume

    if not artery_masks:
        logger.warning(
            f"No valid artery masks found. Files provided: {list(calcium_dicomseg_enc_d.keys())}"
        )

    # Compute report
    return compute_calcium_report(
        ct_volume=ct_volume,
        artery_masks=artery_masks,
        pixel_spacing=pixel_spacing,
        slice_spacings=slice_spacings,
    )


def load_dicomseg_mask_from_file(
    dicomseg_path: str,
    sop_uid_to_position: Dict[str, int],
    target_shape: Tuple[int, int, int],
) -> np.ndarray:
    """
    Load a DICOM-SEG mask from file path and map frames to the correct slice positions.

    Args:
        dicomseg_path: Path to DICOM-SEG file
        sop_uid_to_position: Mapping of SOP Instance UID to slice position
        target_shape: Target volume shape (H, W, D)

    Returns:
        3D numpy array of the mask (H, W, D)
    """
    ds = pydicom.dcmread(dicomseg_path)

    pixel_array = ds.pixel_array

    # Handle 2D case
    if len(pixel_array.shape) == 2:
        pixel_array = np.expand_dims(pixel_array, axis=0)

    # Create empty volume
    mask_volume = np.zeros(target_shape, dtype=np.uint8)

    # Map frames to correct positions using referenced SOP UIDs
    if hasattr(ds, "PerFrameFunctionalGroupsSequence"):
        for i, frame_group in enumerate(ds.PerFrameFunctionalGroupsSequence):
            try:
                ref_sop_uid = str(
                    frame_group.DerivationImageSequence[0]
                    .SourceImageSequence[0]
                    .ReferencedSOPInstanceUID
                )
                if ref_sop_uid in sop_uid_to_position:
                    slice_idx = sop_uid_to_position[ref_sop_uid]
                    mask_volume[:, :, slice_idx] = pixel_array[i, :, :]
            except (AttributeError, IndexError):
                continue
    else:
        # If no per-frame info, assume direct mapping
        num_frames = pixel_array.shape[0]
        for i in range(min(num_frames, target_shape[2])):
            mask_volume[:, :, i] = pixel_array[i, :, :]

    return mask_volume


def load_stacked_dicomseg_masks_from_file(
    dicomseg_path: str,
    sop_uid_to_position: Dict[str, int],
    target_shape: Tuple[int, int, int],
) -> Dict[str, np.ndarray]:
    """
    Load a stacked DICOM-SEG file with multiple segments and extract per-artery masks.

    Args:
        dicomseg_path: Path to stacked DICOM-SEG file
        sop_uid_to_position: Mapping of SOP Instance UID to slice position
        target_shape: Target volume shape (H, W, D)

    Returns:
        Dictionary mapping artery name to 3D numpy array mask (H, W, D)
    """
    ds = pydicom.dcmread(dicomseg_path)

    pixel_array = ds.pixel_array

    # Handle 2D case
    if len(pixel_array.shape) == 2:
        pixel_array = np.expand_dims(pixel_array, axis=0)

    # Build segment number -> artery name mapping from SegmentSequence
    segment_to_artery = {}
    if hasattr(ds, "SegmentSequence"):
        for seg in ds.SegmentSequence:
            seg_num = int(seg.SegmentNumber)
            seg_label = str(seg.SegmentLabel)
            # Use configurable mapping for segment labels
            if seg_label in DEFAULT_SEGMENT_LABEL_TO_ARTERY_MAP:
                segment_to_artery[seg_num] = DEFAULT_SEGMENT_LABEL_TO_ARTERY_MAP[
                    seg_label
                ]
            else:
                # Fallback: try uppercase without _mask suffix
                artery_name = seg_label.replace("_mask", "").upper()
                if artery_name in ARTERY_NAMES:
                    segment_to_artery[seg_num] = artery_name

    if not segment_to_artery:
        raise ValueError(
            f"Stacked DICOM-SEG {dicomseg_path} does not contain valid segment labels for calcium arteries"
        )

    # Initialize mask volumes for each artery
    artery_masks = {
        artery: np.zeros(target_shape, dtype=np.uint8)
        for artery in segment_to_artery.values()
    }

    # Map frames to correct positions using segment number and referenced SOP UIDs
    if hasattr(ds, "PerFrameFunctionalGroupsSequence"):
        for i, frame_group in enumerate(ds.PerFrameFunctionalGroupsSequence):
            try:
                # Get segment number for this frame
                seg_num = int(
                    frame_group.SegmentIdentificationSequence[0].ReferencedSegmentNumber
                )
                if seg_num not in segment_to_artery:
                    continue
                artery_name = segment_to_artery[seg_num]

                # Get referenced SOP UID to find slice position
                ref_sop_uid = str(
                    frame_group.DerivationImageSequence[0]
                    .SourceImageSequence[0]
                    .ReferencedSOPInstanceUID
                )
                if ref_sop_uid in sop_uid_to_position:
                    slice_idx = sop_uid_to_position[ref_sop_uid]
                    artery_masks[artery_name][:, :, slice_idx] = pixel_array[i, :, :]
            except (AttributeError, IndexError):
                continue

    return artery_masks


def is_stacked_dicomseg_file(dicomseg_path: str) -> bool:
    """
    Check if a DICOM-SEG file contains multiple segments (stacked format).

    Args:
        dicomseg_path: Path to DICOM-SEG file

    Returns:
        True if the DICOM-SEG contains multiple segments, False otherwise
    """
    ds = pydicom.dcmread(dicomseg_path)

    if hasattr(ds, "SegmentSequence"):
        return len(ds.SegmentSequence) > 1
    return False


def compute_calcium_report_dicomseg(
    dicom_dir: str,
    dicomseg_paths: Union[Dict[str, str], str],
) -> Dict:
    """
    Compute calcium scores from DICOM directory and DICOM-SEG mask file paths.

    This function handles two formats:
    1. Multiple individual binary mask files (dictionary of artery name -> path)
    2. A single stacked DICOM-SEG file path with multiple segments

    Args:
        dicom_dir: Path to directory containing DICOM files
        dicomseg_paths: Either:
                       - Dictionary mapping artery name to DICOM-SEG file path
                         e.g., {'LAD': '/path/to/LAD_mask.dcm', ...}
                       - String path to a stacked DICOM-SEG file
                         e.g., '/path/to/calcium_mask_stacked.dcm'

    Returns:
        Calcium report dictionary with per-artery and total scores
    """
    import os

    # Load DICOM series (H, W, D)
    ct_volume, pixel_spacing, slice_spacings, sop_uid_to_position = (
        load_dicom_series_from_dir(dicom_dir)
    )

    artery_masks = {}

    # Handle stacked DICOM-SEG file (single path string)
    if isinstance(dicomseg_paths, str):
        if not os.path.exists(dicomseg_paths):
            raise FileNotFoundError(
                f"Stacked DICOM-SEG file not found: {dicomseg_paths}"
            )

        artery_masks = load_stacked_dicomseg_masks_from_file(
            dicomseg_paths,
            sop_uid_to_position,
            ct_volume.shape,
        )
        logger.info(f"Loaded arteries from stacked mask: {list(artery_masks.keys())}")
    else:
        # Handle individual mask files (dictionary)
        for artery_name, dicomseg_path in dicomseg_paths.items():
            if not os.path.exists(dicomseg_path):
                continue

            # Check if this file is actually a stacked DICOM-SEG
            if is_stacked_dicomseg_file(dicomseg_path):
                stacked_masks = load_stacked_dicomseg_masks_from_file(
                    dicomseg_path,
                    sop_uid_to_position,
                    ct_volume.shape,
                )
                artery_masks.update(stacked_masks)
                logger.info(
                    f"Loaded arteries from stacked mask: {list(stacked_masks.keys())}"
                )
            else:
                mask_volume = load_dicomseg_mask_from_file(
                    dicomseg_path,
                    sop_uid_to_position,
                    ct_volume.shape,
                )
                artery_masks[artery_name] = mask_volume

    # Compute report
    return compute_calcium_report(
        ct_volume=ct_volume,
        artery_masks=artery_masks,
        pixel_spacing=pixel_spacing,
        slice_spacings=slice_spacings,
    )
