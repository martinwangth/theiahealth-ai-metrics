"""Map DICOM series/instances, write a per-modality JSON, then rename in place.

For every ``Data/<modality>/image_dcm/PD***/<series>/*.dcm``:
  * read the actual DICOM headers (SeriesInstanceUID / SOPInstanceUID /
    NumberOfFrames) as the source of truth -- the existing file/folder names
    are NOT trusted.
  * build ``mapping_<modality>.json`` keyed by SeriesInstanceUID.
  * rename each instance file to ``<SOPInstanceUID>.dcm`` and each series
    folder to ``<SeriesInstanceUID>`` (the PD folder is kept as the parent).
  * rename ``Data/<modality>/gt_nii/PD***.nii.gz`` to ``<SeriesInstanceUID>.nii.gz``
    using the largest series for that PD.

Run:  uv run python map_dcm.py
"""

from __future__ import annotations

import json
from pathlib import Path

import pydicom
from pydicom.tag import Tag
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "Data"
MODALITIES = ("eat", "cac")

# Only pull the tags we need -> fast header-only reads.
T_SERIES = Tag(0x0020, 0x000E)  # SeriesInstanceUID
T_SOP = Tag(0x0008, 0x0018)     # SOPInstanceUID
T_NFRAMES = Tag(0x0028, 0x0008)  # NumberOfFrames
SPECIFIC_TAGS = [T_SERIES, T_SOP, T_NFRAMES]


def read_uids(path: Path) -> tuple[str, str, int | None]:
    ds = pydicom.dcmread(
        str(path), stop_before_pixels=True, specific_tags=SPECIFIC_TAGS, force=True
    )
    series = str(ds.get("SeriesInstanceUID", "") or "")
    sop = str(ds.get("SOPInstanceUID", "") or "")
    nf = ds.get("NumberOfFrames", None)
    nf = int(nf) if nf is not None else None
    return series, sop, nf


def build_mapping(modality: str) -> tuple[dict, list[str]]:
    """Read every dcm under the modality and return (mapping, warnings)."""
    dcm_root = DATA / modality / "image_dcm"
    mapping: dict[str, dict] = {}
    warnings: list[str] = []

    pd_dirs = sorted(p for p in dcm_root.iterdir() if p.is_dir() and p.name.startswith("PD"))
    all_files = [(pd, sd, f)
                 for pd in pd_dirs
                 for sd in sorted(d for d in pd.iterdir() if d.is_dir())
                 for f in sorted(sd.glob("*.dcm"))]

    # group instances by (pd, series_dir, actual SeriesInstanceUID)
    groups: dict[tuple[str, str, str], list[tuple[Path, str, int | None]]] = {}
    for pd, sd, f in tqdm(all_files, desc=f"[{modality}] reading dcm", unit="file"):
        series_uid, sop, nf = read_uids(f)
        if not series_uid or not sop:
            warnings.append(f"missing UID in {f.relative_to(ROOT)} (series={series_uid!r} sop={sop!r})")
            continue
        groups.setdefault((pd.name, str(sd), series_uid), []).append((f, sop, nf))

    for (pd_name, sd_str, series_uid), items in groups.items():
        if series_uid in mapping:
            warnings.append(
                f"duplicate series uid {series_uid} (PD {pd_name} and {mapping[series_uid]['pd']})"
            )
        instance_uids = sorted(sop for _, sop, _ in items)
        nframes_tags = {nf for _, _, nf in items if nf is not None}
        mapping[series_uid] = {
            "pd": pd_name,
            "modality": modality,
            "num_frames": len(items),
            "number_of_frames_tag": (sorted(nframes_tags)[0] if len(nframes_tags) == 1
                                     else (sorted(nframes_tags) if nframes_tags else None)),
            "instance_uids": instance_uids,
            "orig_series_dirname": Path(sd_str).name,
            "rel_path": f"Data/{modality}/image_dcm/{pd_name}/{series_uid}",
        }

    # warn when one series folder held >1 distinct series uid
    by_dir: dict[str, set[str]] = {}
    for (_, sd_str, series_uid) in groups:
        by_dir.setdefault(sd_str, set()).add(series_uid)
    for sd_str, uids in by_dir.items():
        if len(uids) > 1:
            warnings.append(f"folder {Path(sd_str).relative_to(ROOT)} holds {len(uids)} series uids")

    return mapping, warnings


def rename_dcm(modality: str, mapping: dict) -> None:
    """Rename instance files -> <sop>.dcm and series folders -> <series_uid>."""
    dcm_root = DATA / modality / "image_dcm"
    for series_uid, entry in tqdm(mapping.items(), desc=f"[{modality}] renaming", unit="series"):
        pd_dir = dcm_root / entry["pd"]
        src_dir = pd_dir / entry["orig_series_dirname"]
        if not src_dir.is_dir():
            # already renamed to series_uid on a previous run
            src_dir = pd_dir / series_uid
            if not src_dir.is_dir():
                continue

        # Phase 1: read each remaining dcm, two-phase rename to <sop>.dcm
        files = sorted(src_dir.glob("*.dcm"))
        # tmp pass to avoid clobbering
        tmp = []
        for i, f in enumerate(files):
            _, sop, _ = read_uids(f)
            t = f.with_name(f".tmp_{i}.dcm")
            f.rename(t)
            tmp.append((t, sop))
        for t, sop in tmp:
            t.rename(t.with_name(f"{sop}.dcm"))

        # Phase 2: rename the series folder
        dst_dir = pd_dir / series_uid
        if src_dir != dst_dir:
            src_dir.rename(dst_dir)


def rename_gt_nii(modality: str, mapping: dict) -> list[str]:
    """Rename Data/<modality>/gt_nii/PD***.nii.gz -> <series_uid>.nii.gz (largest series)."""
    warnings: list[str] = []
    # PD -> series_uid with the most frames
    pd_to_series: dict[str, str] = {}
    for series_uid, e in mapping.items():
        cur = pd_to_series.get(e["pd"])
        if cur is None or e["num_frames"] > mapping[cur]["num_frames"]:
            pd_to_series[e["pd"]] = series_uid

    nii_dir = DATA / modality / "gt_nii"
    for f in sorted(nii_dir.glob("PD*.nii.gz")):
        pd = f.name.split(".")[0]
        series_uid = pd_to_series.get(pd)
        if series_uid is None:
            warnings.append(f"no dcm series for {f.relative_to(ROOT)}")
            continue
        dst = nii_dir / f"{series_uid}.nii.gz"
        if f != dst:
            f.rename(dst)
    return warnings


def main() -> None:
    for modality in MODALITIES:
        print(f"\n===== {modality.upper()} =====")
        mapping, warns = build_mapping(modality)
        out = ROOT / f"mapping_{modality}.json"
        out.write_text(json.dumps(mapping, indent=2, sort_keys=True))
        print(f"wrote {out.name}: {len(mapping)} series, "
              f"{sum(e['num_frames'] for e in mapping.values())} instances")
        for w in warns:
            print(f"  WARN: {w}")

        rename_dcm(modality, mapping)
        nwarns = rename_gt_nii(modality, mapping)
        for w in nwarns:
            print(f"  WARN: {w}")
    print("\nDone.")


if __name__ == "__main__":
    main()
