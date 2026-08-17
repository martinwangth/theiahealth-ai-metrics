"""Loading of meta.csv and the series-UID <-> PD link.

The NIfTI masks and DICOM folders are named by SeriesInstanceUID, while the
metadata CSV is keyed by PD id (the ``ID`` column). meta.csv carries a
``SeriesUID`` column so rows join to the masks on the series UID and the PD id
stays available as a readable label. meta.csv is therefore self-sufficient --
``mapping.json`` is auxiliary (an artifact of map_dcm.py) and not required here.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import strata


def load_meta(info_csv: Path) -> pd.DataFrame:
    """Read meta.csv -> demographics + a ``case_id`` keyed by SeriesInstanceUID.

    Adds the stratification group columns; leaves the raw GT_*/PRED_* score
    columns untouched (the CAC pipeline recomputes Agatston from the masks; the
    EAT pipeline uses the CSV GT_TOTAL only as a CAC-DRS stratifying covariate).
    """
    df = pd.read_csv(info_csv, encoding="utf-8-sig")
    df.columns = [c.strip() for c in df.columns]
    df["pd_id"] = df["ID"].astype(str).str.strip()

    if "SeriesUID" not in df.columns or df["SeriesUID"].isna().all():
        raise ValueError(
            f"{info_csv} has no usable 'SeriesUID' column; it is required to join "
            f"metadata to the series-UID-named masks. Run map_dcm.py to add it.")
    df["case_id"] = df["SeriesUID"].astype(str).str.strip()
    if not df["case_id"].is_unique:
        dupes = df.loc[df["case_id"].duplicated(), "case_id"].unique().tolist()
        raise ValueError(
            f"{info_csv} has duplicate SeriesUID rows; each row must map to a "
            f"unique series. Offending values: {dupes}")

    df["age_group"] = df["Age"].map(strata.age_group)
    df["race_group"] = df["Race"].map(strata.normalize_race)
    df["sex_group"] = strata.clean_cat(df["Sex"])
    df["scanner_group"] = strata.clean_cat(
        df.get("Scanner", pd.Series(index=df.index, dtype=object)))
    df["center_group"] = strata.clean_cat(
        df.get("Center", pd.Series(index=df.index, dtype=object)))
    return df


def series_to_pd_from_meta(meta: pd.DataFrame) -> dict:
    """series_uid -> PD id, taken straight from meta.csv (case_id -> pd_id)."""
    return dict(zip(meta["case_id"], meta["pd_id"]))
