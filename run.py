#!/usr/bin/env python3
from __future__ import annotations
import argparse
import json
import logging
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

# ============================================================
# PROJECT ROOT
# ============================================================

ROOT = Path(__file__).resolve().parent

# ============================================================
# IMPORT PREPROCESSING PIPELINE
# ============================================================

from data_preparation.map_caseid_to_seriesuid import run as map_caseids
from data_preparation.transfert_medclarity_to_dataraw import run as transfer_medclarity
from data_preparation.majority_vote import run as majority_vote
from data_preparation.update_metainfos import run as update_metainfos
from data_preparation.transfert_and_convert_dcmseg import run as convert_dcmseg

# ============================================================
# CONFIG
# ============================================================

IMAGE_DCM_SUBDIR = "image_dcm"
GT_SUBDIRS = ("gt_nrrd", "gt_nii")
PRED_SUBDIRS = ("pred_dcmseg", "pred_niigz")

GT_SUBDIR_ALIASES = {"nrrd_gt": "gt_nrrd", "nii_gt": "gt_nii"}
PRED_SUBDIR_ALIASES = {"predictions": "pred_dcmseg"}
IMAGE_DCM_ALIASES = ("dcm",)

logging.getLogger("medclarity_metrics.agaston").setLevel(logging.ERROR)


# ============================================================
# PREPROCESSING PIPELINE WRAPPER
# ============================================================


def run_preprocessing(args):
    # ------------------------------------------------------------
    # Define root directories for raw input and processed output
    # ------------------------------------------------------------
    data_raw_root = args.data_root / "Data-raw"
    # data_root = ROOT / "Data"
    data_root = args.data_root / "Data"

    print("\n" + "=" * 70)
    print("RUNNING PREPROCESSING PIPELINE")
    print("=" * 70)

    # ------------------------------------------------------------
    # Step 1: Normalize / map caseIDs to SeriesUID
    # ------------------------------------------------------------
    #
    # map_caseids(data_raw_root)

    # ------------------------------------------------------------
    # Step 2: Transfer MedClarity exports into unified dataset
    # (copies / reorganizes raw reader outputs into Data-raw, matching caseid with seriesUID)
    # ------------------------------------------------------------
    # transfer_medclarity(
    #     reader_dir=data_raw_root,
    #     medclarity_dir=args.medclarity_dir,
    # )

    # ------------------------------------------------------------
    # Step 3: Convert DICOM-SEG predictions into NIfTI format
    # This generates:
    #   Data/eat/pred_dcmseg/*.nii.gz
    #   Data/cac/pred_dcmseg/*.nii.gz
    # ------------------------------------------------------------
    #convert_dcmseg(
    #    data_raw_root=data_raw_root,
    #    out_root=data_root,
    #    validate=False,
    #)

    # ------------------------------------------------------------
    # Step 4: Perform majority vote fusion of reader annotations
    # Produces consolidated ground-truth NIfTI masks in Data/
    # ------------------------------------------------------------
    majority_vote(
        data_raw_root=data_raw_root,
        out_root=data_root,
    )

    # ------------------------------------------------------------
    # Step 5: Update metadata tables (case-level info)

    # ------------------------------------------------------------
    update_metainfos(
        data_root=data_root,
        data_raw_root=data_raw_root,
    )

    print("=" * 70)
    print("PREPROCESSING COMPLETE")
    print("=" * 70)
    quit()


# ============================================================
# (YOUR EXISTING FUNCTIONS BELOW - unchanged)
# ============================================================


def _git_rev(repo_root: Path) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return out.decode().strip() or None
    except Exception:
        return None


def _write_run_manifest(
    out_root: Path, data_root: Path, pipelines: list[str], configs: dict[str, dict]
) -> None:
    out_root.mkdir(parents=True, exist_ok=True)

    try:
        import pingouin, scipy, sklearn, numpy, pandas  # noqa

        versions = {
            "python": platform.python_version(),
            "numpy": numpy.__version__,
            "pandas": pandas.__version__,
            "scipy": scipy.__version__,
            "scikit-learn": sklearn.__version__,
            "pingouin": pingouin.__version__,
        }
    except Exception:
        versions = {"python": platform.python_version()}

    manifest = {
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_rev": _git_rev(ROOT),
        "data_root": str(data_root),
        "out_root": str(out_root),
        "pipelines": pipelines,
        "versions": versions,
    }

    (out_root / "run_manifest.json").write_text(json.dumps(manifest, indent=2))


# ============================================================
# ARGPARSE
# ============================================================


def main():
    ap = argparse.ArgumentParser(description="HSA CAC/EAT evaluation metrics.")

    ap.add_argument("pipeline", nargs="?", choices=["cac", "eat", "all"], default="all")

    ap.add_argument("--data-root", type=Path, default=ROOT / "Data")
    ap.add_argument("--out-root", type=Path, default=ROOT / "Output")

    ap.add_argument("--gt-subdir")
    ap.add_argument("--pred-subdir")

    ap.add_argument("--gt-dir", type=Path)
    ap.add_argument("--pred-dir", type=Path)
    ap.add_argument("--dcm-root", type=Path)
    ap.add_argument("--info-csv", type=Path)
    ap.add_argument("--out-dir", type=Path)

    # ========================================================
    # PREPROCESSING ARGS
    # ========================================================

    ap.add_argument("--prepare-data", action="store_true")
    ap.add_argument("--reader-dir", type=Path)
    ap.add_argument("--medclarity-dir", type=Path)

    args = ap.parse_args()
    print("Parsed arguments:")
    for key, value in vars(args).items():
        print(f"{key}: {value}")

    # ========================================================
    # RUN PREPROCESSING IF REQUESTED
    # ========================================================

    if args.prepare_data:
        # if args.reader_dir is None:
        #    ap.error("--reader-dir is required with --prepare-data")

        # if args.medclarity_dir is None:
        #     ap.error("--medclarity-dir is required with --prepare-data")

        run_preprocessing(args)

    # ========================================================
    # METRICS PIPELINE
    # ========================================================

    pipelines = ["cac", "eat"] if args.pipeline == "all" else [args.pipeline]

    overrides = {
        k: getattr(args, k)
        for k in ("gt_dir", "pred_dir", "dcm_root", "info_csv", "out_dir")
    }

    if args.pipeline == "all" and any(v is not None for v in overrides.values()):
        ap.error("per-pipeline overrides require single pipeline")

    args.out_root.mkdir(parents=True, exist_ok=True)

    resolved_defaults = {}
    for m in pipelines:
        resolved_defaults[m] = {
            "gt_dir": args.data_root / "Data" / m / "gt_nii",
            "pred_dir": args.data_root / "Data" / m / "pred_niigz",
            "dcm_root": args.data_root /"Data"  / m / "image_dcm",
            "info_csv": args.data_root/ "Data" / m / "meta.csv",
            "out_dir": args.out_root / m,
        }

    _write_run_manifest(args.out_root, args.data_root, pipelines, resolved_defaults)
    
    collected = {}

    for m in pipelines:
        cfg = resolved_defaults[m]
        cfg.update({k: v for k, v in overrides.items() if v is not None})

        print("=" * 70)
        print(f"Running {m.upper()}")
       
       
        if m == "cac":
            from medclarity_metrics.cac import run_cac
            print('meta_csv path',cfg["info_csv"])

            ep = run_cac(
                cfg["gt_dir"],
                cfg["pred_dir"],
                cfg["dcm_root"],
                cfg["info_csv"],
                cfg["out_dir"],
            )
        else:
            from medclarity_metrics.eat import run_eat

            ep = run_eat(
                cfg["gt_dir"],
                cfg["pred_dir"],
                cfg["info_csv"],
                cfg["out_dir"],
                dcm_root=cfg["dcm_root"],
            )

        if ep:
            collected.update(ep)

    print("=" * 70)
    print("Done.")


if __name__ == "__main__":
    main()
