"""Verify repo-local numeric consistency against medclarity-metrics outputs.

Truth sources:
  - Output/acceptance_summary.csv (primary endpoint point estimates + CIs)
  - medclarity_metrics.sample_size.justification_summary() (sample sizes)
  - medclarity_metrics.acceptance threshold tables (acceptance criteria)

Checked targets:
  - Output/cac/md/cac_report.md
  - Output/eat/md/eat_report.md
  - reference-original-md/... Clinical Investigation Plan markdown
  - Word-doc generator scripts in medclarity_metrics/
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from medclarity_metrics.acceptance import POINT_THRESHOLDS, THRESHOLDS, criterion_text
from medclarity_metrics.sample_size import justification_summary

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "Output"
CAC_REPORT = OUT / "cac/md/cac_report.md"
EAT_REPORT = OUT / "eat/md/eat_report.md"
CIP_MD = (
    ROOT
    / "reference-original-md"
    / "FM-PR-73000-042 rev00 Clinical Investigation Plan_May 26 Version 5_clean-docx.md"
)
CIP_GENERATOR = ROOT / "medclarity_metrics/make_tracked_changes.py"
WI_GENERATOR = ROOT / "medclarity_metrics/make_wi_tracked_changes.py"


def _read(path: Path) -> str:
    return path.read_text()


def main() -> int:
    acc = pd.read_csv(OUT / "acceptance_summary.csv").set_index("endpoint")
    cac_report = _read(CAC_REPORT)
    eat_report = _read(EAT_REPORT)
    cip_md = _read(CIP_MD)
    cip_generator = _read(CIP_GENERATOR)
    wi_generator = _read(WI_GENERATOR)
    summary = justification_summary()

    checks: list[tuple[str, str, bool]] = []

    def check(label: str, needle: str, doc: str) -> None:
        checks.append((label, needle, needle in doc))

    def check_absent(label: str, needle: str, doc: str) -> None:
        checks.append((label, f"absent: {needle}", needle not in doc))

    # Acceptance thresholds are locked to the CIP gates.
    assert THRESHOLDS == {
        "CAC segmentation DICE": 0.80,
        "CAC vessel-label Kappa": 0.75,
        "Total Agatston ICC": 0.90,
        "EAT segmentation DICE": 0.80,
        "EAT volume ICC": 0.90,
    }
    assert POINT_THRESHOLDS == {
        "CAC segmentation DICE": 0.85,
        "CAC vessel-label Kappa": 0.80,
        "Total Agatston ICC": 0.95,
        "EAT segmentation DICE": 0.85,
        "EAT volume ICC": 0.95,
    }

    endpoint_report = {
        "CAC segmentation DICE": cac_report,
        "CAC vessel-label Kappa": cac_report,
        "Total Agatston ICC": cac_report,
        "EAT segmentation DICE": eat_report,
        "EAT volume ICC": eat_report,
    }
    for endpoint, doc in endpoint_report.items():
        row = acc.loc[endpoint]
        tag = "PASS" if bool(row["passed"]) else "FAIL"
        expected = (
            f"| {endpoint} | {row['point']:.4f} | "
            f"[{row['lo']:.4f}, {row['hi']:.4f}] | "
            f"{criterion_text(endpoint)} | **{tag}** |"
        )
        check(f"Report primary endpoint row: {endpoint}", expected, doc)

    for row in summary["per_endpoint"]:
        needle = f"| {row['endpoint']} | {row['n']} |"
        check(f"CAC report sample size: {row['endpoint']}", needle, cac_report)
        check(f"EAT report sample size: {row['endpoint']}", needle, eat_report)
    check(
        "CAC report total study sample size 380",
        "CIP total study sample-size requirement with buffer: 380.",
        cac_report,
    )
    check(
        "EAT report total study sample size 380",
        "CIP total study sample-size requirement with buffer: 380.",
        eat_report,
    )

    # The reference Word markdown must carry the current report-derived numbers.
    for label, needle in {
        "Reference markdown CAC DICE point": "0.8927 (95% CI: 0.8374, 0.9481",
        "Reference markdown EAT DICE values": (
            "0.8928 (95% CI [0.8882, 0.8974]; SD across cases = 0.0267"
        ),
        "Reference markdown EAT DICE denominator": "/ 0.04²",
        "Reference markdown EAT DICE n": "n ≈ 5 cases",
        "Reference markdown EAT volume ICC": (
            "ICC(2,1) = 0.9826, two-sided 95% CI [0.98, 0.99]"
        ),
    }.items():
        check(label, needle, cip_md)
    for stale in ["0.8919", "0.8873", "0.8964", "0.0264", "0.9818", "n ≈ 20"]:
        check_absent(f"Reference markdown stale value removed: {stale}", stale, cip_md)

    # Generator scripts should emit the same current numbers and QC wording.
    for label, needle in {
        "CIP generator CAC DICE point": "0.8927",
        "CIP generator EAT DICE values": "0.8928",
        "CIP generator EAT DICE CI lo": "0.8882",
        "CIP generator EAT DICE CI hi": "0.8974",
        "CIP generator EAT DICE SD": "0.0267",
        "CIP generator EAT volume ICC": "0.9826",
    }.items():
        check(label, needle, cip_generator)
    for stale in ["0.8919", "0.8873", "0.8964", "0.0264", "0.9818"]:
        check_absent(f"CIP generator stale value removed: {stale}", stale, cip_generator)

    for label, needle in {
        "WI generator test count": "56 / 56 passing",
        "WI generator CAC DICE gate": "CAC DICE mean > 0.85 and LB > 0.80",
        "WI generator kappa gate": "Kappa point > 0.80 and LB > 0.75",
        "WI generator EAT DICE n": "EAT DICE n = 5",
        "WI generator EAT zoom hard failure": "hard QC failure",
    }.items():
        check(label, needle, wi_generator)

    fails = [(label, needle) for label, needle, ok in checks if not ok]
    print(f"Checked {len(checks)} repo-local numeric claims.")
    if not fails:
        print("All repo-local claims match medclarity-metrics outputs.")
        return 0

    print(f"FAILURES: {len(fails)}")
    for label, needle in fails:
        print(f"  - {label}: {needle!r}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
