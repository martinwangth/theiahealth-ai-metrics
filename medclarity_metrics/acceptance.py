"""Primary-endpoint acceptance evaluation against the CIP Pass/Fail criteria.

Given the computed (point, lo, hi) tuples for each primary endpoint, this
module returns a PASS / FAIL flag plus the worked comparison so the auditor
can read the claim straight from the CIR.

Acceptance criteria (CIP §5.3 Endpoints / §6.6 Pass-Fail):

  CAC segmentation DICE  : mean > 0.85 AND lower 95% CI bound > 0.80
  CAC vessel-label Kappa : kappa > 0.80 AND lower 95% CI bound > 0.75
  Total Agatston ICC     : ICC > 0.95 AND lower 95% CI bound > 0.90
  EAT segmentation DICE  : mean > 0.85 AND lower 95% CI bound > 0.80
  EAT volume ICC         : ICC > 0.95 AND lower 95% CI bound > 0.90

Every primary endpoint uses a point-estimate gate plus a lower-95%-CI gate.
All comparisons are strict ``>`` ("greater than", per the CIP wording).

All inputs are on the [0, 1] scale (NOT 0-100 percentages).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path

import pandas as pd

# Lower-bound (95% CI) thresholds. Every primary endpoint has one.
THRESHOLDS = {
    "CAC segmentation DICE": 0.80,
    "CAC vessel-label Kappa": 0.75,
    "Total Agatston ICC": 0.90,
    "EAT segmentation DICE": 0.80,
    "EAT volume ICC": 0.90,
}

# Point-estimate thresholds. An endpoint passes only if BOTH its point estimate
# exceeds this value AND its lower 95% CI bound exceeds THRESHOLDS[endpoint].
POINT_THRESHOLDS = {
    "CAC segmentation DICE": 0.85,
    "CAC vessel-label Kappa": 0.80,
    "Total Agatston ICC": 0.95,
    "EAT segmentation DICE": 0.85,
    "EAT volume ICC": 0.95,
}


@dataclass(frozen=True)
class EndpointResult:
    endpoint: str
    point: float
    lo: float
    hi: float
    point_threshold: float        # point-estimate gate
    lb_threshold: float           # lower-95%-CI gate
    passed: bool
    rationale: str


def _gt(value: float, threshold: float) -> bool:
    """Strict, NaN-safe ``value > threshold`` (NaN or None -> False)."""
    return (value is not None) and (value == value) and (value > threshold)


def _point_label(endpoint: str) -> str:
    if "DICE" in endpoint:
        return "mean"
    if "Kappa" in endpoint:
        return "kappa"
    if "ICC" in endpoint:
        return "ICC"
    return "point"


def criterion_text(endpoint: str) -> str:
    """Human-readable acceptance rule for an endpoint (for tables / reports)."""
    lb = THRESHOLDS[endpoint]
    point = POINT_THRESHOLDS[endpoint]
    label = _point_label(endpoint)
    return f"{label} > {point:.2f} AND LB > {lb:.2f}"


def _evaluate(endpoint: str, point: float, lo: float, hi: float) -> EndpointResult:
    lb_thr = THRESHOLDS[endpoint]
    point_thr = POINT_THRESHOLDS[endpoint]

    parts = []
    label = _point_label(endpoint)
    point_ok = _gt(point, point_thr)
    parts.append(f"{label} = {point:.4f} {'>' if point_ok else '<='} {point_thr:.2f}")
    lb_ok = _gt(lo, lb_thr)
    parts.append(f"lower 95% CI = {lo:.4f} {'>' if lb_ok else '<='} {lb_thr:.2f}")

    return EndpointResult(
        endpoint=endpoint, point=point, lo=lo, hi=hi,
        point_threshold=point_thr, lb_threshold=lb_thr,
        passed=bool(point_ok and lb_ok), rationale=" AND ".join(parts),
    )


def evaluate_all(cac_dice: tuple[float, float, float],
                 cac_kappa: tuple[float, float, float],
                 agatston_icc: tuple[float, float, float],
                 eat_dice: tuple[float, float, float],
                 eat_icc: tuple[float, float, float]) -> list[EndpointResult]:
    """Convenience: take five (point, lo, hi) tuples and return one row each."""
    inputs = {
        "CAC segmentation DICE": cac_dice,
        "CAC vessel-label Kappa": cac_kappa,
        "Total Agatston ICC": agatston_icc,
        "EAT segmentation DICE": eat_dice,
        "EAT volume ICC": eat_icc,
    }
    return [_evaluate(ep, *vals) for ep, vals in inputs.items()]


def markdown_table(endpoints: dict) -> list[str]:
    """Markdown lines for a primary-endpoint table: point, 95% CI, acceptance.

    ``endpoints`` maps endpoint name -> (point, lo, hi) on the [0, 1] scale (the
    dict returned by the pipelines' ``primary_endpoint_tuples``). Names listed in
    ``THRESHOLDS`` get the CIP acceptance verdict (point estimate plus
    lower-95%-CI gate); other keys are shown as secondary metrics without a
    threshold.
    """
    lines = ["| Endpoint | Point | 95% CI | Acceptance | Result |",
             "| --- | --- | --- | --- | --- |"]
    for name, vals in endpoints.items():
        pt, lo, hi = (float(v) for v in vals)
        ci = f"[{lo:.4f}, {hi:.4f}]" if lo == lo and hi == hi else "—"
        if name not in THRESHOLDS:
            lines.append(f"| {name} (secondary) | {pt:.4f} | {ci} | — | — |")
            continue
        lb_thr = THRESHOLDS[name]
        point_thr = POINT_THRESHOLDS[name]
        passed = _gt(pt, point_thr) and _gt(lo, lb_thr)
        tag = "PASS" if passed else "FAIL"
        lines.append(f"| {name} | {pt:.4f} | {ci} | {criterion_text(name)} | **{tag}** |")
    return lines


def to_dataframe(results: list[EndpointResult]) -> pd.DataFrame:
    return pd.DataFrame([asdict(r) for r in results])


def write_acceptance_csv(out_dir: Path, results: list[EndpointResult]) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / "acceptance_summary.csv"
    to_dataframe(results).to_csv(p, index=False)
    return p


def study_passed(results: list[EndpointResult]) -> bool:
    """Per CIP P224 the study passes only if all primary endpoints pass."""
    return all(r.passed for r in results)
