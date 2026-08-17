"""Pre-specified sample-size calculations for the MedClarity HSA submission.

These are the formulas frozen in `FM-PR-73000-042 rev00 Clinical Investigation
Plan_May 26 Version 2` (Section 6.3, Tables T15–T19). Each function returns the
minimum sample size to power the corresponding primary endpoint at the CIP
assumptions; calling :func:`justification_table` reproduces the values quoted
in CIP paragraphs P180, P188, P198, P208, P219 (335, 280, 83, 5, 83 cases).

This module is intentionally pure (no I/O) so the analyst can import it into a
notebook or a CI test that asserts the CIP numbers have not silently drifted.

References
----------
DICE / EAT-DICE   : one-sample t-test, two-sided (CIP P176–P181, P204–P209).
Kappa             : Donner & Eliasziw (1992) chi-square goodness-of-fit
                    framework, two-rater, K categories with declared
                    prevalences (CIP P185–P188). Cantor (1996) Wald variance
                    is preserved as ``method="cantor"`` for conservative
                    cross-checks.
ICC (Agatston/EAT): Walter, Eliasziw & Donner (1998) Fisher-z hypothesis
                    test for intraclass correlation (CIP P192–P199,
                    P213–P219).

Constants ``Z_ALPHA_ONE_SIDED_05`` and ``Z_BETA_90`` are exposed so that the
test for "the CIP value reproduces" can pin both the formula and the inputs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy import optimize, stats

# Pre-specified critical values used across all five primary endpoints.
ALPHA = 0.05
POWER = 0.90
Z_ALPHA_ONE_SIDED_05 = stats.norm.ppf(1 - ALPHA)         # 1.6449
Z_ALPHA_TWO_SIDED_05 = stats.norm.ppf(1 - ALPHA / 2)     # 1.9600
Z_BETA_90 = stats.norm.ppf(POWER)                        # 1.2816
CIP_TOTAL_STUDY_SAMPLE_SIZE = 380


# --------------------------------------------------------------------------- #
# Result container
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SampleSizeResult:
    endpoint: str
    n: int
    n_with_buffer_10pct: int
    formula: str
    assumptions: dict


def _ceil_int(x: float) -> int:
    return int(math.ceil(x))


# --------------------------------------------------------------------------- #
# DICE; one-sample t-test (CIP P176; identical formula for CAC and EAT DICE)
# --------------------------------------------------------------------------- #
def sample_size_dice(known_dice: float, min_acceptable: float, sd: float,
                     alpha: float = ALPHA, power: float = POWER,
                     one_sided: bool = True) -> int:
    """One-sample t-test sample size to demonstrate non-inferiority of DICE.

    CIP formula (P177):
        n = [(z_alpha + z_beta)^2 * sigma^2] / delta^2

    Parameters
    ----------
    known_dice : float
        Observed DICE in analytical validation (mu_1).
    min_acceptable : float
        Pre-specified non-inferiority threshold (mu_0).
    sd : float
        Pre-specified standard deviation of per-case DICE.
    one_sided : bool, default True
        The CIP uses a one-sided test (P181, P209).

    Returns
    -------
    int
        Minimum required sample size, rounded up.
    """
    delta = known_dice - min_acceptable
    if delta <= 0:
        raise ValueError("known_dice must exceed min_acceptable for non-inferiority")
    z_a = stats.norm.ppf(1 - alpha) if one_sided else stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    n = ((z_a + z_b) ** 2) * (sd ** 2) / (delta ** 2)
    return _ceil_int(n)


# --------------------------------------------------------------------------- #
# Kappa; Donner & Eliasziw (1992) chi-square goodness-of-fit framework
# (CIP P185–P188). Cantor (1996) Wald variance preserved as method="cantor"
# for conservative cross-checks.
# --------------------------------------------------------------------------- #
def _donner_eliasziw_lambda(alpha: float, power: float, df: int = 1) -> float:
    """Solve for the chi-square non-centrality parameter λ* such that
    Pr[χ²_df(λ*) > χ²_{df, 1-α}] = power.

    For df = 1 this collapses to (z_{1-α/2} + z_{1-β})²; for other df no
    closed form exists and we use Brent's method on the survival function of
    the non-central chi-square distribution.
    """
    crit = stats.chi2.ppf(1 - alpha, df)
    f = lambda nc: stats.ncx2.sf(crit, df, nc) - power
    return optimize.brentq(f, 0.0, 1000.0)


def sample_size_kappa(expected_kappa: float, min_acceptable: float,
                      prevalences: tuple[float, ...] | list[float],
                      raters: int = 2,
                      alpha: float = ALPHA, power: float = POWER,
                      one_sided: bool = True,
                      method: str = "donner_eliasziw") -> int:
    """Sample size for a multinomial Cohen-style kappa under fixed prevalences.

    Three frameworks are exposed via ``method``:

    * ``"donner_eliasziw"`` (default); Donner & Eliasziw (1992) chi-square
      goodness-of-fit framework on the (K+1)-cell multinomial of agreement
      profiles. Reproduces the CIP §6.3 P186/P187 / P188 n = 280 for the
      vessel-label scenario exactly. The ``one_sided`` parameter is
      intentionally ignored under this framework (the chi-square test uses a
      one-tailed χ² critical value at 1-α, equivalent to a two-tailed Wald
      z-test).
    * ``"cantor"``; Cantor (1996) / Flack-Afifi-Lachenbruch-Schouten (1988)
      multinomial-kappa Wald variance. Preserved as a conservative
      cross-check; gives n = 363 for the CIP vessel-label scenario.
    * ``"cohen"``; Cohen / Fleiss large-sample SE using only P_o and P_e at
      the alternative; matches the kappa power table in PASS for some kappa
      software builds.

    Parameters
    ----------
    expected_kappa : float
        Hypothesised true kappa (kappa_1).
    min_acceptable : float
        Pre-specified non-inferiority threshold (kappa_0).
    prevalences : iterable of float
        Category proportions p_i, summing to 1.
    raters : int, default 2
        Number of raters R.
    method : {"donner_eliasziw", "cantor", "cohen"}
        Sample-size framework to use.
    """
    p = list(prevalences)
    if abs(sum(p) - 1.0) > 1e-6:
        raise ValueError(f"prevalences must sum to 1; got {sum(p)}")
    if raters < 2:
        raise ValueError("kappa requires >= 2 raters")
    k1 = expected_kappa
    k0 = min_acceptable
    if k1 <= k0:
        raise ValueError("expected_kappa must exceed min_acceptable")

    if method == "donner_eliasziw":
        # Donner & Eliasziw (1992): chi-square goodness-of-fit on the
        # (K+1)-cell multinomial of agreement profiles. Cell probabilities
        # under kappa are P_i(k) = p_i^2 + k*p_i*(1-p_i) for i=1..K and
        # P_0(k) = 1 - sum_i P_i(k) (residual disagreement).
        P_i_k0 = [pi * pi + k0 * pi * (1 - pi) for pi in p]
        P_i_k1 = [pi * pi + k1 * pi * (1 - pi) for pi in p]
        cells_k0 = [1.0 - sum(P_i_k0), *P_i_k0]
        cells_k1 = [1.0 - sum(P_i_k1), *P_i_k1]
        denom = sum((c1 - c0) ** 2 / c0 for c0, c1 in zip(cells_k0, cells_k1))
        lam_star = _donner_eliasziw_lambda(alpha=alpha, power=power, df=1)
        return _ceil_int(lam_star / denom)

    P_e = sum(pi * pi for pi in p)
    if method == "cantor":
        # Cantor (1996) variance for multinomial kappa.
        # Var(kappa) ~= [P_e + P_e^2 - sum_i p_i^2 (1 - p_i)(1 + (R-1) p_i)] /
        #               [(1 - P_e)^2 * N * R(R-1)/2]
        term = sum(pi * pi * (1 - pi) * (1 + (raters - 1) * pi) for pi in p)
        var_kappa_times_n = (P_e + P_e ** 2 - term) / (
            (1 - P_e) ** 2 * raters * (raters - 1) / 2
        )
    elif method == "cohen":
        # Cohen / Fleiss large-sample SE: V(k)*N = P_o*(1-P_o) / (1-P_e)^2.
        P_o = k1 * (1 - P_e) + P_e
        var_kappa_times_n = P_o * (1 - P_o) / (1 - P_e) ** 2
    else:
        raise ValueError(
            f"unknown method {method!r}; use 'donner_eliasziw', 'cantor' or 'cohen'"
        )

    z_a = stats.norm.ppf(1 - alpha) if one_sided else stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    delta = k1 - k0
    n = ((z_a + z_b) ** 2) * var_kappa_times_n / (delta ** 2)
    return _ceil_int(n)


# --------------------------------------------------------------------------- #
# ICC; Walter, Eliasziw & Donner (1998) Fisher-z hypothesis test
# (CIP P194: H0: rho <= 0.90 vs H1: rho >= 0.95 with two-sided alpha)
# --------------------------------------------------------------------------- #
def _fisher_z_icc(rho: float, raters: int) -> float:
    """Walter et al. (1998) Fisher-z transform for ICC:
    theta(rho) = ln( (1 + (R-1)*rho) / (1 - rho) ).
    """
    return math.log((1 + (raters - 1) * rho) / (1 - rho))


def sample_size_icc(expected_icc: float, null_icc: float = 0.90,
                    raters: int = 2,
                    alpha: float = ALPHA, power: float = POWER,
                    two_sided: bool = True) -> int:
    """Sample size to reject H0: rho <= rho_0 in favour of H1: rho = rho_1.

    Walter, Eliasziw & Donner (1998, Stat. Med.) give a Fisher-z hypothesis
    test for ICC under a one-way random-effects model with R raters. The
    sample-size formula derived from their Eq. (3) is:

        n = 1 + 2 * (z_alpha + z_beta)^2 * R /
                ((R - 1) * (theta_1 - theta_0)^2)

    where theta(rho) = ln((1 + (R-1)*rho) / (1 - rho)).

    For rho_1 = 0.95, rho_0 = 0.90, R = 2, two-sided alpha = 0.05 and
    power = 0.90 this returns 83, matching CIP P198 and P219.
    """
    if not 0 < expected_icc < 1 or not 0 < null_icc < 1:
        raise ValueError("ICC values must be strictly between 0 and 1")
    if expected_icc <= null_icc:
        raise ValueError("expected_icc must exceed null_icc")
    theta_1 = _fisher_z_icc(expected_icc, raters)
    theta_0 = _fisher_z_icc(null_icc, raters)
    z_a = stats.norm.ppf(1 - alpha / 2) if two_sided else stats.norm.ppf(1 - alpha)
    z_b = stats.norm.ppf(power)
    R = raters
    n = 1 + 2 * (z_a + z_b) ** 2 * R / ((R - 1) * (theta_1 - theta_0) ** 2)
    return _ceil_int(n)


def sample_size_icc_ci_width(expected_icc: float, ci_width: float = 0.10,
                             raters: int = 2,
                             alpha: float = ALPHA) -> int:
    """Bonett (2002) sample size to bound the 95% CI width of ICC.

    Provided for completeness: the CIP cites a hypothesis-test design
    (Walter et al. 1998 → 83 cases). This CI-width design gives a
    different (smaller) answer at the same nominal width.
    """
    if not 0 < expected_icc < 1 or ci_width <= 0:
        raise ValueError("invalid expected_icc / ci_width")
    z = stats.norm.ppf(1 - alpha / 2)
    half = ci_width / 2.0
    R = raters
    n = 1 + 8 * (z ** 2) * (1 - expected_icc) ** 2 * (1 + (R - 1) * expected_icc) ** 2 / (
        R * (R - 1) * half ** 2
    )
    return _ceil_int(n)


# --------------------------------------------------------------------------- #
# CIP-frozen reference table
# --------------------------------------------------------------------------- #
def justification_table() -> list[SampleSizeResult]:
    """Re-derive the five primary-endpoint sample sizes from CIP Tables T15–T19.

    Returns one SampleSizeResult per endpoint, in the same order as the CIP.
    The +10% buffer matches CIP P222 ("we included a ~10% buffer").
    """
    results: list[SampleSizeResult] = []

    # CAC DICE -- CIP T15 / P180
    n_cac_dice = sample_size_dice(known_dice=0.89, min_acceptable=0.85, sd=0.25)
    results.append(SampleSizeResult(
        endpoint="CAC segmentation DICE",
        n=n_cac_dice,
        n_with_buffer_10pct=_ceil_int(n_cac_dice * 1.10),
        formula="n = (z_a + z_b)^2 * sigma^2 / (mu_1 - mu_0)^2",
        assumptions={"known_dice": 0.89, "min_acceptable": 0.85,
                     "sd": 0.25, "alpha": ALPHA, "power": POWER,
                     "test": "one-sample t (one-sided)"},
    ))

    # CAC vessel-label Kappa -- CIP T16 / P188
    n_cac_kappa = sample_size_kappa(
        expected_kappa=0.90, min_acceptable=0.80,
        prevalences=(0.05, 0.45, 0.15, 0.35),  # LM/LAD/LCX/RCA
        raters=2, method="donner_eliasziw",
    )
    results.append(SampleSizeResult(
        endpoint="CAC vessel-label Kappa",
        n=n_cac_kappa,
        n_with_buffer_10pct=_ceil_int(n_cac_kappa * 1.10),
        formula="Donner & Eliasziw (1992) chi-square goodness-of-fit",
        assumptions={"expected_kappa": 0.90, "min_acceptable": 0.80,
                     "prevalences_LM_LAD_LCX_RCA": (0.05, 0.45, 0.15, 0.35),
                     "raters": 2, "alpha": ALPHA, "power": POWER,
                     "method": "donner_eliasziw"},
    ))

    # Total Agatston ICC -- CIP T17 / P194 / P198
    n_agatston = sample_size_icc(expected_icc=0.95, null_icc=0.90, raters=2)
    results.append(SampleSizeResult(
        endpoint="Total Agatston ICC",
        n=n_agatston,
        n_with_buffer_10pct=_ceil_int(n_agatston * 1.10),
        formula="Walter-Eliasziw-Donner (1998) Fisher-z ICC test",
        assumptions={"expected_icc": 0.95, "null_icc": 0.90,
                     "raters": 2, "alpha": ALPHA, "power": POWER,
                     "two_sided": True},
    ))

    # EAT DICE -- CIP T18 / P208
    n_eat_dice = sample_size_dice(known_dice=0.89, min_acceptable=0.85, sd=0.03)
    results.append(SampleSizeResult(
        endpoint="EAT segmentation DICE",
        n=n_eat_dice,
        n_with_buffer_10pct=_ceil_int(n_eat_dice * 1.10),
        formula="n = (z_a + z_b)^2 * sigma^2 / (mu_1 - mu_0)^2",
        assumptions={"known_dice": 0.89, "min_acceptable": 0.85,
                     "sd": 0.03, "alpha": ALPHA, "power": POWER,
                     "test": "one-sample t (one-sided)"},
    ))

    # EAT volume ICC -- CIP T19 / P215 / P219
    n_eat_icc = sample_size_icc(expected_icc=0.95, null_icc=0.90, raters=2)
    results.append(SampleSizeResult(
        endpoint="EAT volume ICC",
        n=n_eat_icc,
        n_with_buffer_10pct=_ceil_int(n_eat_icc * 1.10),
        formula="Walter-Eliasziw-Donner (1998) Fisher-z ICC test",
        assumptions={"expected_icc": 0.95, "null_icc": 0.90,
                     "raters": 2, "alpha": ALPHA, "power": POWER,
                     "two_sided": True},
    ))

    return results


def justification_summary() -> dict:
    """Final headline: max required N, total-study N with +10% buffer."""
    rows = justification_table()
    n_max = max(r.n for r in rows)
    strict_10pct_buffer_n = _ceil_int(n_max * 1.10)
    return {
        "per_endpoint": [
            {"endpoint": r.endpoint, "n": r.n,
             "n_with_buffer_10pct": r.n_with_buffer_10pct,
             "formula": r.formula, "assumptions": r.assumptions}
            for r in rows
        ],
        "driving_endpoint": next(r.endpoint for r in rows if r.n == n_max),
        "n_required_max": n_max,
        "strict_10pct_buffer_n": strict_10pct_buffer_n,
        "n_total_study_with_buffer": CIP_TOTAL_STUDY_SAMPLE_SIZE,
    }


def sample_size_markdown_lines() -> list[str]:
    """Markdown sample-size section for generated reports."""
    summary = justification_summary()
    rows = summary["per_endpoint"]
    lines = [
        "## Sample Size Justification (CIP Section 6.3)\n",
        "| Primary endpoint | Required n | Formula | Key assumptions |",
        "| --- | --- | --- | --- |",
    ]
    for row in rows:
        endpoint = row["endpoint"]
        assumptions = row["assumptions"]
        if endpoint in {"CAC segmentation DICE", "EAT segmentation DICE"}:
            delta = assumptions["known_dice"] - assumptions["min_acceptable"]
            key = (
                f"known Dice {assumptions['known_dice']:.2f}; "
                f"acceptance/design null {assumptions['min_acceptable']:.2f}; "
                f"delta {delta:.2f}; SD {assumptions['sd']:.2f}; "
                f"acceptance LB > 0.80; "
                f"alpha {assumptions['alpha']:.2f}; power {assumptions['power']:.2f}"
            )
        elif endpoint == "CAC vessel-label Kappa":
            prev = "/".join(
                f"{v:.2f}" for v in assumptions["prevalences_LM_LAD_LCX_RCA"]
            )
            key = (
                f"expected kappa {assumptions['expected_kappa']:.2f}; "
                f"minimum {assumptions['min_acceptable']:.2f}; "
                f"LM/LAD/LCX/RCA {prev}; alpha {assumptions['alpha']:.2f}; "
                f"power {assumptions['power']:.2f}; raters {assumptions['raters']}"
            )
        else:
            key = (
                f"expected ICC {assumptions['expected_icc']:.2f}; "
                f"null ICC {assumptions['null_icc']:.2f}; "
                f"alpha {assumptions['alpha']:.2f}; power {assumptions['power']:.2f}; "
                f"raters {assumptions['raters']}"
            )
        lines.append(
            f"| {endpoint} | {row['n']} | {row['formula']} | {key} |"
        )
    lines.extend([
        "",
        (
            f"Driving endpoint: {summary['driving_endpoint']} "
            f"(n = {summary['n_required_max']})."
        ),
        (
            "CIP total study sample-size requirement with buffer: "
            f"{summary['n_total_study_with_buffer']}."
        ),
    ])
    return lines


# --------------------------------------------------------------------------- #
# CLI entry point
# --------------------------------------------------------------------------- #
def _main() -> None:
    import json
    print(json.dumps(justification_summary(), indent=2, default=str))


if __name__ == "__main__":
    _main()
