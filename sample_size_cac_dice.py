#!/usr/bin/env python3
"""Sample size for the calcified-lesion segmentation DICE endpoint.

Reuses the CIP formula already implemented in
``medclarity_metrics.sample_size.sample_size_dice`` (P177):

    n = [(z_alpha + z_beta)^2 * sigma^2] / delta^2,   delta = known_dice - min_acceptable

One-sample t-test (one-sided), alpha = 0.05, power = 0.90. Prints the worked
arithmetic so it can be read straight against the CIP table.

Usage:
    uv run python sample_size_cac_dice.py
"""

from __future__ import annotations

from scipy import stats

from medclarity_metrics.sample_size import sample_size_dice

KNOWN_DICE = 0.89   # analytical-validation point estimate (rounded), n=92
SD = 0.25           # pre-specified SD of per-case DICE (rounded)
ALPHA = 0.05        # one-sided significance
POWER = 0.90

Z_A = stats.norm.ppf(1 - ALPHA)   # 1.6449
Z_B = stats.norm.ppf(POWER)       # 1.2816


def worked(known_dice: float, min_acceptable: float, sd: float) -> None:
    delta = known_dice - min_acceptable
    zsum_sq = (Z_A + Z_B) ** 2
    raw = zsum_sq * sd ** 2 / delta ** 2
    n = sample_size_dice(known_dice, min_acceptable, sd,
                         alpha=ALPHA, power=POWER, one_sided=True)
    print(f"min acceptable = {min_acceptable:.2f}  ->  non-inferiority margin delta = "
          f"{known_dice:.2f} - {min_acceptable:.2f} = {delta:.2f}")
    print(f"  n = [(z_a + z_b)^2 * sd^2] / delta^2")
    print(f"    = [({Z_A:.4f} + {Z_B:.4f})^2 * {sd}^2] / {delta:.2f}^2")
    print(f"    = [{zsum_sq:.4f} * {sd**2:.4f}] / {delta**2:.4f}")
    print(f"    = {zsum_sq*sd**2:.6f} / {delta**2:.4f}")
    print(f"    = {raw:.4f}  ->  ceil -> n = {n} cases")
    print()


def main() -> None:
    print(f"known DICE = {KNOWN_DICE}, SD = {SD}, alpha = {ALPHA} (one-sided), power = {POWER}")
    print(f"z_alpha = {Z_A:.4f}, z_beta = {Z_B:.4f}\n")
    worked(KNOWN_DICE, 0.85, SD)   # CIP value -> ~335
    worked(KNOWN_DICE, 0.80, SD)   # requested -> wider margin -> smaller n


if __name__ == "__main__":
    main()
