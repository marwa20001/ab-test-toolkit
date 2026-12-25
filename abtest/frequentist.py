"""Fixed-horizon tests, confidence intervals, sample size and sample ratio checks."""

from __future__ import annotations

import math
from dataclasses import dataclass

from scipy import stats


@dataclass
class Result:
    control_rate: float
    treatment_rate: float
    absolute_lift: float
    relative_lift: float
    ci_low: float
    ci_high: float
    p_value: float
    significant: bool


def two_proportion_test(conv_a: int, n_a: int, conv_b: int, n_b: int, alpha: float = 0.05) -> Result:
    """Two-sided z-test (pooled SE) with an unpooled Wald interval for B - A."""
    if min(n_a, n_b) <= 0 or not (0 <= conv_a <= n_a and 0 <= conv_b <= n_b):
        raise ValueError("need 0 <= conversions <= visitors and visitors > 0")
    pa, pb = conv_a / n_a, conv_b / n_b
    pooled = (conv_a + conv_b) / (n_a + n_b)
    se_pooled = math.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    z = (pb - pa) / se_pooled if se_pooled > 0 else 0.0
    p = 2 * stats.norm.sf(abs(z))
    se = math.sqrt(pa * (1 - pa) / n_a + pb * (1 - pb) / n_b)
    zc = stats.norm.ppf(1 - alpha / 2)
    diff = pb - pa
    return Result(pa, pb, diff, diff / pa if pa > 0 else float("inf"),
                  diff - zc * se, diff + zc * se, float(p), bool(p < alpha))


def welch_test(mean_a, sd_a, n_a, mean_b, sd_b, n_b, alpha=0.05) -> dict:
    """Welch t-test for a continuous metric (e.g. revenue per visitor) from summary statistics."""
    va, vb = sd_a**2 / n_a, sd_b**2 / n_b
    se = math.sqrt(va + vb)
    t = (mean_b - mean_a) / se
    df = (va + vb) ** 2 / (va**2 / (n_a - 1) + vb**2 / (n_b - 1))
    p = 2 * stats.t.sf(abs(t), df)
    tc = stats.t.ppf(1 - alpha / 2, df)
    d = mean_b - mean_a
    return {"diff": d, "ci_low": d - tc * se, "ci_high": d + tc * se, "t": t, "df": df, "p_value": float(p)}


def sample_size_per_group(baseline: float, mde_abs: float, alpha=0.05, power=0.8) -> int:
    """Visitors per group to detect an absolute lift ``mde_abs`` (two-sided)."""
    if not 0 < baseline < 1 or not 0 < baseline + mde_abs < 1:
        raise ValueError("rates must be between 0 and 1")
    p1, p2 = baseline, baseline + mde_abs
    pbar = (p1 + p2) / 2
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    num = (za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return math.ceil(num / mde_abs**2)


def power(baseline: float, mde_abs: float, n_per_group: int, alpha=0.05) -> float:
    p1, p2 = baseline, baseline + mde_abs
    se = math.sqrt(p1 * (1 - p1) / n_per_group + p2 * (1 - p2) / n_per_group)
    za = stats.norm.ppf(1 - alpha / 2)
    return float(stats.norm.sf(za - abs(mde_abs) / se) + stats.norm.cdf(-za - abs(mde_abs) / se))


def sample_ratio_mismatch(n_a: int, n_b: int, expected_share_a: float = 0.5, threshold: float = 0.001) -> dict:
    """Chi-square test that traffic split matches the design. A tiny p-value
    means assignment or logging is broken and the test result should not be trusted."""
    total = n_a + n_b
    exp = [total * expected_share_a, total * (1 - expected_share_a)]
    chi2, p = stats.chisquare([n_a, n_b], exp)
    return {"chi2": float(chi2), "p_value": float(p), "mismatch": bool(p < threshold)}
