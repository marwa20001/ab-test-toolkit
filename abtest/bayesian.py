"""Beta-Binomial Bayesian analysis for conversion rates."""

from __future__ import annotations

import numpy as np


def posterior_summary(conv_a, n_a, conv_b, n_b, prior=(1.0, 1.0), draws: int = 200_000, seed: int = 0) -> dict:
    """P(B > A), expected loss of choosing each arm, and a 95% credible interval for B - A."""
    rng = np.random.default_rng(seed)
    a0, b0 = prior
    sa = rng.beta(a0 + conv_a, b0 + n_a - conv_a, draws)
    sb = rng.beta(a0 + conv_b, b0 + n_b - conv_b, draws)
    diff = sb - sa
    return {
        "prob_b_better": float((sb > sa).mean()),
        "expected_loss_choose_b": float(np.maximum(sa - sb, 0).mean()),
        "expected_loss_choose_a": float(np.maximum(sb - sa, 0).mean()),
        "diff_ci_95": (float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.975))),
        "relative_lift_median": float(np.median(diff / sa)),
    }
