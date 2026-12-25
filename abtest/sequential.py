"""Sequential testing: why peeking breaks fixed-horizon tests, and a valid alternative.

The mixture sequential probability ratio test (mSPRT, Johari et al., 2017)
gives an always-valid p-value: you may look after every visitor and stop
whenever it drops below alpha, and the false positive rate stays below alpha.
"""

from __future__ import annotations

import math


def msprt_log_lr(diff: float, var: float, n: int, tau2: float) -> float:
    """Log likelihood ratio of the mixture alternative N(0, tau2) for a mean difference.

    ``diff``: observed mean difference after ``n`` pairs; ``var``: variance of
    one paired difference.
    """
    if n <= 0 or var <= 0:
        return 0.0
    v = var / n
    return 0.5 * math.log(v / (v + tau2)) + tau2 * diff**2 / (2 * v * (v + tau2))


class AlwaysValidTest:
    """Feed pairs (a, b) of 0/1 outcomes; ``p_value`` is valid at any stopping time."""

    def __init__(self, tau2: float = 1e-4, var_floor: float = 1e-4):
        self.tau2, self.var_floor = tau2, var_floor
        self.n = 0
        self.sum_a = self.sum_b = 0.0
        self.p_value = 1.0

    def update(self, a: float, b: float) -> float:
        self.n += 1
        self.sum_a += a
        self.sum_b += b
        pa, pb = self.sum_a / self.n, self.sum_b / self.n
        var = max(pa * (1 - pa) + pb * (1 - pb), self.var_floor)
        log_lr = msprt_log_lr(pb - pa, var, self.n, self.tau2)
        self.p_value = min(self.p_value, math.exp(-max(log_lr, 0.0)))
        return self.p_value


def msprt_pvalue_paths(cum_a, cum_b, ns, tau2: float = 1e-4, var_floor: float = 1e-4):
    """Vectorised always-valid p-values for many simulated experiments.

    ``cum_a``/``cum_b``: cumulative conversions, shape (experiments, looks);
    ``ns``: visitors per group at each look. Returns running-minimum p-values.
    """
    import numpy as np

    ns = np.asarray(ns, dtype=float)
    pa, pb = cum_a / ns, cum_b / ns
    var = np.maximum(pa * (1 - pa) + pb * (1 - pb), var_floor)
    v = var / ns
    log_lr = 0.5 * np.log(v / (v + tau2)) + tau2 * (pb - pa) ** 2 / (2 * v * (v + tau2))
    p = np.minimum(1.0, np.exp(-np.maximum(log_lr, 0)))
    return np.minimum.accumulate(p, axis=1)
