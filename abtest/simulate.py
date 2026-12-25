"""Monte Carlo checks of the toolkit's statistical guarantees.

    python -m abtest.simulate --sims 2000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

from .frequentist import power, sample_size_per_group
from .sequential import msprt_pvalue_paths


def z_pvalues(cum_a, cum_b, ns):
    pa, pb = cum_a / ns, cum_b / ns
    pooled = (cum_a + cum_b) / (2 * ns)
    se = np.sqrt(np.maximum(pooled * (1 - pooled) * 2 / ns, 1e-12))
    return 2 * stats.norm.sf(np.abs(pb - pa) / se)


def run_scenario(p_a, p_b, n_max, sims, look_every, rng, alpha=0.05):
    a = rng.random((sims, n_max)) < p_a
    b = rng.random((sims, n_max)) < p_b
    looks = np.arange(look_every, n_max + 1, look_every)
    cum_a = np.cumsum(a, axis=1)[:, looks - 1]
    cum_b = np.cumsum(b, axis=1)[:, looks - 1]
    pz = z_pvalues(cum_a, cum_b, looks)
    fixed = float((pz[:, -1] < alpha).mean())
    peeking = float((pz < alpha).any(axis=1).mean())
    pm = msprt_pvalue_paths(cum_a, cum_b, looks)
    stop = (pm < alpha)
    msprt = float(stop.any(axis=1).mean())
    first = np.where(stop.any(axis=1), stop.argmax(axis=1), -1)
    mean_stop = float(looks[first[first >= 0]].mean()) if (first >= 0).any() else None
    return {"fixed_horizon": fixed, "naive_peeking": peeking, "msprt": msprt,
            "msprt_mean_stop_n": mean_stop, "looks": len(looks)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    base, lift, n_max = 0.10, 0.01, 20_000

    h0 = run_scenario(base, base, n_max, args.sims, 1000, rng)
    h1 = run_scenario(base, base + lift, n_max, args.sims, 1000, rng)
    n_req = sample_size_per_group(base, lift)
    a = rng.random((args.sims, n_req)) < base
    b = rng.random((args.sims, n_req)) < base + lift
    pz = z_pvalues(a.sum(1), b.sum(1), n_req)
    sim_power = float((pz < 0.05).mean())

    res = {"settings": {"baseline": base, "lift_abs": lift, "n_max_per_group": n_max, "sims": args.sims,
                        "looks_every": 1000},
           "null_true_false_positive_rate": h0, "effect_true_detection_rate": h1,
           "sample_size_check": {"n_per_group": n_req, "planned_power": 0.8,
                                 "formula_power": power(base, lift, n_req), "simulated_power": sim_power}}
    Path(args.out).mkdir(exist_ok=True)
    Path(args.out, "simulation.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
