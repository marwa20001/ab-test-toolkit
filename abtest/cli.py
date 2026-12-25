"""Command line.

    python -m abtest analyze 1200/10000 1310/10000
    python -m abtest size --baseline 0.10 --mde 0.01
"""

from __future__ import annotations

import argparse
import sys

from .bayesian import posterior_summary
from .frequentist import sample_ratio_mismatch, sample_size_per_group, two_proportion_test


def _parse(arm: str):
    try:
        c, n = arm.split("/")
        return int(c), int(n)
    except ValueError:
        raise SystemExit(f"bad arm {arm!r}; use CONVERSIONS/VISITORS") from None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="abtest")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("analyze")
    a.add_argument("control")
    a.add_argument("treatment")
    a.add_argument("--alpha", type=float, default=0.05)
    s = sub.add_parser("size")
    s.add_argument("--baseline", type=float, required=True)
    s.add_argument("--mde", type=float, required=True, help="absolute lift, e.g. 0.01 for +1 point")
    s.add_argument("--power", type=float, default=0.8)
    s.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args(argv)

    if args.cmd == "size":
        n = sample_size_per_group(args.baseline, args.mde, args.alpha, args.power)
        print(f"{n} visitors per group ({2 * n} total) to detect {args.baseline:.2%} -> "
              f"{args.baseline + args.mde:.2%} with {args.power:.0%} power at alpha {args.alpha}")
        return 0

    ca, na = _parse(args.control)
    cb, nb = _parse(args.treatment)
    srm = sample_ratio_mismatch(na, nb)
    if srm["mismatch"]:
        print(f"WARNING: sample ratio mismatch (p = {srm['p_value']:.2g}); check assignment before trusting results")
    r = two_proportion_test(ca, na, cb, nb, args.alpha)
    bayes = posterior_summary(ca, na, cb, nb)
    print(f"control   {r.control_rate:.3%}   treatment {r.treatment_rate:.3%}")
    print(f"lift      {r.absolute_lift:+.3%} absolute ({r.relative_lift:+.1%} relative)")
    print(f"{1 - args.alpha:.0%} CI    [{r.ci_low:+.3%}, {r.ci_high:+.3%}]   p = {r.p_value:.4f}"
          f"   {'significant' if r.significant else 'not significant'}")
    print(f"Bayesian  P(B > A) = {bayes['prob_b_better']:.3f}   expected loss if B chosen = "
          f"{bayes['expected_loss_choose_b']:.4%}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
