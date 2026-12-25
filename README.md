# A/B Test Toolkit

A small library and command-line tool for analysing online experiments correctly: **fixed-horizon tests, sample size planning, sample ratio mismatch checks, sequential testing that survives "peeking", and Bayesian summaries**. Every statistical claim is checked by Monte Carlo simulation.

The motivating problem: product teams look at experiment dashboards every day and stop when the p-value drops below 0.05. With a fixed-horizon test, that habit multiplies the false positive rate. This toolkit measures the damage and offers an always-valid alternative.

## Features

| Module | Contents |
|---|---|
| `frequentist.py` | two-proportion z-test with confidence interval, Welch t-test for continuous metrics, sample size and power, sample ratio mismatch (chi-square) |
| `sequential.py` | mixture SPRT (Johari et al., 2017) with always-valid p-values, streaming and vectorised versions |
| `bayesian.py` | Beta-Binomial posterior: P(B > A), expected loss of each choice, credible interval for the lift |
| `simulate.py` | Monte Carlo checks of false positive rate, power and the sample size formula |

## Command line

```bash
$ python -m abtest analyze 1200/10000 1310/10000
control   12.000%   treatment 13.100%
lift      +1.100% absolute (+9.2% relative)
95% CI    [+0.182%, +2.018%]   p = 0.0189   significant
Bayesian  P(B > A) = 0.990   expected loss if B chosen = 0.0015%

$ python -m abtest size --baseline 0.10 --mde 0.01
14751 visitors per group (29502 total) to detect 10.00% -> 11.00% with 80% power at alpha 0.05
```

If the traffic split looks broken (for example 5,000 vs 6,000 visitors in a 50/50 test), `analyze` prints a sample ratio mismatch warning first, because a biased split invalidates the comparison.

## Simulation results

`python -m abtest.simulate --sims 2000`: baseline conversion 10%, up to 20,000 visitors per group, results checked after every 1,000 visitors (20 looks).

**When there is no real difference (false positive rate, target 5%):**

| Method | False positive rate |
|---|---|
| Fixed horizon, one look at the end | 4.6% |
| **Naive peeking** (stop at the first p < 0.05) | **25.6%** |
| mSPRT always-valid p-value, same 20 looks | 1.4% |

**When the treatment truly lifts conversion from 10% to 11%:**

| Method | Detection rate | Average visitors per group when stopping |
|---|---|---|
| Fixed horizon at 20,000 | 90.2% | 20,000 |
| mSPRT | 65.9% | 11,578 (among detected effects) |

**Sample size formula check:** the formula asks for 14,751 visitors per group for 80% power; simulated power at that size was 79.6%.

What this shows:

* Peeking 20 times turns a 5% error rate into about 26%: roughly one in four "winning" changes would be noise.
* The sequential test keeps errors below 5% however often you look, and stops early when the effect is clear. Its price is lower power at the same maximum sample size, so plan a larger maximum if you intend to stop early.
* Naive peeking's higher detection rate (94.6%) is not a benefit: it comes from the same inflated error rate.

Full output: [`results/simulation.json`](results/simulation.json).

## Validation

```bash
pip install -r requirements-dev.txt pytest
pytest -q     # 9 tests
```

The z-test is checked against `statsmodels`, the Welch test against `scipy`, the streaming mSPRT against the vectorised version, and the simulation guarantees on smaller runs.

## Limitations

* Assumes independent visitors and a single primary metric; no correction for multiple metrics or variants.
* The mSPRT mixing variance (`tau2`) should be set near the square of the effect size you expect; the default suits effects of about one percentage point.
* Bayesian results depend on the prior (uniform by default) and do not by themselves protect against optional stopping.

## Reference

Johari, Koomen, Pekelis and Walsh (2017). Peeking at A/B tests: why it matters, and what to do about it. *KDD*.

## License

MIT
