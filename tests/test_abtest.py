import numpy as np
import pytest
from statsmodels.stats.proportion import proportions_ztest

from abtest.bayesian import posterior_summary
from abtest.cli import main
from abtest.frequentist import power, sample_ratio_mismatch, sample_size_per_group, two_proportion_test, welch_test
from abtest.sequential import AlwaysValidTest, msprt_pvalue_paths
from abtest.simulate import run_scenario


def test_z_test_matches_statsmodels():
    r = two_proportion_test(1200, 10000, 1310, 10000)
    _, p_ref = proportions_ztest([1310, 1200], [10000, 10000])
    assert r.p_value == pytest.approx(p_ref, rel=1e-9)
    assert r.absolute_lift == pytest.approx(0.011)
    assert r.ci_low < r.absolute_lift < r.ci_high


def test_z_test_validation():
    with pytest.raises(ValueError):
        two_proportion_test(11, 10, 1, 10)


def test_welch_matches_scipy():
    from scipy import stats

    rng = np.random.default_rng(0)
    x, y = rng.normal(10, 2, 300), rng.normal(10.5, 3, 200)
    ours = welch_test(x.mean(), x.std(ddof=1), 300, y.mean(), y.std(ddof=1), 200)
    ref = stats.ttest_ind(y, x, equal_var=False)
    assert ours["p_value"] == pytest.approx(ref.pvalue, rel=1e-9)


def test_sample_size_and_power_agree():
    n = sample_size_per_group(0.10, 0.01)
    assert 14000 < n < 15500
    assert power(0.10, 0.01, n) == pytest.approx(0.8, abs=0.01)
    assert sample_size_per_group(0.10, 0.02) < n
    with pytest.raises(ValueError):
        sample_size_per_group(0.99, 0.05)


def test_srm():
    assert not sample_ratio_mismatch(5000, 5050)["mismatch"]
    assert sample_ratio_mismatch(5000, 5600)["mismatch"]


def test_bayesian_direction():
    s = posterior_summary(100, 1000, 150, 1000)
    assert s["prob_b_better"] > 0.99
    assert s["expected_loss_choose_b"] < s["expected_loss_choose_a"]
    lo, hi = s["diff_ci_95"]
    assert lo < 0.05 < hi


def test_always_valid_streaming_matches_vectorised():
    rng = np.random.default_rng(3)
    a, b = rng.random(3000) < 0.1, rng.random(3000) < 0.14
    t = AlwaysValidTest()
    stream = [t.update(x, y) for x, y in zip(a, b)]
    ns = np.arange(1, 3001)
    vec = msprt_pvalue_paths(np.cumsum(a)[None, :], np.cumsum(b)[None, :], ns)[0]
    assert np.allclose(stream, vec)
    assert stream[-1] < 0.05


def test_peeking_inflates_errors_and_msprt_controls_them():
    res = run_scenario(0.1, 0.1, 5000, 600, 250, np.random.default_rng(0))
    assert res["naive_peeking"] > 2 * res["fixed_horizon"]
    assert res["msprt"] <= 0.05 + 0.02


def test_cli(capsys):
    assert main(["analyze", "1200/10000", "1310/10000"]) == 0
    out = capsys.readouterr().out
    assert "significant" in out and "P(B > A)" in out
    main(["analyze", "500/5000", "600/6000"])
    assert "sample ratio mismatch" in capsys.readouterr().out
    main(["size", "--baseline", "0.1", "--mde", "0.01"])
    assert "visitors per group" in capsys.readouterr().out
