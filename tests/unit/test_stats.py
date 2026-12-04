from types import SimpleNamespace

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mm.analytics.stats import compare, paired_bootstrap, sign_test


def test_sign_test_by_hand():
    assert sign_test([1] * 10) == pytest.approx(2 / 1024)
    # 5 up, 1 down: 2 * (C(6,0) + C(6,1)) / 64
    assert sign_test([1, 2, 3, 4, 5, -1]) == pytest.approx(14 / 64)
    assert sign_test([1, -1, 2, -2]) == 1.0
    assert sign_test([0, 0]) == 1.0
    assert sign_test([3, 0, 0]) == 1.0


@given(st.integers(0, 40), st.integers(0, 40))
def test_sign_test_is_symmetric_and_a_probability(pos, neg):
    p = sign_test([1] * pos + [-1] * neg)
    assert p == sign_test([1] * neg + [-1] * pos)
    assert 0 < p <= 1


def test_bootstrap_on_a_constant_shift():
    mean, lo, hi = paired_bootstrap([3, 5, 9], [1, 3, 7])
    assert mean == lo == hi == 2


def test_bootstrap_ci_by_hand():
    # a resample of all zeros has chance 1/27 = 3.7%, more than the 2.5% tail, so the 95% CI is exactly [0, 2]
    assert paired_bootstrap([0, 1, 2], [0, 0, 0]) == (1.0, 0.0, 2.0)
    # at 90% the 5% tail is past it, and the next mean up is 1/3
    assert paired_bootstrap([0, 1, 2], [0, 0, 0], level=0.9) == pytest.approx((1.0, 1 / 3, 5 / 3))


def test_bootstrap_is_reproducible_and_needs_pairs():
    a, b = [1, 4, 2, 8, 5, 7], [2, 1, 3, 1, 4, 2]
    assert paired_bootstrap(a, b) == paired_bootstrap(a, b)
    with pytest.raises(ValueError):
        paired_bootstrap([1, 2], [1])
    with pytest.raises(ValueError):
        paired_bootstrap([], [])


@given(st.lists(st.floats(-1e6, 1e6), min_size=1, max_size=30))
def test_ci_stays_inside_the_data(diffs):
    mean, lo, hi = paired_bootstrap(diffs, [0.0] * len(diffs), n_boot=500)
    assert min(diffs) - 1e-6 <= lo <= hi <= max(diffs) + 1e-6
    assert min(diffs) - 1e-6 <= mean <= max(diffs) + 1e-6


def res(sc, strat, seed, pnl, mo5=None):
    true5 = None if mo5 is None else mo5 + 1
    return SimpleNamespace(scenario=sc, strategy=strat, seed=seed, pnl=pnl, markouts={"5": mo5}, true_markouts={"5": true5})


def test_compare_pairs_by_seed_and_skips_missing():
    results = [
        res("calm", "glft", 1, 10, -1.0), res("calm", "fixed", 1, 4, -2.0),
        res("calm", "glft", 2, 7, None), res("calm", "fixed", 2, 8, -1.0),
        res("calm", "glft", 3, 9, -0.5),  # no partner
    ]
    rows = compare(results, "glft", "fixed", ["pnl", "markout_5s", "true_markout_5s"])
    pnl, mo, true_mo = rows
    assert true_mo["metric"] == "true_markout_5s" and true_mo["n"] == 1
    assert pnl["n"] == 2 and pnl["mean_diff"] == pytest.approx(2.5) and pnl["a_higher"] == 1
    assert mo["n"] == 1 and mo["mean_diff"] == pytest.approx(1.0)
