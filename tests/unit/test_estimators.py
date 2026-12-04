import numpy as np
import pytest

from mm.core.types import SEC, BookTop, Side, Trade
from mm.strategy.estimators import EwmaVol, FillIntensity, MarkoutTracker, TradeImbalance, fair_value


def test_fair_value_leans_toward_the_heavy_side_but_capped():
    assert fair_value(BookTop(0, 100, 5, 102, 5), 0.5) == 101.0
    heavy_bid = fair_value(BookTop(0, 100, 90, 102, 10), 0.5)
    assert heavy_bid == 101.5
    assert 101.0 < fair_value(BookTop(0, 100, 6, 102, 4), 0.5) < 101.5
    assert fair_value(BookTop(0, None, 0, 102, 5), 0.5) is None


def test_vol_uses_prior_until_warm():
    v = EwmaVol(prior=1.3, warmup=5)
    for i in range(4):
        v.update(100.0 + i, i * SEC)
    assert v.sigma == 1.3


def test_vol_recovers_a_known_sigma():
    rng = np.random.default_rng(0)
    v = EwmaVol(tau_s=300.0, warmup=10)
    mid = 1000.0
    for i in range(3000):
        mid += 2.0 * rng.standard_normal()
        v.update(mid, i * SEC)
    assert v.sigma == pytest.approx(2.0, rel=0.15)


def test_vol_ignores_samples_too_close_together_and_clamps():
    v = EwmaVol(warmup=1, lo=0.1, min_dt_s=1.0)
    v.update(100.0, 0)
    v.update(150.0, SEC // 10)
    assert v.n == 0
    for i in range(1, 400):
        v.update(100.0, i * SEC)
    assert v.sigma == 0.1


def test_vol_skips_a_bad_mid_instead_of_sticking_to_the_prior():
    v = EwmaVol(prior=1.3, warmup=1)
    v.update(100.0, 0)
    v.update(float("nan"), SEC)
    v.update(float("inf"), 2 * SEC)
    assert v.n == 0 and v.sigma == 1.3
    for i in range(3, 40):
        v.update(100.0 + 2 * (i % 2), i * SEC)
    assert v.n == 37 and 1.3 < v.sigma < 2.0


def synthetic_trades(est, a, k, seconds, seed=1):
    rng = np.random.default_rng(seed)
    fair = 1000.0
    t = 0
    for _ in range(rng.poisson(a * seconds)):
        t += int(rng.integers(1, 2 * seconds * SEC // max(1, int(a * seconds))))
        depth = rng.exponential(1.0 / k)
        side = Side.BUY if rng.random() < 0.5 else Side.SELL
        price = fair + depth if side is Side.BUY else fair - depth
        est.on_trade(Trade(t, price, 1, side), fair, t)
    return t


def test_intensity_recovers_known_a_and_k():
    est = FillIntensity(window_s=10_000, min_count=20, max_depth=4.0)
    t = synthetic_trades(est, a=3.0, k=1.2, seconds=2000)
    a, k = est.params(t)
    assert est.fitted
    assert k == pytest.approx(1.2, rel=0.15)
    assert a == pytest.approx(3.0, rel=0.25)


def test_intensity_falls_back_to_prior_when_thin():
    est = FillIntensity(prior_a=0.7, prior_k=1.4)
    est.on_trade(Trade(0, 1001, 1, Side.BUY), 1000.0, 0)
    assert est.params(SEC) == (0.7, 1.4) and not est.fitted
    assert est.params(SEC) == (0.7, 1.4)


def test_intensity_needs_two_depth_buckets_and_clamps_a_flat_fit():
    est = FillIntensity(prior_a=0.7, prior_k=1.4)
    assert est.params(SEC) == (0.7, 1.4) and not est.fitted
    # every order 0.7 deep only reaches the 0.5 bucket, and one point is not a line
    for i in range(8):
        est.on_trade(Trade(i, 1000, 1, Side.BUY), 999.3, i)
    assert est.params(10 * SEC) == (0.7, 1.4) and not est.fitted
    # every order 10 deep gives the same count at every depth, so k = 0 before the clamp
    est = FillIntensity()
    for i in range(8):
        est.on_trade(Trade(i, 1010, 1, Side.BUY), 1000.0, i)
    assert est.params(SEC)[1] == 0.1 and est.fitted


def test_one_sweep_counts_once_at_its_deepest_price():
    est = FillIntensity()
    for px in (1001, 1002, 1004):
        est.on_trade(Trade(5, px, 1, Side.BUY), 1000.0, 5)
    est.on_trade(Trade(9, 998, 1, Side.SELL), 1000.0, 9)
    est.params(10)
    assert list(est.events) == [(5, 4.0), (9, 2.0)]


def test_imbalance():
    imb = TradeImbalance(n=3)
    assert imb.value == 0.0 and imb.z == 0.0
    for t in range(3):
        imb.on_trade(Trade(t, 100, 2, Side.BUY))
    assert imb.value == 1.0
    imb.on_trade(Trade(3, 100, 2, Side.SELL))
    assert imb.value == pytest.approx(1 / 3)
    # +2 +2 -2: signed 2, sum of squares 12
    assert imb.z == pytest.approx(2 / 12**0.5)


def test_one_taker_order_is_one_print():
    imb = TradeImbalance(n=2)
    imb.on_trade(Trade(5, 100, 1, Side.SELL))
    imb.on_trade(Trade(7, 100, 2, Side.BUY))
    imb.on_trade(Trade(7, 101, 2, Side.BUY))
    assert list(imb.prints) == [-1, 4]
    assert imb.z == pytest.approx(3 / 17**0.5)
    imb.on_trade(Trade(8, 101, 3, Side.BUY))
    assert list(imb.prints) == [4, 3]
    assert imb.value == 1.0 and imb.z == pytest.approx(7 / 5)


def test_markouts_measure_getting_picked_off():
    mo = MarkoutTracker(horizon_s=1.0, alpha=0.5)
    mo.on_fill(Side.BUY, 100.0, 0)
    mo.on_fill(Side.SELL, 100.0, 0)
    mo.on_mid(99.0, SEC // 2)
    assert mo.count[Side.BUY] == 0
    mo.on_mid(98.0, SEC)
    assert mo.adverse[Side.BUY] == 1.0
    assert mo.adverse[Side.SELL] == 0.0
    assert mo.total == 0.0


def test_fair_noise_carries_no_premium():
    mo = MarkoutTracker(horizon_s=1.0, alpha=0.05)
    for i in range(200):
        mo.on_fill(Side.BUY, 100.0, i * SEC)
        mo.on_mid(100.0 + (1 if i % 2 else -1), (i + 1) * SEC)
    # clipping before averaging would leave about 0.5 here
    assert mo.adverse[Side.BUY] < 0.1
