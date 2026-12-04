import numpy as np
import pytest

from mm.config import rng_for
from mm.core.invariants import check_book
from mm.core.types import MS, SEC
from mm.sim.agents.liquidity import LiquidityProvider
from mm.sim.agents.noise import NoiseTrader
from mm.sim.engine import EventLoop
from mm.sim.exchange import Exchange, Link
from mm.sim.fundamental import Fundamental


def test_pure_drift_is_exact():
    fv = Fundamental(np.random.default_rng(0), 100.0, 10 * SEC, sigma=0.0, drift=2.0)
    assert fv.value_at(0) == 100.0
    assert fv.value_at(5 * SEC) == pytest.approx(110.0)
    assert fv.value_at(10**12) == fv.value_at(10 * SEC)


def test_floor_and_no_jumps():
    fv = Fundamental(np.random.default_rng(0), 3.0, 60 * SEC, sigma=0.0, drift=-1.0, floor=1.0)
    assert fv.path.min() == 1.0
    assert fv.jump_count == 0


def test_same_rng_same_path():
    a = Fundamental(rng_for(3, "fv"), 1e4, 30 * SEC, sigma=1.0, jump_rate=0.5, jump_size=4.0)
    b = Fundamental(rng_for(3, "fv"), 1e4, 30 * SEC, sigma=1.0, jump_rate=0.5, jump_size=4.0)
    assert np.array_equal(a.path, b.path)


def test_diffusion_scale_is_about_right():
    fv = Fundamental(np.random.default_rng(5), 1e6, 2_000 * SEC, sigma=2.0, step_us=100 * MS)
    per_second = np.diff(fv.path[::10])
    assert per_second.std() == pytest.approx(2.0, rel=0.1)


def test_bad_params():
    with pytest.raises(ValueError):
        Fundamental(np.random.default_rng(0), 100.0, SEC, sigma=-1.0)
    for kw in ({"regime_mult": 0.5}, {"regime_mult": 2.0, "regime_calm_s": 0.0}, {"regime_mult": 2.0, "regime_fast_s": -1.0}):
        with pytest.raises(ValueError):
            Fundamental(np.random.default_rng(0), 100.0, SEC, sigma=1.0, **kw)


def test_regimes_scale_volatility_only_in_fast_stretches():
    fv = Fundamental(rng_for(7, "fv"), 1e6, 20_000 * SEC, sigma=1.0, regime_mult=4.0, regime_calm_s=60, regime_fast_s=20)
    per_second = np.diff(fv.path) / np.sqrt(0.1)
    fast = fv.fast[1:]
    assert not fv.fast[0]
    assert per_second[~fast].std() == pytest.approx(1.0, rel=0.05)
    assert per_second[fast].std() == pytest.approx(4.0, rel=0.05)
    assert fv.fast_share(20_000 * SEC) == pytest.approx(20 / 80, abs=0.05)


def test_regime_draws_come_after_everything_else():
    # so turning regimes on can't change the path before the first switch
    kw = {"sigma": 1.0, "jump_rate": 0.5, "jump_size": 4.0}
    plain = Fundamental(rng_for(3, "fv"), 1e4, 300 * SEC, **kw)
    regime = Fundamental(rng_for(3, "fv"), 1e4, 300 * SEC, regime_mult=3.0, regime_calm_s=30, regime_fast_s=10, **kw)
    first = int(np.argmax(regime.fast))
    assert first > 1
    assert np.array_equal(plain.path[:first], regime.path[:first])
    assert not np.array_equal(plain.path, regime.path)
    assert plain.jump_count == regime.jump_count
    assert plain.fast is None and plain.fast_share(300 * SEC) == 0.0


def test_background_market_keeps_a_two_sided_book_near_fair_value():
    loop = EventLoop()
    ex = Exchange(loop, maker_fee=-100, taker_fee=300)
    fv = Fundamental(rng_for(1, "fv"), 10_000, 60 * SEC, sigma=0.5)
    agents = [LiquidityProvider(ex, fv, rng_for(1, f"lp{i}"), Link(2 * MS, 0, 500), rate=4.0) for i in range(4)]
    agents.append(NoiseTrader(ex, fv, rng_for(1, "noise"), Link(5 * MS), rate=1.0))
    for a in agents:
        a.start()

    def check():
        check_book(ex.book)
        ex.accounts.check()

    loop.hooks.append(check)
    loop.run(60 * SEC)
    top = ex.top()
    assert top.two_sided
    assert abs(top.mid - fv.value_at(loop.now)) < 10
    assert ex.trade_count > 0
