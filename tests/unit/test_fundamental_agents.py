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
