import numpy as np
import pytest

from mm.core.types import MS, SEC, Side, Tif
from mm.sim.agents.spoofer import Spoofer
from mm.sim.engine import EventLoop
from mm.sim.exchange import Exchange, Link
from mm.sim.fundamental import Fundamental


def market():
    loop = EventLoop()
    ex = Exchange(loop)
    fv = Fundamental(np.random.default_rng(0), 100.0, 10 * SEC, sigma=0.0)
    maker = ex.join(None, Link(0))
    ex.send_new(maker, 1, Side.BUY, 99, 5, Tif.GTC)
    ex.send_new(maker, 2, Side.SELL, 102, 5, Tif.GTC)
    loop.run(0)
    return loop, ex, fv, maker


def spoofer(ex, fv, fake, **kw):
    kw = {"size": 30, "qty": 3, "hold_us": 4 * MS, **kw}
    sp = Spoofer(ex, fv, np.random.default_rng(1), Link(1 * MS), rate=1.0, **kw)
    sp._side = lambda: fake
    return sp


def test_sells_into_a_bid_that_stepped_up_then_pulls_the_fake():
    loop, ex, fv, maker = market()
    sp = spoofer(ex, fv, Side.BUY)
    sp.act()
    loop.run(1 * MS)
    assert ex.top().bid == 99 and ex.top().bid_qty == 35  # only the size moved
    ex.send_new(maker, 3, Side.BUY, 100, 2, Tif.GTC)  # a maker that fell for it
    loop.run(10 * MS)
    assert (sp.spoofs, sp.strikes) == (1, 1)
    assert ex.accounts[sp.owner].position == -2  # took the new level only, never its own fake
    assert ex.top().bid == 99 and ex.top().bid_qty == 5
    assert not ex.members[sp.owner].oid_of
    assert not sp.busy


def test_buys_into_an_ask_that_stepped_down():
    loop, ex, fv, maker = market()
    sp = spoofer(ex, fv, Side.SELL)
    sp.act()
    loop.run(1 * MS)
    assert ex.top().ask == 102 and ex.top().ask_qty == 35
    ex.send_new(maker, 3, Side.SELL, 101, 4, Tif.GTC)
    loop.run(10 * MS)
    assert ex.accounts[sp.owner].position == 3
    assert ex.top().ask == 101 and ex.top().ask_qty == 1
    assert not ex.members[sp.owner].oid_of


@pytest.mark.parametrize("fake", [Side.BUY, Side.SELL])
def test_no_trade_when_nobody_steps_in(fake):
    loop, ex, fv, maker = market()
    sp = spoofer(ex, fv, fake)
    sp.act()
    loop.run(10 * MS)
    assert (sp.spoofs, sp.strikes, sp.sent) == (1, 0, 1)
    assert ex.accounts[sp.owner].volume == 0
    top = ex.top()
    assert (top.bid, top.bid_qty, top.ask, top.ask_qty) == (99, 5, 102, 5)


def test_one_spoof_at_a_time_and_needs_a_two_sided_book():
    loop, ex, fv, maker = market()
    sp = spoofer(ex, fv, Side.BUY)
    sp.act()
    sp.act()
    assert sp.spoofs == 1
    loop.run(10 * MS)
    sp.act()
    assert sp.spoofs == 2

    loop = EventLoop()
    ex = Exchange(loop)
    sp = spoofer(ex, fv, Side.BUY)
    sp.act()
    assert sp.spoofs == 0 and not sp.busy


def test_bad_params():
    _, ex, fv, _ = market()
    for kw in ({"size": 0}, {"qty": 0}, {"hold_us": -1}):
        with pytest.raises(ValueError):
            spoofer(ex, fv, Side.BUY, **kw)
