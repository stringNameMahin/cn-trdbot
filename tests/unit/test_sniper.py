import numpy as np
import pytest

from mm.core.types import MS, SEC, Side, Tif
from mm.sim.agents.sniper import Sniper
from mm.sim.engine import EventLoop
from mm.sim.exchange import Exchange, Link
from mm.sim.fundamental import Fundamental


def market(path):
    loop = EventLoop()
    ex = Exchange(loop)
    fv = Fundamental(np.random.default_rng(0), 100.0, 10 * SEC, sigma=0.0)
    fv.path = np.asarray(path, dtype=float)
    maker = ex.join(None, Link(0))
    return loop, ex, fv, maker


def sniper(ex, fv, **kw):
    kw = {"rate": 10.0, "trigger": 3.0, "shots": 2, "edge": 1.0, "max_qty": 3, **kw}
    return Sniper(ex, fv, np.random.default_rng(1), Link(200), **kw)


def test_hits_stale_asks_after_a_jump_and_nothing_else():
    path = [100.0] * 20 + [110.0] * 81  # jumps at 2 s
    loop, ex, fv, maker = market(path)
    for cid, price in enumerate((101, 105, 112), 1):
        ex.send_new(maker, cid, Side.SELL, price, 5, Tif.GTC)
    sn = sniper(ex, fv)
    sn.start()
    assert sn.jumps == 1

    loop.run(2 * SEC + 50 * MS)
    assert ex.accounts[sn.owner].position == 3  # first shot: 3 lots at 101
    loop.run(5 * SEC)
    me = ex.accounts[sn.owner]
    assert (me.position, me.volume, sn.sent) == (6, 6, 2)  # second shot: 2 more at 101, 1 at 105
    assert ex.book.best_ask() == 105 and ex.top().ask_qty == 4
    assert 112 in {o.price for o in ex.book.orders.values()}


def test_never_pays_more_than_edge_inside_the_new_value():
    loop, ex, fv, maker = market([100.0] * 20 + [110.0] * 81)
    for cid, price in enumerate((101, 109, 110), 1):
        ex.send_new(maker, cid, Side.SELL, price, 2, Tif.GTC)
    sn = sniper(ex, fv, shots=1, max_qty=10)
    sn.start()
    loop.run(5 * SEC)
    assert ex.accounts[sn.owner].position == 4
    assert ex.book.best_ask() == 110


def test_sells_into_stale_bids_on_a_drop():
    loop, ex, fv, maker = market([100.0] * 10 + [92.0] * 91)
    for cid, price in enumerate((99, 93, 92), 1):
        ex.send_new(maker, cid, Side.BUY, price, 2, Tif.GTC)
    sn = sniper(ex, fv, shots=1, max_qty=10)
    sn.start()
    loop.run(5 * SEC)
    assert ex.accounts[sn.owner].position == -4
    assert ex.book.best_bid() == 92


def test_small_moves_and_fair_quotes_are_left_alone():
    path = [100.0 + 2 * (i // 10) for i in range(101)]  # 2 ticks a second, never a 3 tick step
    loop, ex, fv, maker = market(path)
    ex.send_new(maker, 1, Side.SELL, 101, 5, Tif.GTC)
    sn = sniper(ex, fv)
    sn.start()
    loop.run(10 * SEC)
    assert sn.jumps == 0 and sn.sent == 0

    loop, ex, fv, maker = market([100.0] * 20 + [104.0] * 81)
    ex.send_new(maker, 1, Side.SELL, 104, 5, Tif.GTC)  # already at the new value
    sn = sniper(ex, fv)
    sn.start()
    loop.run(10 * SEC)
    assert sn.jumps == 1 and sn.sent == 0


def test_bad_params():
    loop, ex, fv, _ = market([100.0] * 101)
    with pytest.raises(ValueError):
        sniper(ex, fv, trigger=0)
    with pytest.raises(ValueError):
        sniper(ex, fv, shots=0)
