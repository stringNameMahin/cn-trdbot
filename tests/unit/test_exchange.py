import numpy as np
import pytest

from mm.core.types import AckKind, Side, Tif
from mm.sim.engine import EventLoop
from mm.sim.exchange import Exchange, Link


class Recorder:
    def __init__(self, loop):
        self.loop = loop
        self.acks, self.fills, self.md = [], [], []

    def on_ack(self, ack):
        self.acks.append((self.loop.now, ack))

    def on_fill(self, fill):
        self.fills.append((self.loop.now, fill))

    def on_market(self, top, trades, own=None):
        self.md.append((self.loop.now, top, trades))


def setup(maker_fee=0, taker_fee=0):
    loop = EventLoop()
    ex = Exchange(loop, maker_fee, taker_fee)
    return loop, ex


def test_event_loop_orders_ties_by_schedule_order():
    loop, seen = EventLoop(), []
    loop.at(5, seen.append, "b")
    loop.at(3, seen.append, "a")
    loop.at(5, seen.append, "c")
    loop.run(10)
    assert seen == ["a", "b", "c"] and loop.now == 10
    with pytest.raises(ValueError):
        loop.at(9, seen.append, "late")


def test_order_and_ack_latency():
    loop, ex = setup()
    rec = Recorder(loop)
    a = ex.join(rec, Link(latency_us=100))
    ex.send_new(a, 1, Side.BUY, 100, 5, Tif.GTC)
    loop.run(1_000)
    assert [(t, k.kind) for t, k in rec.acks] == [(200, AckKind.ACCEPTED)]
    assert ex.book.best_bid() == 100


def test_fill_reaches_both_sides_and_fees_settle():
    loop, ex = setup(maker_fee=-100, taker_fee=300)
    maker, taker = Recorder(loop), Recorder(loop)
    m = ex.join(maker, Link(10))
    t = ex.join(taker, Link(50))
    ex.send_new(m, 1, Side.SELL, 100, 5, Tif.GTC)
    loop.run(20)
    ex.send_new(t, 7, Side.BUY, 100, 3, Tif.IOC)
    loop.run(1_000)

    (_, mf), = maker.fills
    (_, tf), = taker.fills
    assert (mf.oid, mf.side, mf.qty, mf.maker, mf.fee) == (1, Side.SELL, 3, True, -300)
    assert (tf.oid, tf.side, tf.qty, tf.maker, tf.fee) == (7, Side.BUY, 3, False, 900)
    assert ex.accounts[m].position == -3 and ex.accounts[t].position == 3
    assert ex.accounts.fee_income == 600
    ex.accounts.check()


def test_market_data_only_to_subscribers_after_md_latency():
    loop, ex = setup()
    sub = Recorder(loop)
    ex.join(sub, Link(latency_us=10, md_latency_us=30), subscribe=True)
    quiet = Recorder(loop)
    q = ex.join(quiet, Link(10))
    ex.send_new(q, 1, Side.BUY, 99, 2, Tif.GTC)
    loop.run(1_000)
    assert len(sub.md) == 1 and quiet.md == []
    t, top, trades = sub.md[0]
    assert t == 40 and top.bid == 99 and trades == []


def test_jitter_never_reorders_a_channel():
    loop, ex = setup()
    rec = Recorder(loop)
    a = ex.join(rec, Link(latency_us=5, jitter_us=1_000), rng=np.random.default_rng(1))
    for cid in range(1, 50):
        ex.send_new(a, cid, Side.BUY, 100 - cid % 5, 1, Tif.GTC)
    loop.run(100_000)
    assert [ack.oid for _, ack in rec.acks] == list(range(1, 50))


def test_cancel_and_cancel_reject():
    loop, ex = setup()
    rec = Recorder(loop)
    a = ex.join(rec, Link(10))
    ex.send_new(a, 1, Side.BUY, 100, 4, Tif.GTC)
    ex.send_cancel(a, 1)
    ex.send_cancel(a, 1)
    loop.run(1_000)
    kinds = [(ack.kind, ack.qty) for _, ack in rec.acks]
    assert kinds == [(AckKind.ACCEPTED, 0), (AckKind.CANCELLED, 4), (AckKind.CANCEL_REJECTED, 0)]
    assert len(ex.book) == 0


def test_self_trade_prevention_acks_the_resting_owner():
    loop, ex = setup()
    rec = Recorder(loop)
    a = ex.join(rec, Link(10))
    ex.send_new(a, 1, Side.SELL, 100, 2, Tif.GTC)
    ex.send_new(a, 2, Side.BUY, 100, 1, Tif.GTC)
    loop.run(1_000)
    acks = [(ack.oid, ack.kind) for _, ack in rec.acks]
    assert (1, AckKind.CANCELLED) in acks and rec.fills == []
    assert ex.book.best_bid() == 100 and ex.book.best_ask() is None


def test_digest_depends_on_history():
    def run(price):
        loop, ex = setup()
        a = ex.join(None, Link(10))
        ex.send_new(a, 1, Side.BUY, price, 1, Tif.GTC)
        loop.run(100)
        return ex.digest()

    assert run(100) == run(100)
    assert run(100) != run(101)
