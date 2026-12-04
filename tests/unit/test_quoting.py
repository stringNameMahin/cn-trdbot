import math

import pytest
from hypothesis import assume, given
from hypothesis import strategies as st

from mm.core.types import BookTop, Quote, QuoteIntent, Side, Tif
from mm.risk.gate import Block, Limits, RiskGate
from mm.risk.oms import OrderManager
from mm.strategy.quoting import QuoteManager, round_quotes

LIMITS = Limits(max_position=20, soft_position=15, max_order_qty=5, collar=10, max_open_orders=6)


class FakeGateway:
    def __init__(self):
        self.log = []

    def submit(self, cid, side, price, qty, tif):
        self.log.append(("new", cid, side, price, qty))

    def cancel(self, cid):
        self.log.append(("cancel", cid))


def manager():
    oms = OrderManager()
    gw = FakeGateway()
    return QuoteManager(oms, RiskGate(LIMITS, oms), gw), oms, gw


@given(
    st.floats(5, 1000),
    st.floats(0, 20),
    st.floats(0, 20),
    st.integers(1, 1000),
    st.integers(1, 30),
)
def test_rounding_is_conservative_and_never_crosses(fair, bid_off, ask_off, bid_px, width):
    top = BookTop(0, bid_px, 1, bid_px + width, 1)
    bid, ask = round_quotes(fair, bid_off, ask_off, top)
    assert ask >= math.ceil(fair + ask_off) and ask > top.bid
    if bid is not None:
        assert bid < ask and bid < top.ask
        assert bid <= fair - bid_off


@given(st.integers(2, 1000), st.floats(-5, 5), st.floats(-5, 5))
def test_rounding_with_negative_offsets_still_gives_bid_below_ask(fair, bid_off, ask_off):
    assume(bid_off + ask_off >= -10)
    bid, ask = round_quotes(float(fair), bid_off, ask_off, BookTop(0, None, 0, None, 0))
    assert bid is None or bid < ask


def test_rounding_examples():
    top = BookTop(0, 99, 1, 102, 1)
    assert round_quotes(100.5, 1.0, 1.0, top) == (99, 102)
    assert round_quotes(100.0, 0.0, 0.0, top) == (99, 101)
    # quotes skewed through each other get re-centred (found by hypothesis)
    assert round_quotes(2.0, 0.0, -2.0, BookTop(0, None, 0, None, 0)) == (None, 2)
    assert round_quotes(100.0, -3.0, 1.0, BookTop(0, None, 0, None, 0)) == (101, 103)
    # post-only clamp against the far touch
    assert round_quotes(105.0, 0.5, 0.5, top) == (101, 106)
    # skewed down past the 1-tick floor, nothing can be placed
    assert round_quotes(1.0, 5.0, -5.0, BookTop(0, None, 0, None, 0)) == (None, None)


def test_first_update_sends_both_sides():
    qm, oms, gw = manager()
    qm.update(QuoteIntent(Quote(99, 2), Quote(101, 2), 100.0), 0)
    assert [x[2:] for x in gw.log] == [(Side.BUY, 99, 2), (Side.SELL, 101, 2)]
    assert all(o.tif is Tif.POST for o in oms.orders.values())


def test_same_quotes_do_nothing():
    qm, _, gw = manager()
    intent = QuoteIntent(Quote(99, 2), Quote(101, 2), 100.0)
    qm.update(intent, 0)
    qm.update(intent, 1)
    assert len(gw.log) == 2


def test_price_change_is_cancel_then_new():
    qm, oms, gw = manager()
    qm.update(QuoteIntent(Quote(99, 2), Quote(101, 2), 100.0), 0)
    qm.update(QuoteIntent(Quote(98, 2), Quote(101, 2), 100.0), 1)
    assert gw.log[2:] == [("cancel", 1), ("new", 3, Side.BUY, 98, 2)]


def test_tolerance_keeps_less_aggressive_orders_only():
    oms = OrderManager()
    gw = FakeGateway()
    qm = QuoteManager(oms, RiskGate(LIMITS, oms), gw, tolerance=1)
    qm.update(QuoteIntent(Quote(99, 2), Quote(101, 2), 100.0), 0)
    # want one tick tighter: resting orders are one tick behind, keep them
    qm.update(QuoteIntent(Quote(100, 2), Quote(101, 2), 100.5), 1)
    assert len(gw.log) == 2
    # want one tick wider: resting bid would be more aggressive than asked, replace it
    qm.update(QuoteIntent(Quote(98, 2), Quote(101, 2), 99.5), 2)
    assert gw.log[2:] == [("cancel", 1), ("new", 3, Side.BUY, 98, 2)]
    # two ticks behind is past the tolerance
    qm.update(QuoteIntent(Quote(100, 2), Quote(101, 2), 100.5), 3)
    assert gw.log[4:] == [("cancel", 3), ("new", 4, Side.BUY, 100, 2)]


def test_dropping_a_side_cancels_it():
    qm, _, gw = manager()
    qm.update(QuoteIntent(Quote(99, 2), Quote(101, 2), 100.0), 0)
    qm.update(QuoteIntent(None, Quote(101, 2), 100.0), 1)
    assert gw.log[2:] == [("cancel", 1)]


def test_gate_block_means_no_order():
    qm, _, gw = manager()
    qm.update(QuoteIntent(Quote(80, 2), None, 100.0), 0)
    assert gw.log == []
    qm.update(QuoteIntent(Quote(99, 2), None, None), 0)
    assert gw.log == []


@pytest.mark.parametrize("q, shut", [(LIMITS.soft_position, 1), (-LIMITS.soft_position, 2)])
def test_soft_limit_pulls_a_resting_order_on_the_side_it_shuts(q, shut):
    qm, oms, gw = manager()
    intent = QuoteIntent(Quote(99, 2), Quote(101, 2), 100.0)
    qm.update(intent, 0)
    oms.position = q
    qm.update(intent, 1)
    assert gw.log[2:] == [("cancel", shut)]
    assert qm.gate.blocks == {Block.SOFT_LIMIT: 1}


def test_cancel_all():
    qm, oms, gw = manager()
    qm.update(QuoteIntent(Quote(99, 2), Quote(101, 2), 100.0), 0)
    qm.cancel_all()
    assert sorted(x[1] for x in gw.log if x[0] == "cancel") == [1, 2]
    assert oms.working(Side.BUY) == [] and oms.working(Side.SELL) == []
