import pytest

from mm.core.types import Ack, AckKind, Fill, Side, Tif
from mm.risk.oms import OmsError, OrderManager, State


def ack(oid, kind, qty=0):
    return Ack(0, oid, kind, None, qty)


def fill(oid, side, qty, price=100):
    return Fill(0, oid, side, price, qty, True, 0)


def test_new_ack_and_full_fill():
    oms = OrderManager()
    o = oms.new(Side.BUY, 100, 5, Tif.POST, 0)
    assert o.state is State.PENDING_NEW and oms.exposure[Side.BUY] == 5
    oms.on_ack(ack(o.oid, AckKind.ACCEPTED))
    assert o.state is State.LIVE
    oms.on_fill(fill(o.oid, Side.BUY, 2))
    assert oms.position == 2 and oms.exposure[Side.BUY] == 3
    oms.on_fill(fill(o.oid, Side.BUY, 3))
    assert o.state is State.FILLED and o.oid not in oms.orders
    assert oms.position == 5 and oms.exposure[Side.BUY] == 0


def test_fill_while_cancel_is_pending():
    oms = OrderManager()
    o = oms.new(Side.SELL, 101, 4, Tif.POST, 0)
    oms.on_ack(ack(o.oid, AckKind.ACCEPTED))
    assert oms.request_cancel(o.oid)
    assert oms.exposure[Side.SELL] == 4
    oms.on_fill(fill(o.oid, Side.SELL, 1))
    assert o.state is State.PENDING_CANCEL
    oms.on_ack(ack(o.oid, AckKind.CANCELLED, 3))
    assert o.state is State.CANCELLED
    assert oms.position == -1 and oms.exposure[Side.SELL] == 0
    oms.check()


def test_cancel_reject_after_fill_is_ignored():
    oms = OrderManager()
    o = oms.new(Side.BUY, 100, 1, Tif.POST, 0)
    oms.on_ack(ack(o.oid, AckKind.ACCEPTED))
    oms.request_cancel(o.oid)
    oms.on_fill(fill(o.oid, Side.BUY, 1))
    oms.on_ack(ack(o.oid, AckKind.CANCEL_REJECTED))
    assert oms.late_cancel_rejects == 1 and oms.position == 1


def test_cancel_reject_on_live_order_goes_back_to_live():
    oms = OrderManager()
    o = oms.new(Side.BUY, 100, 1, Tif.POST, 0)
    oms.request_cancel(o.oid)
    oms.on_ack(ack(o.oid, AckKind.ACCEPTED))
    assert o.state is State.PENDING_CANCEL and o.acked
    oms.on_ack(ack(o.oid, AckKind.CANCEL_REJECTED))
    assert o.state is State.LIVE


def test_reject_releases_exposure():
    oms = OrderManager()
    o = oms.new(Side.BUY, 100, 3, Tif.POST, 0)
    oms.on_ack(ack(o.oid, AckKind.REJECTED))
    assert o.state is State.REJECTED and oms.exposure[Side.BUY] == 0


def test_reject_after_accept_raises_even_with_a_cancel_pending():
    oms = OrderManager()
    a = oms.new(Side.BUY, 100, 3, Tif.POST, 0)
    oms.on_ack(ack(a.oid, AckKind.ACCEPTED))
    with pytest.raises(OmsError):
        oms.on_ack(ack(a.oid, AckKind.REJECTED))
    b = oms.new(Side.BUY, 99, 2, Tif.POST, 0)
    oms.on_ack(ack(b.oid, AckKind.ACCEPTED))
    oms.request_cancel(b.oid)
    with pytest.raises(OmsError, match="after it was accepted"):
        oms.on_ack(ack(b.oid, AckKind.REJECTED))
    assert oms.exposure[Side.BUY] == 5
    # never accepted, so a reject with a cancel pending is fine
    c = oms.new(Side.BUY, 98, 1, Tif.POST, 0)
    oms.request_cancel(c.oid)
    oms.on_ack(ack(c.oid, AckKind.REJECTED))
    assert c.state is State.REJECTED and oms.exposure[Side.BUY] == 5


def test_terminal_orders_take_no_more_messages():
    oms = OrderManager()
    o = oms.new(Side.BUY, 100, 1, Tif.POST, 0)
    oms.on_ack(ack(o.oid, AckKind.ACCEPTED))
    oms.on_fill(fill(o.oid, Side.BUY, 1))
    with pytest.raises(OmsError):
        oms.on_fill(fill(o.oid, Side.BUY, 1))
    with pytest.raises(OmsError):
        oms.on_ack(ack(o.oid, AckKind.CANCELLED))


def test_bad_messages_raise():
    oms = OrderManager()
    o = oms.new(Side.BUY, 100, 2, Tif.POST, 0)
    oms.on_ack(ack(o.oid, AckKind.ACCEPTED))
    with pytest.raises(OmsError):
        oms.on_ack(ack(o.oid, AckKind.ACCEPTED))
    with pytest.raises(OmsError):
        oms.on_fill(fill(o.oid, Side.BUY, 3))
    with pytest.raises(OmsError):
        oms.on_fill(fill(o.oid, Side.SELL, 1))


def test_cancel_request_only_from_open_states():
    oms = OrderManager()
    o = oms.new(Side.BUY, 100, 2, Tif.POST, 0)
    assert oms.request_cancel(o.oid)
    assert not oms.request_cancel(o.oid)
    assert not oms.request_cancel(999)
    assert oms.working(Side.BUY) == []
