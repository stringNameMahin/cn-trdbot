import pytest

from mm.core.types import Ack, AckKind, Fill, Side, Tif
from mm.risk.gate import Block, Limits, RiskGate
from mm.risk.oms import OrderManager

LIMITS = Limits(max_position=10, soft_position=8, max_order_qty=5, collar=20, max_open_orders=4)


def gate():
    oms = OrderManager()
    return RiskGate(LIMITS, oms), oms


def test_accepts_a_normal_quote():
    g, _ = gate()
    assert g.check(Side.BUY, 99, 5, 100.0) is None


def test_basic_blocks():
    g, _ = gate()
    assert g.check(Side.BUY, 99, 6, 100.0) is Block.SIZE
    assert g.check(Side.BUY, 99, 0, 100.0) is Block.SIZE
    assert g.check(Side.BUY, 79, 1, 100.0) is Block.COLLAR
    assert g.check(Side.BUY, 99, 1, None) is Block.COLLAR
    g.halted = True
    assert g.check(Side.BUY, 99, 1, 100.0) is Block.HALTED
    assert g.blocks[Block.SIZE] == 2


def test_pending_orders_count_toward_position():
    g, oms = gate()
    oms.new(Side.BUY, 99, 5, Tif.POST, 0)
    o = oms.new(Side.BUY, 98, 5, Tif.POST, 0)
    assert g.check(Side.BUY, 97, 1, 100.0) is Block.POSITION
    oms.request_cancel(o.oid)
    # still pending cancel, so it can still fill
    assert g.check(Side.BUY, 97, 1, 100.0) is Block.POSITION
    oms.on_ack(Ack(0, o.oid, AckKind.CANCELLED, None, 5))
    assert g.check(Side.BUY, 97, 1, 100.0) is None
    assert g.worst_case() == (5, 0)


def test_soft_limit_only_allows_the_reducing_side():
    g, oms = gate()
    o = oms.new(Side.BUY, 99, 5, Tif.POST, 0)
    oms.on_fill(Fill(0, o.oid, Side.BUY, 99, 5, True, 0))
    o = oms.new(Side.BUY, 99, 3, Tif.POST, 0)
    oms.on_fill(Fill(0, o.oid, Side.BUY, 99, 3, True, 0))
    assert oms.position == 8
    assert g.check(Side.BUY, 99, 1, 100.0) is Block.SOFT_LIMIT
    assert g.check(Side.SELL, 101, 5, 100.0) is None


def test_open_order_cap():
    g, oms = gate()
    for _ in range(4):
        oms.new(Side.SELL, 101, 1, Tif.POST, 0)
    assert g.check(Side.BUY, 99, 1, 100.0) is Block.OPEN_ORDERS


def test_limits_validation():
    with pytest.raises(ValueError):
        Limits(max_position=5, soft_position=6, max_order_qty=1, collar=1, max_open_orders=1)
    with pytest.raises(ValueError):
        Limits(max_position=5, soft_position=5, max_order_qty=6, collar=1, max_open_orders=1)


def test_ints_only_and_a_real_fair_value():
    g, _ = gate()
    assert g.check(Side.BUY, float("nan"), 1, 100.0) is Block.PRICE
    assert g.check(Side.BUY, 99.5, 1, 100.0) is Block.PRICE
    assert g.check(Side.BUY, 99.0, 1, 100.0) is Block.PRICE
    assert g.check(Side.BUY, 99, 1.0, 100.0) is Block.SIZE
    assert g.check(Side.BUY, 99, True, 100.0) is Block.SIZE
    assert g.check(Side.BUY, 99, 1, float("nan")) is Block.COLLAR
    assert g.check(Side.BUY, 99, 1, float("inf")) is Block.COLLAR
