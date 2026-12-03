import pytest

from mm.accounting.ledger import Accounts, Ledger, mid_mark, tick_mark
from mm.core.invariants import InvariantError
from mm.core.types import CASH_SCALE, Match, Side


def test_worked_example_long():
    led = Ledger()
    led.apply(Side.BUY, 100, 3, 30)
    led.apply(Side.BUY, 102, 2, 20)
    led.apply(Side.SELL, 105, 4, 40)
    assert led.position == 1
    assert led.cash == -84_090
    assert led.realized == 18_000
    assert led.fees == 90
    mark = tick_mark(104)
    assert led.unrealized(mark) == 2_000
    assert led.equity(mark) == 19_910 == led.realized + led.unrealized(mark) - led.fees


def test_short_then_flip_long():
    led = Ledger()
    led.apply(Side.SELL, 100, 2, 0)
    led.apply(Side.BUY, 98, 5, 0)
    assert led.realized == 2 * 2 * CASH_SCALE
    assert led.position == 3
    assert led.unrealized(tick_mark(99)) == 3 * CASH_SCALE


def test_half_tick_mid_is_exact():
    assert mid_mark(100, 101) == 100_500
    led = Ledger()
    led.apply(Side.BUY, 100, 1, 0)
    assert led.equity(mid_mark(100, 101)) == 500


def test_settle_moves_cash_between_accounts_and_fees_to_venue():
    acc = Accounts()
    acc.open(1)
    acc.open(2)
    m = Match(price=100, qty=3, maker_oid=1, taker_oid=2, maker_owner=1, taker_owner=2, aggressor=Side.BUY)
    maker_fee, taker_fee = acc.settle(m, maker_rate=-100, taker_rate=300)
    assert (maker_fee, taker_fee) == (-300, 900)
    assert acc[1].position == -3 and acc[2].position == 3
    assert acc.fee_income == 600
    acc.check()


def test_check_catches_a_broken_ledger():
    acc = Accounts()
    acc.open(1).apply(Side.BUY, 100, 1, 0)
    with pytest.raises(InvariantError):
        acc.check()


def test_duplicate_account():
    acc = Accounts()
    acc.open(1)
    with pytest.raises(ValueError):
        acc.open(1)
