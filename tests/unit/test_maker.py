from mm.core.types import Ack, AckKind, BookTop, Fill, Side
from mm.risk.gate import Limits
from mm.strategy.baselines import FixedSpread
from mm.strategy.maker import MarketMaker
from tests.unit.test_quoting import FakeGateway

LIMITS = Limits(max_position=20, soft_position=15, max_order_qty=5, collar=10, max_open_orders=6)


class Exploding(FixedSpread):
    def __init__(self, after):
        super().__init__(1.0, 2)
        self.calls = 0
        self.after = after

    def desired_quotes(self, now_us, position):
        self.calls += 1
        if self.calls > self.after:
            raise RuntimeError("boom")
        return super().desired_quotes(now_us, position)


def maker(strategy):
    gw = FakeGateway()
    return MarketMaker(strategy, LIMITS, gw, clock=lambda: 0), gw


def test_fixed_spread_quotes_around_mid():
    mm, gw = maker(FixedSpread(1.0, 2))
    mm.on_market(BookTop(0, 99, 5, 103, 5), [])
    assert [x[2:4] for x in gw.log] == [(Side.BUY, 100), (Side.SELL, 102)]


def test_one_sided_book_widens_from_last_fair():
    s = FixedSpread(1.0, 2)
    s.on_book(BookTop(0, 99, 5, 101, 5), 0)
    s.on_book(BookTop(0, None, 0, 101, 5), 0)
    q = s.desired_quotes(0, 0)
    assert (q.bid.price, q.ask.price) == (98, 102)


def test_no_quotes_before_any_two_sided_book():
    mm, gw = maker(FixedSpread(1.0, 2))
    mm.on_market(BookTop(0, None, 0, 101, 5), [])
    assert gw.log == []


def test_strategy_crash_halts_and_pulls_everything():
    mm, gw = maker(Exploding(after=1))
    mm.on_market(BookTop(0, 99, 5, 103, 5), [])
    assert len(gw.log) == 2
    mm.on_market(BookTop(0, 98, 5, 103, 5), [])
    assert mm.halted and "boom" in mm.error
    assert sorted(x[1] for x in gw.log if x[0] == "cancel") == [1, 2]

    n = len(gw.log)
    mm.on_market(BookTop(0, 90, 5, 110, 5), [])
    assert len(gw.log) == n

    # venue messages still update our books after the halt
    mm.on_ack(Ack(0, 1, AckKind.ACCEPTED))
    mm.on_fill(Fill(0, 1, Side.BUY, 100, 2, True, 0))
    assert mm.oms.position == 2 and mm.ledger.position == 2
    assert len(gw.log) == n
