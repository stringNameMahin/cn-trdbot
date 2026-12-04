from mm.core.types import SEC, Ack, AckKind, BookTop, Fill, Side
from mm.risk.gate import Limits
from mm.risk.killswitch import KillSwitch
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


def test_strategy_sees_the_book_without_our_own_orders():
    mm, gw = maker(FixedSpread(1.0, 2))
    mm.on_market(BookTop.from_depth(0, ((99, 5), (97, 1)), ((103, 5),)), [])
    assert [x[2:4] for x in gw.log] == [(Side.BUY, 100), (Side.SELL, 102)]
    # our 100 bid and 102 ask now show up as the touch, plus someone else's 2 lots at 102
    seen = mm.without_own(BookTop.from_depth(1, ((100, 2), (99, 5)), ((102, 4), (103, 5))))
    assert (seen.bid, seen.bid_qty, seen.ask, seen.ask_qty) == (99, 5, 102, 2)
    assert seen.bid_depth == ((99, 5),)


def test_venue_own_qty_beats_the_oms_guess():
    mm, gw = maker(FixedSpread(1.0, 2))
    mm.on_market(BookTop.from_depth(0, ((99, 5),), ((103, 5),)), [])
    # move the ask: the 102 order is now pending cancel and a new one is in flight
    mm.on_market(BookTop.from_depth(0, ((99, 5),), ((104, 5),)), [])
    asks = sorted(o.price for o in mm.oms.orders.values() if o.side is Side.SELL)
    assert asks == [102, 103]
    # the venue already dropped our 102, and someone else rests 2 lots there
    snap = BookTop.from_depth(1, ((100, 2), (99, 5)), ((102, 2), (104, 5)))
    guess = mm.without_own(snap)
    exact = mm.without_own(snap, own={(Side.BUY, 100): 2})
    assert guess.ask == 104  # the OMS guess eats the other trader's 2 lots
    assert (exact.ask, exact.ask_qty) == (102, 2)
    assert exact.bid == 99


def test_feed_without_depth_is_passed_through():
    mm, _ = maker(FixedSpread(1.0, 2))
    top = BookTop(0, 99, 5, 103, 5)
    assert mm.without_own(top) is top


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


def test_vol_breaker_pulls_quotes_and_waits_out_the_pause():
    now = [0]
    gw = FakeGateway()
    ks = KillSwitch(max_drawdown=1e9, warmup=3, min_move=1.0, pause_s=2.0)
    mm = MarketMaker(FixedSpread(1.0, 2), LIMITS, gw, clock=lambda: now[0], killswitch=ks)
    calm, jumped = BookTop(0, 99, 5, 103, 5), BookTop(0, 119, 5, 123, 5)
    for t in range(5):
        now[0] = t * SEC
        mm.on_market(calm, [])
    assert [x[0] for x in gw.log] == ["new", "new"]

    now[0] = 5 * SEC
    mm.on_market(jumped, [])
    assert ks.pauses == 1
    assert gw.log[2:] == [("cancel", 1), ("cancel", 2)]
    now[0] = 6 * SEC
    mm.on_market(jumped, [])
    assert len(gw.log) == 4
    now[0] = 7 * SEC
    mm.on_market(jumped, [])
    assert [x[2:4] for x in gw.log[4:]] == [(Side.BUY, 120), (Side.SELL, 122)]
