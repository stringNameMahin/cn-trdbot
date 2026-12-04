"""A strategy that dies mid-session must not take the venue or our books with it."""

import pytest

from mm.core.invariants import InvariantError
from mm.core.types import Match, Quote, QuoteIntent, Side, Tif
from mm.sim.runner import Episode
from tests.helpers import scenario, strategy


class CrashAfter:
    def __init__(self, inner, calls, fault="raise"):
        self.inner = inner
        self.left = calls
        self.fault = fault

    def _tick(self, where):
        if where == self.fault.split(":")[0] and self.left < 0:
            raise ZeroDivisionError("injected")

    def on_book(self, top, now_us):
        self._tick("on_book")
        self.inner.on_book(top, now_us)

    def on_trade(self, trade, now_us):
        self._tick("on_trade")
        self.inner.on_trade(trade, now_us)

    def on_fill(self, fill, now_us):
        self._tick("on_fill")
        self.inner.on_fill(fill, now_us)

    def desired_quotes(self, now_us, position):
        self.left -= 1
        intent = self.inner.desired_quotes(now_us, position)
        if self.left >= 0:
            return intent
        if self.fault == "raise":
            raise ZeroDivisionError("injected")
        if self.fault == "none":
            return None
        bid = intent.bid or Quote(1, 1)
        if self.fault == "nan":
            return QuoteIntent(Quote(float("nan"), bid.qty), intent.ask, intent.fair)
        if self.fault == "half_tick":
            return QuoteIntent(Quote(bid.price + 0.5, bid.qty), intent.ask, intent.fair)
        if self.fault == "no_price":
            return QuoteIntent(Quote(None, bid.qty), intent.ask, intent.fair)
        return intent


def test_crash_halts_cancels_and_episode_finishes():
    ep = Episode(scenario("calm", duration_s=60), strategy("fixed"), 11, check=True)
    ep.mm.strategy = CrashAfter(ep.mm.strategy, 200)
    res = ep.run()

    assert res.halted and "injected" in res.error
    assert ep.mm.oms.orders == {}
    assert ep.market.ex.members[ep.owner].oid_of == {}
    assert len(res.equity) == 60
    sent = ep.mm.quotes.sent
    assert sent > 0 and ep.mm.decisions == 200


@pytest.mark.parametrize("fault", ["none", "nan", "half_tick", "no_price", "on_book", "on_trade", "on_fill"])
def test_any_bad_strategy_output_halts_cleanly(fault):
    ep = Episode(scenario("calm", duration_s=60), strategy("fixed", half_spread=1.5), 11, check=True)
    ep.mm.strategy = CrashAfter(ep.mm.strategy, 200, fault)
    res = ep.run()

    assert res.halted and res.error.startswith("strategy error")
    assert ep.mm.oms.orders == {}
    assert ep.market.ex.members[ep.owner].oid_of == {}
    assert ep.checker.calls == res.events
    assert len(res.equity) == 60


def test_checker_catches_us_taking_liquidity():
    ep = Episode(scenario("calm", duration_s=5), strategy("fixed"), 11, check=True)
    with pytest.raises(InvariantError, match="took liquidity"):
        ep.checker.on_match(Match(100, 1, 7, 8, ep.owner + 1, ep.owner, Side.BUY))
    ep.checker.on_match(Match(100, 1, 7, 8, ep.owner, ep.owner + 1, Side.SELL))

    # and in a real run: send plain limit orders instead of post-only and one of them crosses
    ep = Episode(scenario("jump", duration_s=60), strategy("fixed", half_spread=1.5), 1000, check=True)
    ep.mm.quotes.tif = Tif.GTC
    with pytest.raises(InvariantError, match="took liquidity"):
        ep.run()
