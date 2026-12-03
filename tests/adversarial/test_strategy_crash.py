"""A strategy that dies mid-session must not take the venue or our books with it."""

from mm.sim.runner import Episode
from tests.helpers import scenario, strategy


class CrashAfter:
    def __init__(self, inner, calls):
        self.inner = inner
        self.left = calls

    def on_book(self, top, now_us):
        self.inner.on_book(top, now_us)

    def on_trade(self, trade, now_us):
        self.inner.on_trade(trade, now_us)

    def on_fill(self, fill, now_us):
        self.inner.on_fill(fill, now_us)

    def desired_quotes(self, now_us, position):
        self.left -= 1
        if self.left < 0:
            raise ZeroDivisionError("injected")
        return self.inner.desired_quotes(now_us, position)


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
