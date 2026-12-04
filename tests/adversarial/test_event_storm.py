"""Stress: thin books and 10x order flow must not blow up the event count or the invariants."""

import pytest

from mm.sim.runner import Episode
from tests.helpers import scenario, strategy


@pytest.mark.parametrize("half_spread", [1.5, 4.0])
def test_thin_book_does_not_make_us_chase_our_own_quotes(half_spread):
    # first bug: ~2300 orders in 30s at 1.5 ticks (own quotes read as liquidity).
    # second: ~1300 at 4 ticks, when guessing our own size ate someone else's at a shared price
    ep = Episode(scenario("drought", duration_s=30), strategy("fixed", half_spread=half_spread), 1000, check=True)
    res = ep.run()
    assert ep.mm.quotes.sent < 300
    assert res.events < 20_000


def test_ten_x_flow_keeps_invariants():
    sc = scenario("calm", duration_s=20)
    for a in sc["agents"]:
        lo, hi = a["rate"]
        a["rate"] = [lo * 10, hi * 10]
    ep = Episode(sc, strategy("fixed"), 5, check=True)
    res = ep.run()
    assert ep.checker.calls == res.events
    assert not res.halted
