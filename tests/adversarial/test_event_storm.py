"""Stress: thin books and 10x order flow must not blow up the event count or the invariants."""

from mm.sim.runner import Episode
from tests.helpers import scenario, strategy


def test_thin_book_does_not_make_us_chase_our_own_quotes():
    # before the own-order fix this sent ~2300 orders in 30s, about 75 a second
    ep = Episode(scenario("drought", duration_s=30), strategy("fixed"), 1000, check=True)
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
