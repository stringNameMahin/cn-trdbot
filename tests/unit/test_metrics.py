from types import SimpleNamespace

import pytest

from mm.analytics.metrics import FillTape, max_drawdown, minute_pnl, sharpe, summarize
from mm.core.types import SEC, BookTop, Match, Side
from mm.sim.runner import Episode
from tests.helpers import scenario, strategy


class Clock:
    t = 0

    def __call__(self):
        return self.t


def top(bid, ask):
    return BookTop(0, bid, 5, ask, 5)


def test_tape_edge_and_markouts_by_hand():
    clock = Clock()
    tape = FillTape(owner=1, clock=clock, horizons_s=(1, 5, 30))
    tape.on_market(top(99, 101), [])
    # someone sells into our bid at 99 while the mid is 100
    tape.on_match(Match(99, 2, 10, 11, maker_owner=1, taker_owner=2, aggressor=Side.SELL))
    tape.on_match(Match(99, 7, 12, 13, maker_owner=3, taker_owner=2, aggressor=Side.SELL))
    assert tape.edge == pytest.approx(1.0) and tape.lots == 2

    clock.t = SEC // 2
    tape.on_market(top(97, 99), [])
    clock.t = SEC + SEC // 5
    tape.on_market(top(98, 100), [])
    tape.finish(5 * SEC)

    m = tape.markouts()
    assert m["1"] == pytest.approx(-2.0)  # mid was 98 at t = 1s
    assert m["5"] == pytest.approx(-1.0)  # and 99 at t = 5s
    assert m["30"] is None
    assert tape.marked_lots() == {"1": 2, "5": 2, "30": 0}


def test_update_exactly_at_the_horizon_counts():
    clock = Clock()
    tape = FillTape(owner=1, clock=clock, horizons_s=(1,))
    tape.on_market(top(99, 101), [])
    tape.on_match(Match(99, 1, 10, 11, 1, 2, Side.SELL))
    clock.t = SEC
    tape.on_market(top(102, 104), [])
    tape.finish(2 * SEC)
    assert tape.markouts()["1"] == pytest.approx(3.0)


def test_tape_counts_us_as_taker_too():
    tape = FillTape(owner=1, clock=Clock(), horizons_s=(1,))
    tape.on_market(top(99, 101), [])
    tape.on_match(Match(101, 1, 10, 11, maker_owner=2, taker_owner=1, aggressor=Side.BUY))
    assert tape.edge == pytest.approx(-1.0)


def test_tape_ignores_one_sided_books_and_fills_before_any_mid():
    clock = Clock()
    tape = FillTape(owner=1, clock=clock, horizons_s=(1,))
    tape.on_match(Match(99, 1, 10, 11, 1, 2, Side.SELL))
    assert tape.lots == 0
    tape.on_market(top(99, 101), [])
    tape.on_match(Match(99, 1, 10, 11, 1, 2, Side.SELL))
    clock.t = 2 * SEC
    tape.on_market(BookTop(0, None, 0, 101, 5), [])
    tape.finish(3 * SEC)
    assert tape.markouts()["1"] == pytest.approx(0.0)


def test_true_markouts_use_the_hidden_value_not_the_mid():
    clock = Clock()
    value = {0: 100.0, SEC: 100.5, 5 * SEC: 99.0}
    tape = FillTape(owner=1, clock=clock, horizons_s=(1, 5, 30), truth=value.__getitem__)
    tape.on_market(top(99, 101), [])
    tape.on_match(Match(99, 2, 10, 11, 1, 2, Side.SELL))
    # our bid was the touch, so the fill alone drops the mid
    tape.on_market(top(97, 101), [])
    tape.finish(5 * SEC)
    assert tape.markouts()["1"] == pytest.approx(-1.0)
    assert tape.true_edge == pytest.approx(1.0)
    assert tape.true_markouts() == {"1": pytest.approx(0.5), "5": pytest.approx(-1.0), "30": None}
    assert tape.true_marked_lots() == {"1": 2, "5": 2, "30": 0}


def test_true_side_counts_fills_before_any_mid():
    value = {0: 50.0, SEC: 48.0}
    tape = FillTape(owner=1, clock=Clock(), horizons_s=(1,), truth=value.__getitem__)
    # we sell 3 lots at 49 as the taker, then the value drops 2 ticks, which is good for a seller
    tape.on_match(Match(49, 3, 10, 11, maker_owner=2, taker_owner=1, aggressor=Side.SELL))
    tape.finish(SEC)
    assert tape.lots == 0 and tape.true_lots == 3
    assert tape.true_edge == pytest.approx(-1.0) and tape.true_markouts()["1"] == pytest.approx(2.0)


def test_no_truth_means_no_true_numbers():
    tape = FillTape(owner=1, clock=Clock(), horizons_s=(1,))
    tape.on_market(top(99, 101), [])
    tape.on_match(Match(99, 1, 10, 11, 1, 2, Side.SELL))
    tape.finish(SEC)
    assert tape.true_edge is None and tape.true_markouts() == {"1": None}


def test_drawdown_starts_from_zero():
    assert max_drawdown([5, 3, 8, 2, 4]) == 6
    assert max_drawdown([-1, -3, -2]) == 3
    assert max_drawdown([]) == 0


def test_minute_pnl_and_sharpe():
    assert minute_pnl([1, 2, 3, 5, 6], per_minute=2) == [2, 3]
    assert minute_pnl(list(range(1, 60))) == []
    assert sharpe([1.0]) is None
    assert sharpe([2.0, 2.0]) is None
    assert sharpe([1.0, 3.0]) == pytest.approx(2 / 2**0.5)


def fake(sc, st, pnl, volume, mo5, inc):
    return SimpleNamespace(
        scenario=sc, strategy=st, pnl=pnl, minute_pnl=inc, max_drawdown=1.0, inv_std=2.0,
        max_abs_position=3, fills=4, edge=float(volume), volume=volume, halted=False,
        markouts={"1": None, "5": mo5, "30": None}, marked_lots={"1": 0, "5": volume, "30": 0},
        true_edge=volume / 2, true_markouts={"1": None, "5": mo5 / 2, "30": None}, true_marked_lots={"1": 0, "5": volume, "30": 0},
    )


def test_summary_pools_and_weights():
    rows = summarize([
        fake("calm", "glft", 10, 1, -1.0, [1.0, 2.0]),
        fake("calm", "glft", 20, 3, -3.0, [3.0]),
        fake("calm", "fixed", 5, 2, 0.0, []),
    ])
    assert [(r["scenario"], r["strategy"], r["n"]) for r in rows] == [("calm", "glft", 2), ("calm", "fixed", 1)]
    g = rows[0]
    assert g["pnl_mean"] == 15
    assert g["markout_5s"] == pytest.approx(-2.5)
    assert g["markout_1s"] is None
    assert g["true_markout_5s"] == pytest.approx(-1.25)
    # lot weighted: (1*1 + 3*3) / 4, not the plain mean of 2
    assert g["edge"] == pytest.approx(2.5) and g["true_edge"] == pytest.approx(1.25)
    assert g["sharpe_1m"] == pytest.approx(sharpe([1.0, 2.0, 3.0]))
    assert rows[1]["pnl_std"] == 0.0


def test_tape_sees_every_lot_we_trade():
    ep = Episode(scenario("toxic", duration_s=60), strategy("glft"), 1000)
    res = ep.run()
    assert res.volume > 0 and ep.tape.lots == res.volume
    assert all(n <= res.volume for n in res.marked_lots.values())
    assert ep.tape.true_lots == res.volume and res.true_edge is not None
