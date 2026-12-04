import pytest

from mm.core.types import SEC
from mm.sim.runner import Episode
from tests.helpers import scenario, strategy


@pytest.mark.parametrize("name", ["fixed", "glft", "glft_tox"])
def test_quoting_with_fair_value_stuck_at_the_one_tick_floor(name):
    sc = scenario("calm", duration_s=120, start_price=10)
    sc["fundamental"]["drift"] = -0.25
    ep = Episode(sc, strategy(name), 1, check=True)
    fv = ep.market.fv
    res = ep.run()
    assert sum(fv.value_at(t * SEC) <= 1.0 for t in range(121)) > 30
    assert ep.checker.calls == res.events
    assert res.error is None and res.blocks == {}
