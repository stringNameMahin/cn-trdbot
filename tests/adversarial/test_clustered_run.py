import numpy as np

from mm.core.types import SEC
from mm.sim.agents.informed import InformedTrader
from mm.sim.agents.noise import NoiseTrader
from mm.sim.runner import Episode
from tests.helpers import scenario, strategy


def test_clustered_run_keeps_invariants_and_takers_come_in_bursts():
    ep = Episode(scenario("clustered", duration_s=120), strategy("glft_tox"), 1001, check=True)
    m = ep.market
    takers = [a for a in m.agents if isinstance(a, (InformedTrader, NoiseTrader))]
    assert takers and all(a.excite >= 0.5 for a in takers)
    owners = {a.owner for a in takers}
    first_print = {}

    def watch(x):
        if x.taker_owner in owners:
            first_print.setdefault(x.taker_oid, m.loop.now)

    m.ex.match_taps.append(watch)
    res = ep.run()
    assert ep.checker.calls == res.events
    assert not (res.error or "").startswith("strategy error")

    per_second = np.bincount(np.array(list(first_print.values())) // SEC, minlength=120)[:120]
    assert per_second.var() / per_second.mean() > 1.6  # ~1.3 for the same flow without clustering
