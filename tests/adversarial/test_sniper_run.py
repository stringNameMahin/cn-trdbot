from mm.sim.agents.sniper import Sniper
from mm.sim.runner import Episode
from tests.helpers import scenario, strategy


def test_sniper_only_takes_stale_quotes_and_invariants_hold():
    ep = Episode(scenario("sniper", duration_s=120), strategy("glft_tox"), 1001, check=True)
    m = ep.market
    sn = next(a for a in m.agents if isinstance(a, Sniper))
    took = []

    def watch(x):
        if x.taker_owner == sn.owner:
            v = m.fv.value_at(m.loop.now)
            took.append(int(x.aggressor) * (v - x.price))

    m.ex.match_taps.append(watch)
    res = ep.run()
    assert ep.checker.calls == res.events
    assert len(took) > 10
    # the value can tick between send and match, so allow a little slack
    assert min(took) >= sn.edge - 1
    assert not (res.error or "").startswith("strategy error")
