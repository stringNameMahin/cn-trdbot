from mm.sim.agents.informed import InformedTrader
from mm.sim.runner import Episode
from tests.helpers import scenario, strategy


def test_regime_run_keeps_invariants_and_informed_flow_follows_the_fast_regime():
    ep = Episode(scenario("regime", duration_s=120), strategy("glft_tox"), 1001, check=True)
    m = ep.market
    informed = {a.owner for a in m.agents if isinstance(a, InformedTrader)}
    lots = {True: 0, False: 0}

    def watch(x):
        if x.taker_owner in informed:
            lots[bool(m.fv.fast[m.loop.now // m.fv.step_us])] += x.qty

    m.ex.match_taps.append(watch)
    res = ep.run()
    assert ep.checker.calls == res.events
    assert not (res.error or "").startswith("strategy error")

    share = res.params["fast_share"]
    assert 0.1 < share < 0.9
    # informed traders only find an edge when the value moves fast
    assert lots[True] / share > 2 * lots[False] / (1 - share)
