from mm.sim.agents.spoofer import Spoofer
from mm.sim.runner import Episode
from tests.helpers import scenario, strategy


def test_spoofing_hits_a_depth_reader_but_cannot_move_its_fair_value_past_the_cap():
    ep = Episode(scenario("spoof", duration_s=120), strategy("glft"), 1001, check=True)
    m = ep.market
    st = ep.mm.strategy
    spoofers = {a.owner for a in m.agents if isinstance(a, Spoofer)}
    struck = []
    gaps = []

    def watch(x):
        if x.taker_owner in spoofers and x.maker_owner == ep.owner:
            struck.append(x.qty)

    on_book = st.on_book

    def spy(top, now):
        on_book(top, now)
        if top.two_sided:
            gaps.append(abs(st.fair - top.mid))

    st.on_book = spy
    m.ex.match_taps.append(watch)
    res = ep.run()
    assert ep.checker.calls == res.events
    assert not (res.error or "").startswith("strategy error")
    assert sum(a.strikes for a in m.agents if isinstance(a, Spoofer)) > 0
    assert struck, "the spoofers never traded against us, so this family tests nothing"
    assert gaps and max(gaps) <= st.max_adj + 1e-9
