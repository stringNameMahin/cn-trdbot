from mm.core.types import SEC
from mm.sim.runner import Episode
from tests.helpers import scenario, strategy


def test_long_episode_keeps_every_rolling_window_bounded():
    ep = Episode(scenario("calm", duration_s=1200), strategy("glft_tox"), 1000)
    m, s = ep.market, ep.mm.strategy
    peak = {}

    def sample():
        sizes = {
            "oms orders": len(ep.mm.oms.orders),
            "intensity window": len(s.intensity.events),
            "markouts pending": len(s.tox.markouts.pending),
            "burst window": sum(map(len, s.tox.recent.values())),
            "tape pending": sum(map(len, ep.tape.pending.values())),
            "event queue": len(m.loop),
            "book": len(m.ex.book),
        }
        for k, v in sizes.items():
            peak[k] = max(peak.get(k, 0), v)
        m.loop.after(10 * SEC, sample)

    m.loop.after(10 * SEC, sample)
    ep.run()
    # a few times what a 20 minute calm run peaks at, and well under where any of them end up if never pruned
    caps = {
        "oms orders": ep.limits.max_open_orders,
        "intensity window": 1000,
        "markouts pending": 50,
        "burst window": 50,
        "tape pending": 200,
        "event queue": 500,
        "book": 500,
    }
    assert all(peak[k] <= cap for k, cap in caps.items()), peak
