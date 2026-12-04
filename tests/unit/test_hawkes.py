import numpy as np
import pytest

from mm.config import ConfigError, rng_for
from mm.core.types import SEC
from mm.sim.agents.base import Agent
from mm.sim.engine import EventLoop
from mm.sim.exchange import Exchange, Link
from mm.sim.fundamental import Fundamental
from mm.sim.runner import run_episode
from tests.helpers import scenario, strategy

SECONDS = 20_000


class Clock(Agent):
    def act(self):
        self.times.append(self.loop.now)


def wakeups(n=0.0, decay_s=1.0, rate=2.0):
    loop = EventLoop()
    ex = Exchange(loop)
    fv = Fundamental(np.random.default_rng(0), 100.0, SEC, sigma=0.0)
    a = Clock(ex, fv, rng_for(9, "clock"), Link(0), rate)
    a.times = []
    if n:
        a.self_excite(n, decay_s)
    a.start()
    loop.run(SECONDS * SEC)
    return np.array(a.times)


def fano(t_us, window_s=10):
    k = SECONDS // window_s
    counts = np.bincount(t_us // (window_s * SEC), minlength=k)[:k]
    return counts.var() / counts.mean()


def test_plain_agents_are_still_poisson_with_the_same_draws():
    t = wakeups()
    rng = rng_for(9, "clock")
    assert np.array_equal(t, np.cumsum([max(1, int(rng.exponential(SEC / 2.0))) for _ in range(len(t))]))
    assert fano(t) == pytest.approx(1.0, abs=0.15)


@pytest.mark.parametrize("n, decay_s", [(0.5, 1.0), (0.8, 0.5)])
def test_hawkes_keeps_the_mean_rate_but_clusters(n, decay_s):
    t = wakeups(n, decay_s)
    assert len(t) / SECONDS == pytest.approx(2.0, rel=0.06)
    # count variance / mean over a window T, exponential kernel, g = T * (1 - n) / decay_s.
    # Starts at 1 for short windows and tends to 1 / (1 - n)^2 for long ones.
    g = 10 * (1 - n) / decay_s
    limit = 1 / (1 - n) ** 2
    assert fano(t) == pytest.approx(limit + (1 - limit) * (1 - np.exp(-g)) / g, rel=0.2)


def test_bad_settings():
    loop = EventLoop()
    ex = Exchange(loop)
    fv = Fundamental(np.random.default_rng(0), 100.0, SEC, sigma=0.0)
    a = Clock(ex, fv, rng_for(1, "clock"), Link(0), 1.0)
    for n, d in ((1.0, 1.0), (-0.1, 1.0), (0.5, 0.0)):
        with pytest.raises(ValueError):
            a.self_excite(n, d)


@pytest.mark.parametrize(
    "keys, match",
    [
        ({"excite": 0.97, "excite_decay_s": 1.0}, r"agents\[1\]\.excite: 0.97"),
        ({"excite": 0.5}, r"agents\[1\]\.excite_decay_s'"),
        ({"excite_decay_s": 1.0}, r"agents\[1\]\.excite'"),
    ],
)
def test_config_errors(keys, match):
    sc = scenario("calm")
    sc["agents"][1].update(keys)
    with pytest.raises(ConfigError, match=match):
        run_episode(sc, strategy("fixed"), 1)


def test_sniper_cannot_be_excited():
    sc = scenario("sniper")
    sc["agents"][-1].update(excite=0.5, excite_decay_s=1.0)
    with pytest.raises(ConfigError, match=r"agents\[3\].*sniper"):
        run_episode(sc, strategy("fixed"), 1)
