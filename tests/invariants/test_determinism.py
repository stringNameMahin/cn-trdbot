"""I9: same seed and config give the same event log, bit for bit."""

from mm.sim.runner import run_episode
from tests.helpers import scenario, strategy


def strip(res):
    d = res.to_dict()
    d.pop("wall_s")
    return d


def test_same_seed_same_everything():
    sc, st = scenario("calm", duration_s=60), strategy("fixed")
    a = run_episode(sc, st, 1000, check=False)
    b = run_episode(sc, st, 1000, check=False)
    assert a.digest == b.digest
    assert strip(a) == strip(b)


def test_different_seed_different_log():
    sc, st = scenario("calm", duration_s=30), strategy("fixed")
    assert run_episode(sc, st, 1000).digest != run_episode(sc, st, 1001).digest


def test_checking_does_not_change_the_run():
    sc, st = scenario("calm", duration_s=30), strategy("fixed")
    assert run_episode(sc, st, 7, check=True).digest == run_episode(sc, st, 7, check=False).digest
