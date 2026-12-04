import json

import pytest

from mm.cli import main
from mm.config import ConfigError
from mm.core.types import SEC
from mm.sim.runner import Episode, run_episode
from tests.helpers import CONFIGS, scenario, strategy


def test_full_episode_with_every_invariant_checked():
    ep = Episode(scenario("calm", duration_s=90), strategy("fixed", half_spread=1.5), 1000, check=True)
    res = ep.run()
    assert ep.checker.calls == res.events > 1000
    assert res.fills > 0 and not res.halted
    assert res.max_abs_position <= ep.limits.max_position
    assert len(res.equity) == 90


def test_scenario_ranges_are_sampled_per_seed():
    a = run_episode(scenario("calm", duration_s=5), strategy("fixed"), 1, check=True)
    b = run_episode(scenario("calm", duration_s=5), strategy("fixed"), 2, check=True)
    assert 0.4 <= a.params["sigma"] <= 0.8
    assert a.params["sigma"] != b.params["sigma"]


def test_bad_config_fails_fast():
    with pytest.raises(ConfigError, match="unknown keys"):
        sc = scenario("calm")
        sc["agents"][0]["speed"] = 3
        run_episode(sc, strategy("fixed"), 1)
    with pytest.raises(ConfigError, match="unknown keys"):
        sc = scenario("regime")
        sc["fundamental"]["regime_mul"] = 3.0
        run_episode(sc, strategy("fixed"), 1)
    with pytest.raises(ConfigError, match="regime_fast_s"):
        sc = scenario("regime")
        del sc["fundamental"]["regime_fast_s"]
        run_episode(sc, strategy("fixed"), 1)
    with pytest.raises(ConfigError, match="soft_position"):
        st = strategy("fixed")
        st["limits"]["soft_position"] = 999
        run_episode(scenario("calm"), st, 1)


def test_cli_run_writes_json(tmp_path, capsys):
    sc = tmp_path / "short.toml"
    sc.write_text((CONFIGS / "scenarios" / "calm.toml").read_text().replace("duration_s = 300", "duration_s = 20"))
    out = tmp_path / "res.json"
    assert main(["run", "--scenario", str(sc), "--seed", "3", "--check", "--json", str(out)]) == 0
    assert json.loads(out.read_text())["seed"] == 3
    assert "calm" in capsys.readouterr().out


def test_cli_checks_the_output_folder_before_running(tmp_path, capsys):
    profile = tmp_path / "tiny.toml"
    profile.write_text('name = "tiny"\nsplit = "test"\nscenarios = ["calm"]\nstrategies = ["fixed"]\nseed_start = 1000\nseeds = 1\nduration_s = 5\n')
    blocker = tmp_path / "a_file"
    blocker.write_text("")
    assert main(["eval", "--profile", str(profile), "--out", str(blocker / "out")]) == 2
    out = capsys.readouterr()
    assert "can't write" in out.err
    assert "episodes" not in out.out


def test_cli_reports_config_errors(tmp_path, capsys):
    assert main(["run", "--scenario", str(tmp_path / "missing.toml")]) == 2
    assert "config error" in capsys.readouterr().err


@pytest.mark.parametrize("family", ["jump", "toxic", "volatile", "trend"])
@pytest.mark.parametrize("name", ["glft", "glft_tox"])
def test_every_strategy_runs_clean_with_checks_on(name, family):
    ep = Episode(scenario(family, duration_s=60), strategy(name), 1000, check=True)
    res = ep.run()
    assert ep.checker.calls == res.events
    assert res.fills > 0
    assert not (res.error or "").startswith("strategy error")


def test_equity_is_sampled_every_second_even_before_the_book_fills_in():
    ep = Episode(scenario("drought", duration_s=120), strategy("glft"), 2)
    one_sided = []
    ep.market.loop.at(SEC, lambda: one_sided.append(not ep.market.ex.top().two_sided))
    res = ep.run()
    assert one_sided == [True]  # the case this is about: no mid at the first sample
    assert len(res.equity) == len(res.positions) == 120
    assert len(res.minute_pnl) == 2
    assert sum(res.minute_pnl) == pytest.approx(res.pnl)
