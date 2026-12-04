import re

import pytest

from mm.config import ConfigError, Section, load_toml, rng_for
from mm.evaluate import load_plan
from mm.sim.scenarios import build_market
from mm.strategy.factory import build_strategy
from tests.helpers import CONFIGS, scenario, strategy


def test_plain_values_and_defaults():
    s = Section({"a": 3, "b": 0.5, "name": "calm"})
    assert s.int("a", lo=0) == 3
    assert s.num("b", lo=0, hi=1) == 0.5
    assert s.str("name", choices=("calm", "toxic")) == "calm"
    assert s.num("missing", default=2.0) == 2.0


def test_out_of_range_is_rejected_with_path():
    s = Section({"fundamental": {"sigma": 99}}, "scenario")
    with pytest.raises(ConfigError, match="scenario.fundamental.sigma"):
        s.sub("fundamental").num("sigma", lo=0, hi=10)


def test_missing_key_fails_fast():
    with pytest.raises(ConfigError, match="missing"):
        Section({}).num("sigma")


def test_ranges_need_an_rng():
    with pytest.raises(ConfigError):
        Section({"x": [1, 2]}).num("x")


def test_ranges_sample_inside_bounds_and_repeat_per_seed():
    data = {"x": [0.2, 0.4], "n": [3, 5]}
    a = Section(data, rng=rng_for(7, "scenario"))
    b = Section(data, rng=rng_for(7, "scenario"))
    xa, na = a.num("x"), a.int("n")
    assert 0.2 <= xa <= 0.4 and 3 <= na <= 5
    assert (xa, na) == (b.num("x"), b.int("n"))


def test_named_streams_are_independent():
    assert rng_for(1, "a").random() != rng_for(1, "b").random()
    assert rng_for(1, "a").random() == rng_for(1, "a").random()


def test_integer_check():
    with pytest.raises(ConfigError, match="integer"):
        Section({"n": 2.5}).int("n")


def test_load_toml_errors(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_toml(tmp_path / "nope.toml")
    bad = tmp_path / "bad.toml"
    bad.write_text("x = = 1")
    with pytest.raises(ConfigError):
        load_toml(bad)


def test_unread_keys_are_reported_with_their_path():
    s = Section({"a": 1, "typo": 2, "t": {"x": 1, "y": 2}, "arr": [{"k": 1}, {"k": 1, "z": 0}], "never": {"q": 1}})
    s.int("a")
    s.sub("t").int("x")
    assert s.sub("t") is s.sub("t")  # reading a table twice still counts both reads
    for item in s.items("arr"):
        item.int("k")
    assert sorted(s.unread()) == ["arr[1].z", "never", "t.y", "typo"]
    with pytest.raises(ConfigError, match="unknown keys"):
        s.reject_unknown()
    s.sub("t").int("y")
    assert "t.y" not in s.unread()


@pytest.mark.parametrize(
    "name, edit, bad",
    [
        ("glft", lambda c: c.update(kilswitch=c.pop("killswitch")), "kilswitch"),
        ("glft_tox", lambda c: c["toxicity"].update(betta=1.0), "toxicity.betta"),
        ("glft", lambda c: c.update(estimator=c.pop("estimators")), "estimator"),
        ("fixed", lambda c: c.update(requote_tolerence=1), "requote_tolerence"),
        ("fixed", lambda c: c.update(gamma=2.0), "gamma"),
    ],
)
def test_strategy_typos_fail_fast(name, edit, bad):
    cfg = strategy(name)
    edit(cfg)
    with pytest.raises(ConfigError, match=re.escape(f"'strategy.{bad}'")):
        build_strategy(cfg)


@pytest.mark.parametrize(
    "edit, bad",
    [
        (lambda c: c["fundamental"].update(jump_rte=0.1), "fundamental.jump_rte"),
        (lambda c: c["exchange"].update(taker_fees=10), "exchange.taker_fees"),
        (lambda c: c["mm"].update(latency=5), "mm.latency"),
        (lambda c: c.update(agent=c.pop("agents")), "agent"),
        (lambda c: c["agents"][1].update(trigger=3.0), "agents[1].trigger"),
    ],
)
def test_scenario_typos_fail_fast(edit, bad):
    cfg = scenario("calm")
    edit(cfg)
    with pytest.raises(ConfigError, match=re.escape(f"'scenario.{bad}'")):
        build_market(cfg, 1)


def test_eval_typos_fail_fast():
    cfg = load_toml(CONFIGS / "eval" / "quick.toml")
    cfg["compar"] = cfg.pop("compare")
    with pytest.raises(ConfigError, match=re.escape("'eval.compar'")):
        load_plan(cfg)


def test_every_shipped_config_is_fully_read():
    for path in sorted((CONFIGS / "scenarios").glob("*.toml")):
        build_market(load_toml(path), 1)
    for path in sorted((CONFIGS / "strategies").glob("*.toml")):
        build_strategy(load_toml(path))
    for path in sorted((CONFIGS / "eval").glob("*.toml")):
        load_plan(load_toml(path))
