import pytest

from mm.config import ConfigError, Section, load_toml, rng_for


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
