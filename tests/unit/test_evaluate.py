import pytest

from mm.config import ConfigError, find_config, load_toml
from mm.evaluate import TEST_SEEDS_FROM, load_plan


def plan(**kw):
    cfg = {
        "name": "t", "split": "test", "scenarios": ["calm", "toxic"],
        "strategies": ["fixed", "glft"], "seed_start": 1000, "seeds": 3,
    }
    cfg.update(kw)
    return load_plan(cfg)


def test_jobs_cover_the_grid_in_order():
    p = plan(duration_s=30)
    jobs = p.jobs()
    assert len(jobs) == 2 * 2 * 3
    assert [j[2] for j in jobs[:3]] == [1000, 1001, 1002]
    assert jobs[0][0]["name"] == "calm" and jobs[-1][0]["name"] == "toxic"
    assert jobs[0][1]["name"] == "fixed" and jobs[3][1]["name"] == "glft"
    assert all(j[0]["duration_s"] == 30 for j in jobs)


def test_test_and_tune_seeds_never_overlap():
    with pytest.raises(ConfigError, match="test seeds"):
        plan(seed_start=TEST_SEEDS_FROM - 1)
    with pytest.raises(ConfigError, match="tuning seeds"):
        plan(split="tune", seed_start=TEST_SEEDS_FROM - 2, seeds=3)
    assert plan(split="tune", seed_start=0, seeds=TEST_SEEDS_FROM).seeds[-1] == TEST_SEEDS_FROM - 1


def test_bad_plans():
    for kw in ({"scenarios": []}, {"scenarios": ["calm", "calm"]}, {"strategies": "glft"}, {"split": "train"}):
        with pytest.raises(ConfigError):
            plan(**kw)
    with pytest.raises(ConfigError, match="not found"):
        plan(scenarios=["nope"])


def test_shipped_profiles_load():
    for name in ("quick", "full", "tune"):
        p = load_plan(load_toml(find_config("eval", name)))
        assert p.jobs()


def test_compare_pairs_must_name_plan_strategies():
    assert plan(compare=[["glft", "fixed"]]).pairs == [("glft", "fixed")]
    for bad in ([["glft", "nope"]], [["glft", "glft"]], [["glft"]], ["glft"]):
        with pytest.raises(ConfigError, match="compare"):
            plan(compare=bad)
