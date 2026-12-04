import json

import pytest

from mm.cli import main
from mm.config import ConfigError
from mm.evaluate import load_plan
from mm.sweep import set_param, sweep_jobs
from tests.helpers import strategy


def test_set_param_copies_and_walks_tables():
    cfg = strategy("glft_tox")
    out = set_param(cfg, "toxicity.beta", 3.0)
    assert out["toxicity"]["beta"] == 3.0 and cfg["toxicity"]["beta"] != 3.0
    assert set_param(cfg, "gamma", 0.5)["gamma"] == 0.5
    for bad in ("nope", "toxicity.nope", "gamma.x", "toxicity"):
        with pytest.raises(ConfigError, match="not in the strategy"):
            set_param(cfg, bad, 1.0)


def plan(split, start):
    return load_plan({
        "name": "t", "split": split, "scenarios": ["calm"], "strategies": ["glft"],
        "seed_start": start, "seeds": 2, "duration_s": 20,
    })


def test_sweeps_only_run_on_tuning_seeds():
    jobs, labels = sweep_jobs(plan("tune", 0), strategy("glft"), "gamma", [0.5, 2.0])
    assert len(jobs) == 4
    assert labels == {"glft[gamma=0.5]": 0.5, "glft[gamma=2]": 2.0}
    assert [j[1]["gamma"] for j in jobs] == [0.5, 0.5, 2.0, 2.0]
    with pytest.raises(ConfigError, match="tuning seeds"):
        sweep_jobs(plan("test", 1000), strategy("glft"), "gamma", [0.5])


def test_sweep_command(tmp_path, capsys):
    prof = tmp_path / "tiny.toml"
    prof.write_text(
        'name = "tiny"\nsplit = "tune"\nscenarios = ["calm"]\nstrategies = ["glft"]\n'
        "seed_start = 0\nseeds = 2\nduration_s = 20\n"
    )
    args = ["sweep", "--param", "gamma", "--values", "0.5,2", "--profile", str(prof), "--workers", "1", "--out", str(tmp_path)]
    assert main(args) == 0
    doc = json.loads((tmp_path / "sweep_gamma.json").read_text())
    assert doc["values"] == [0.5, 2.0] and len(doc["rows"]) == 2
    assert (tmp_path / "frontier_gamma.png").read_bytes()[:4] == b"\x89PNG"
    assert main(["sweep", "--values", "a,b", "--profile", str(prof)]) == 2
    assert main(["sweep", "--profile", "quick"]) == 2
    assert "tuning seeds" in capsys.readouterr().err
