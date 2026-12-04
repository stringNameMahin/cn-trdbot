from __future__ import annotations

import os
import platform
from dataclasses import dataclass

import numpy as np

from mm import __version__
from mm.analytics.metrics import summarize
from mm.analytics.stats import compare
from mm.config import ConfigError, Section, find_config, load_toml
from mm.sim.runner import EpisodeResult, Job

# Seeds below this are for tuning. Anything we report comes from seeds at or above it.
TEST_SEEDS_FROM = 1000
COMPARE_METRICS = ("pnl", "max_drawdown", "inv_std", "markout_5s", "true_edge", "true_markout_5s")


@dataclass
class Plan:
    name: str
    split: str
    scenarios: dict[str, dict]
    strategies: dict[str, dict]
    seeds: list[int]
    pairs: list[tuple[str, str]]

    def jobs(self) -> list[Job]:
        return [
            (sc, st, seed)
            for sc in self.scenarios.values()
            for st in self.strategies.values()
            for seed in self.seeds
        ]


def load_plan(cfg: dict) -> Plan:
    s = Section(cfg, "eval")
    split = s.str("split", ("tune", "test"))
    start = s.int("seed_start", 0, 10**9)
    seeds = list(range(start, start + s.int("seeds", 1, 100_000)))
    if split == "test" and seeds[0] < TEST_SEEDS_FROM:
        raise ConfigError(f"eval: test seeds start at {TEST_SEEDS_FROM}, got {seeds[0]}")
    if split == "tune" and seeds[-1] >= TEST_SEEDS_FROM:
        raise ConfigError(f"eval: tuning seeds must stay below {TEST_SEEDS_FROM}")

    # results carry each config's own name, so that's what the plan is keyed by too
    scenarios: dict[str, dict] = {}
    for entry in s.names("scenarios"):
        cfg_sc = load_toml(find_config("scenarios", entry))
        _add(scenarios, "scenarios", entry, cfg_sc.get("name"), cfg_sc)
        if split == "tune" and cfg_sc.get("held_out"):
            raise ConfigError(f"eval.scenarios: '{entry}' is held out from tuning")
        if s.has("duration_s"):
            cfg_sc["duration_s"] = s.num("duration_s", 1, 86_400)
    strategies: dict[str, dict] = {}
    alias = {}
    for entry in s.names("strategies"):
        cfg_st = load_toml(find_config("strategies", entry))
        alias[entry] = _add(strategies, "strategies", entry, cfg_st.get("name", cfg_st.get("kind")), cfg_st)
    pairs = []
    for pair in s.value("compare", []):
        if isinstance(pair, list):
            pair = [alias.get(x, x) if isinstance(x, str) else x for x in pair]
        if not (isinstance(pair, list) and len(pair) == 2 and all(x in strategies for x in pair) and pair[0] != pair[1]):
            raise ConfigError(f"eval.compare: {pair!r} should be two different strategies from the plan")
        pairs.append((pair[0], pair[1]))
    plan = Plan(s.str("name"), split, scenarios, strategies, seeds, pairs)
    s.reject_unknown()
    return plan


def _add(into: dict[str, dict], kind: str, entry: str, label, cfg: dict) -> str:
    if not isinstance(label, str) or not label:
        raise ConfigError(f"eval.{kind}: '{entry}' has no name")
    if label in into:
        raise ConfigError(f"eval.{kind}: '{entry}' is named '{label}', and another entry already is")
    into[label] = cfg
    return label


def environment() -> dict:
    return {
        "mm": __version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpus": os.cpu_count(),
    }


def results_doc(plan: Plan, results: list[EpisodeResult], workers: int, wall_s: float) -> dict:
    return {
        "profile": plan.name,
        "split": plan.split,
        "seeds": [plan.seeds[0], plan.seeds[-1]],
        "scenarios": list(plan.scenarios),
        "strategies": list(plan.strategies),
        "workers": workers,
        "wall_s": round(wall_s, 2),
        "environment": environment(),
        "summary": summarize(results),
        "comparisons": [row for a, b in plan.pairs for row in compare(results, a, b, COMPARE_METRICS)],
        "episodes": [r.to_dict() for r in results],
    }
