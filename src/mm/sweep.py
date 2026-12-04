from __future__ import annotations

import copy

from mm.config import ConfigError
from mm.evaluate import Plan
from mm.sim.runner import Job


def set_param(cfg: dict, path: str, value: float) -> dict:
    """Copy of cfg with a dotted key like "toxicity.beta" replaced. The key has to exist already."""
    out = copy.deepcopy(cfg)
    node = out
    *parents, last = path.split(".")
    for key in parents:
        if not isinstance(node.get(key), dict):
            raise ConfigError(f"sweep: '{path}' is not in the strategy config")
        node = node[key]
    if last not in node or isinstance(node[last], dict):
        raise ConfigError(f"sweep: '{path}' is not in the strategy config")
    node[last] = value
    return out


def sweep_jobs(plan: Plan, strategy: dict, param: str, values: list[float]) -> tuple[list[Job], dict[str, float]]:
    """One job per scenario x value x seed. Only on tuning seeds: sweeping on test seeds is fitting to them."""
    if plan.split != "tune":
        raise ConfigError(f"sweep: profile '{plan.name}' uses {plan.split} seeds; sweeps only run on tuning seeds")
    base = strategy.get("name", strategy.get("kind", "s"))
    labels: dict[str, float] = {}
    variants = []
    for v in values:
        cfg = set_param(strategy, param, v)
        cfg["name"] = f"{base}[{param}={v:g}]"
        labels[cfg["name"]] = v
        variants.append(cfg)
    jobs = [(sc, st, seed) for sc in plan.scenarios.values() for st in variants for seed in plan.seeds]
    return jobs, labels
