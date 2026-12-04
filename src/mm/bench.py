from __future__ import annotations

import time

import numpy as np

from mm.config import find_config, load_toml
from mm.core.matching import MatchingEngine
from mm.core.types import Order, Side, Tif
from mm.sim.runner import Episode

TARGETS = {"matching_ops_s": 100_000, "sim_events_s": 50_000, "decision_p99_us": 100}


def _median_iqr(xs: list[float]) -> dict:
    q1, q2, q3 = np.percentile(xs, [25, 50, 75])
    return {"median": float(q2), "iqr": float(q3 - q1), "runs": [round(x, 1) for x in xs]}


def order_stream(n: int, seed: int = 0) -> list[tuple]:
    """Limit orders, some IOC, and ~30% cancels around a fixed mid. Mostly passive, some crossing."""
    rng = np.random.default_rng(seed)
    ops: list[tuple] = []
    live: list[int] = []
    for oid in range(1, n + 1):
        r = rng.random()
        if r < 0.3 and live:
            ops.append(("C", live.pop(int(rng.integers(len(live))))))
            continue
        side = Side.BUY if rng.random() < 0.5 else Side.SELL
        off = int(rng.integers(-3, 6))
        price = 1000 - off if side is Side.BUY else 1000 + off
        tif = Tif.IOC if r > 0.9 else Tif.GTC
        ops.append(("N", oid, oid % 50 + 1, side, price, int(rng.integers(1, 6)), tif))
        if tif is Tif.GTC:
            live.append(oid)
    return ops


def _run_ops(ops: list[tuple]) -> float:
    eng = MatchingEngine()
    t0 = time.perf_counter()
    for op in ops:
        if op[0] == "N":
            _, oid, owner, side, price, qty, tif = op
            eng.submit(Order(oid, owner, side, price, qty), tif)
        else:
            eng.cancel(op[1])
    return len(ops) / (time.perf_counter() - t0)


def bench_matching(n: int = 100_000, repeats: int = 5) -> dict:
    ops = order_stream(n)
    _run_ops(ops)
    return _median_iqr([_run_ops(ops) for _ in range(repeats)])


def _episode(scenario: str, strategy: str, duration_s: float) -> Episode:
    sc = load_toml(find_config("scenarios", scenario))
    sc["duration_s"] = duration_s
    return Episode(sc, load_toml(find_config("strategies", strategy)), 1000, check=False)


def bench_sim(scenario: str = "calm", strategy: str = "glft_tox", duration_s: float = 120, repeats: int = 5) -> dict:
    def once() -> float:
        ep = _episode(scenario, strategy, duration_s)
        t0 = time.perf_counter()
        res = ep.run()
        return res.events / (time.perf_counter() - t0)

    once()
    return _median_iqr([once() for _ in range(repeats)])


def bench_decisions(scenario: str = "calm", strategy: str = "glft_tox", duration_s: float = 120) -> dict:
    """Wall time of each market maker callback: estimators, quoting, risk gate, order diff."""
    ep = _episode(scenario, strategy, duration_s)
    samples: list[int] = []
    for name in ("on_market", "on_fill"):
        fn = getattr(ep.mm, name)

        def timed(*args, fn=fn):
            t0 = time.perf_counter_ns()
            fn(*args)
            samples.append(time.perf_counter_ns() - t0)

        setattr(ep.mm, name, timed)
    ep.run()
    us = np.array(samples) / 1000
    p50, p95, p99 = np.percentile(us, [50, 95, 99])
    return {"calls": len(samples), "p50": float(p50), "p95": float(p95), "p99": float(p99), "max": float(us.max())}


def run_all(repeats: int = 5, n_ops: int = 100_000, duration_s: float = 120) -> dict:
    return {
        "matching_ops_s": bench_matching(n_ops, repeats),
        "sim_events_s": bench_sim(duration_s=duration_s, repeats=repeats),
        "decision_us": bench_decisions(duration_s=duration_s),
        "setup": {"repeats": repeats, "ops": n_ops, "episode": f"calm / glft_tox / {duration_s:g} s / seed 1000"},
        "targets": TARGETS,
    }
