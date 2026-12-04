from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], n_boot: int = 10_000, level: float = 0.95, seed: int = 0
) -> tuple[float, float, float]:
    """Mean of (a - b) and a percentile bootstrap CI for it.

    a[i] and b[i] must come from the same seed, so the market noise they
    share cancels in the difference. Fixed rng seed, so reports reproduce.
    """
    if len(a) != len(b) or not len(a):
        raise ValueError("need two non-empty samples of the same length")
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    tail = (1 - level) / 2
    lo, hi = np.quantile(means, [tail, 1 - tail])
    return float(d.mean()), float(lo), float(hi)


def sign_test(diffs: Sequence[float]) -> float:
    """Exact two-sided sign test p-value. Ties are dropped."""
    pos = sum(1 for x in diffs if x > 0)
    neg = sum(1 for x in diffs if x < 0)
    n = pos + neg
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(pos, neg) + 1)) / 2**n
    return min(1.0, 2 * tail)


def metric_value(r, metric: str) -> float | None:
    for prefix, field in (("true_markout_", "true_markouts"), ("markout_", "markouts")):
        if metric.startswith(prefix):
            return getattr(r, field).get(metric.removeprefix(prefix).removesuffix("s"))
    return getattr(r, metric)


def compare(results: Sequence, a: str, b: str, metrics: Sequence[str]) -> list[dict]:
    """Strategy a vs b, per scenario and metric, paired by seed."""
    by_key = {(r.scenario, r.strategy, r.seed): r for r in results}
    scenarios = list(dict.fromkeys(r.scenario for r in results))
    rows = []
    for sc in scenarios:
        seeds = sorted(s for (x, st, s) in by_key if x == sc and st == a and (sc, b, s) in by_key)
        for metric in metrics:
            pairs = [(metric_value(by_key[sc, a, s], metric), metric_value(by_key[sc, b, s], metric)) for s in seeds]
            pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
            if not pairs:
                continue
            xs, ys = zip(*pairs)
            mean, lo, hi = paired_bootstrap(xs, ys)
            diffs = [x - y for x, y in pairs]
            rows.append({
                "scenario": sc,
                "a": a,
                "b": b,
                "metric": metric,
                "n": len(pairs),
                "mean_diff": mean,
                "ci_lo": lo,
                "ci_hi": hi,
                "a_higher": sum(1 for d in diffs if d > 0),
                "p_sign": sign_test(diffs),
            })
    return rows
