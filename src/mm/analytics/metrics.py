from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence

import numpy as np

from mm.core.types import SEC, BookTop, Match, Trade

HORIZONS_S = (1, 5, 30)


class FillTape:
    """Our fills as the venue saw them, marked against the mid later on.

    edge       = side * (mid before the fill - price)
    markout(h) = side * (mid h seconds later - mid before the fill)

    Both are per lot, in ticks. Edge is what the spread paid us, markout is
    what the price move took back. Negative markouts mean the flow that hit
    us knew something. Uses the venue's book with no latency, so it measures
    what really happened rather than what the strategy believed.
    """

    def __init__(self, owner: int, clock: Callable[[], int], horizons_s: Sequence[int] = HORIZONS_S) -> None:
        self.owner = owner
        self.clock = clock
        self.horizons = tuple(horizons_s)
        self.mid: float | None = None
        self.lots = 0
        self.edge_sum = 0.0
        self.pending: dict[int, deque[tuple[int, int, float, int]]] = {h: deque() for h in self.horizons}
        self.marked: dict[int, list[float]] = {h: [0.0, 0] for h in self.horizons}

    def on_match(self, m: Match) -> None:
        if m.maker_owner == self.owner:
            side = m.aggressor.opposite
        elif m.taker_owner == self.owner:
            side = m.aggressor
        else:
            return
        if self.mid is None:
            return
        now = self.clock()
        s = int(side)
        self.lots += m.qty
        self.edge_sum += s * (self.mid - m.price) * m.qty
        for h in self.horizons:
            self.pending[h].append((now + h * SEC, s, self.mid, m.qty))

    def on_market(self, top: BookTop, trades: list[Trade]) -> None:
        if top.bid is None or top.ask is None:
            return
        # the old mid was the one in force up to now
        self._resolve(self.clock(), inclusive=False)
        self.mid = top.mid

    def finish(self, end_us: int) -> None:
        self._resolve(end_us, inclusive=True)

    def _resolve(self, now: int, inclusive: bool) -> None:
        if self.mid is None:
            return
        for h, q in self.pending.items():
            acc = self.marked[h]
            while q and (q[0][0] < now or (inclusive and q[0][0] == now)):
                _, s, m0, qty = q.popleft()
                acc[0] += s * (self.mid - m0) * qty
                acc[1] += qty

    @property
    def edge(self) -> float | None:
        return self.edge_sum / self.lots if self.lots else None

    def markouts(self) -> dict[str, float | None]:
        return {str(h): (s / n if n else None) for h, (s, n) in self.marked.items()}

    def marked_lots(self) -> dict[str, int]:
        return {str(h): int(n) for h, (_, n) in self.marked.items()}


def max_drawdown(equity: Sequence[float]) -> float:
    """Worst fall from a running peak. The peak starts at 0, where every episode starts."""
    peak = 0.0
    worst = 0.0
    for e in equity:
        if e > peak:
            peak = e
        if peak - e > worst:
            worst = peak - e
    return worst


def minute_pnl(equity: Sequence[float], per_minute: int = 60) -> list[float]:
    """PnL per whole minute from 1 s equity samples (sample i is at i + 1 seconds)."""
    marks = [0.0] + [equity[i] for i in range(per_minute - 1, len(equity), per_minute)]
    return [b - a for a, b in zip(marks, marks[1:])]


def sharpe(increments: Sequence[float]) -> float | None:
    """mean / std of PnL increments. Not annualized: a synthetic market has no year."""
    if len(increments) < 2:
        return None
    a = np.asarray(increments, dtype=float)
    sd = a.std(ddof=1)
    return float(a.mean() / sd) if sd > 0 else None


def _weighted(rows: list[tuple[float | None, int]]) -> float | None:
    total = sum(n for v, n in rows if v is not None)
    if not total:
        return None
    return sum(v * n for v, n in rows if v is not None) / total


def summarize(results: Sequence) -> list[dict]:
    """One row per (scenario, strategy), in the order they first show up.

    Sharpe pools every 1 minute increment across seeds. Edge and markouts
    are lot weighted across episodes.
    """
    groups: dict[tuple[str, str], list] = {}
    for r in results:
        groups.setdefault((r.scenario, r.strategy), []).append(r)
    rows = []
    for (sc, st), rs in groups.items():
        pnl = np.array([r.pnl for r in rs], dtype=float)
        row = {
            "scenario": sc,
            "strategy": st,
            "n": len(rs),
            "pnl_mean": float(pnl.mean()),
            "pnl_std": float(pnl.std(ddof=1)) if len(rs) > 1 else 0.0,
            "sharpe_1m": sharpe([x for r in rs for x in r.minute_pnl]),
            "max_dd_mean": float(np.mean([r.max_drawdown for r in rs])),
            "inv_std_mean": float(np.mean([r.inv_std for r in rs])),
            "max_abs_q": max(r.max_abs_position for r in rs),
            "fills_mean": float(np.mean([r.fills for r in rs])),
            "edge": _weighted([(r.edge, r.volume) for r in rs]),
            "halted": sum(r.halted for r in rs),
        }
        for h in HORIZONS_S:
            k = str(h)
            row[f"markout_{k}s"] = _weighted([(r.markouts.get(k), r.marked_lots.get(k, 0)) for r in rs])
        rows.append(row)
    return rows
