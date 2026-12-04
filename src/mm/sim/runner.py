from __future__ import annotations

import os
import time
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field

import numpy as np

from mm.accounting.ledger import mid_mark
from mm.analytics.metrics import FillTape, max_drawdown, minute_pnl, sharpe
from mm.config import rng_for
from mm.core.invariants import InvariantError, check_book
from mm.core.types import CASH_SCALE, SEC, Match, Side
from mm.risk.gate import Limits
from mm.sim.exchange import Exchange
from mm.sim.gateway import SimGateway
from mm.sim.scenarios import build_market
from mm.strategy.factory import build_strategy
from mm.strategy.maker import MarketMaker


@dataclass
class EpisodeResult:
    scenario: str
    strategy: str
    seed: int
    pnl: float
    fees: float
    final_position: int
    max_abs_position: int
    fills: int
    volume: int
    events: int
    digest: str
    wall_s: float
    halted: bool
    error: str | None
    max_drawdown: float
    inv_std: float
    sharpe_1m: float | None
    edge: float | None
    markouts: dict[str, float | None]
    marked_lots: dict[str, int]
    true_edge: float | None
    true_markouts: dict[str, float | None]
    true_marked_lots: dict[str, int]
    minute_pnl: list[float] = field(repr=False)
    equity: list[float] = field(repr=False)
    positions: list[int] = field(repr=False)
    blocks: dict[str, int] = field(default_factory=dict)
    params: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class Checker:
    """Runs after every event when checking is on (MM_CHECK=1 or check=True)."""

    def __init__(self, ex: Exchange, mm: MarketMaker, owner: int, limits: Limits) -> None:
        self.ex = ex
        self.mm = mm
        self.owner = owner
        self.limits = limits
        self.calls = 0

    def __call__(self) -> None:
        self.calls += 1
        ex, lim = self.ex, self.limits
        check_book(ex.book)
        ex.accounts.check()
        self.mm.oms.check()

        q = ex.accounts[self.owner].position
        if abs(q) > lim.max_position:
            raise InvariantError(f"position {q} breaks limit {lim.max_position}")
        long, short = self.mm.gate.worst_case()
        if long > lim.max_position or short < -lim.max_position:
            raise InvariantError(f"worst case ({long}, {short}) breaks limit {lim.max_position}")

        best = {Side.BUY: None, Side.SELL: None}
        for oid in ex.members[self.owner].oid_of.values():
            o = ex.book.orders[oid]
            if type(o.price) is not int or type(o.qty) is not int:
                raise InvariantError(f"our order {o} is off the tick or lot grid")
            if not 0 < o.qty <= lim.max_order_qty or o.price <= 0:
                raise InvariantError(f"our order {o} is outside limits")
            b = best[o.side]
            if b is None or (o.price > b if o.side is Side.BUY else o.price < b):
                best[o.side] = o.price
        if best[Side.BUY] is not None and best[Side.SELL] is not None and best[Side.BUY] >= best[Side.SELL]:
            raise InvariantError(f"our own quotes cross: {best}")

    def on_match(self, x: Match) -> None:
        # every order we send is post-only, so we should only ever be the maker
        if x.taker_owner == self.owner:
            raise InvariantError(f"we took liquidity: {x}")


class Episode:
    def __init__(self, scenario: dict, strategy: dict, seed: int, check: bool | None = None) -> None:
        if check is None:
            check = os.environ.get("MM_CHECK") == "1"
        self.seed = seed
        self.market = build_market(scenario, seed)
        setup = build_strategy(strategy)
        self.strategy_name = setup.name
        self.limits = setup.limits

        m = self.market
        self.gateway = SimGateway(m.ex)
        self.mm = MarketMaker(
            setup.strategy,
            self.limits,
            self.gateway,
            clock=lambda: m.loop.now,
            tolerance=setup.tolerance,
            killswitch=setup.killswitch,
        )
        self.owner = m.ex.join(self.mm, m.mm_link, rng_for(seed, "mm_link"), subscribe=True)
        self.gateway.owner = self.owner
        self.tape = FillTape(self.owner, clock=lambda: m.loop.now, truth=m.fv.value_at)
        m.ex.taps.append(self.tape.on_market)
        m.ex.match_taps.append(self.tape.on_match)

        self.checker = Checker(m.ex, self.mm, self.owner, self.limits) if check else None
        if self.checker:
            m.loop.hooks.append(self.checker)
            m.ex.match_taps.append(self.checker.on_match)
        self.equity: list[float] = []
        self.positions: list[int] = []
        self._mark: int | None = None
        self._seen: int | None = None
        m.ex.taps.append(self._watch)

    def _watch(self, top, trades) -> None:
        if top.two_sided:
            self._seen = mid_mark(top.bid, top.ask)

    def _sample(self) -> None:
        """One sample every second, so sample i is always at i + 1 seconds.

        Marked at the mid when the book is two-sided, else at the last mark.
        Before the first one, at the last two-sided mid the venue showed. If
        there has never been one we can't have quoted, so there's nothing to mark.
        """
        m = self.market
        book = m.ex.book
        bid, ask = book.best_bid(), book.best_ask()
        if bid is not None and ask is not None:
            self._mark = mid_mark(bid, ask)
        elif self._mark is None:
            self._mark = self._seen
        led = m.ex.accounts[self.owner]
        if self._mark is None and led.position:
            raise InvariantError(f"position {led.position} before the book was ever two-sided")
        self.equity.append(led.equity(self._mark or 0) / CASH_SCALE)
        self.positions.append(led.position)
        m.loop.after(SEC, self._sample)

    def run(self) -> EpisodeResult:
        m = self.market
        t0 = time.perf_counter()
        for a in m.agents:
            a.start()
        m.loop.after(SEC, self._sample)
        m.loop.run(m.duration_us)
        self.tape.finish(m.duration_us)
        wall = time.perf_counter() - t0

        led = m.ex.accounts[self.owner]
        per_min = minute_pnl(self.equity)
        return EpisodeResult(
            scenario=m.name,
            strategy=self.strategy_name,
            seed=self.seed,
            pnl=self.equity[-1] if self.equity else 0.0,
            fees=led.fees / CASH_SCALE,
            final_position=led.position,
            max_abs_position=led.peak,
            fills=led.fills,
            volume=led.volume,
            events=m.loop.events,
            digest=m.ex.digest(),
            wall_s=round(wall, 3),
            halted=self.mm.halted,
            error=self.mm.error,
            max_drawdown=round(max_drawdown(self.equity), 6),
            inv_std=float(np.std(self.positions)) if self.positions else 0.0,
            sharpe_1m=sharpe(per_min),
            edge=self.tape.edge,
            markouts=self.tape.markouts(),
            marked_lots=self.tape.marked_lots(),
            true_edge=self.tape.true_edge,
            true_markouts=self.tape.true_markouts(),
            true_marked_lots=self.tape.true_marked_lots(),
            minute_pnl=per_min,
            equity=self.equity,
            positions=self.positions,
            blocks={b.value: n for b, n in self.mm.gate.blocks.items()},
            params=m.params,
        )


def run_episode(scenario: dict, strategy: dict, seed: int, check: bool | None = None) -> EpisodeResult:
    return Episode(scenario, strategy, seed, check).run()


Job = tuple[dict, dict, int]


def _run_job(job: Job) -> EpisodeResult:
    return run_episode(*job)


def run_many(jobs: Iterable[Job], workers: int | None = None) -> list[EpisodeResult]:
    """Runs (scenario, strategy, seed) jobs across processes. Results come back in job order.

    Every episode seeds itself from its own seed, so the worker count can't change a result.
    """
    jobs = list(jobs)
    workers = min(workers or os.cpu_count() or 1, len(jobs))
    if workers <= 1:
        return [_run_job(j) for j in jobs]
    # we never use BLAS, and a full thread pool per worker can exhaust memory on big machines
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_run_job, jobs))
