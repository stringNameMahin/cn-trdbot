from __future__ import annotations

import math
from collections import deque

from mm.core.types import SEC, BookTop, Side, Trade


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def fair_value(top: BookTop, max_adj: float) -> float | None:
    """Mid nudged toward the microprice, but never by more than max_adj ticks.

    The cap matters: displayed size is cheap to fake, so a spoofer should
    not be able to drag our fair value around.
    """
    if top.bid is None or top.ask is None:
        return None
    mid = (top.bid + top.ask) / 2
    size = top.bid_qty + top.ask_qty
    if size <= 0:
        return mid
    micro = (top.ask * top.bid_qty + top.bid * top.ask_qty) / size
    return mid + clamp(micro - mid, -max_adj, max_adj)


class EwmaVol:
    """Arithmetic volatility in ticks per sqrt(second) from irregular samples.

    Samples closer than min_dt_s are skipped so bid/ask bounce in the mid
    doesn't get counted as volatility.
    """

    def __init__(
        self, tau_s: float = 60.0, prior: float = 1.0, lo: float = 0.05, hi: float = 50.0, warmup: int = 20, min_dt_s: float = 1.0
    ) -> None:
        self.tau_s = tau_s
        self.prior = prior
        self.lo, self.hi = lo, hi
        self.warmup = warmup
        self.min_dt_s = min_dt_s
        self.var_rate = prior * prior
        self.n = 0
        self._last: tuple[int, float] | None = None

    def update(self, mid: float, now_us: int) -> None:
        if not math.isfinite(mid):
            return
        if self._last is None:
            self._last = (now_us, mid)
            return
        t0, m0 = self._last
        dt = (now_us - t0) / SEC
        if dt < self.min_dt_s:
            return
        a = 1.0 - math.exp(-dt / self.tau_s)
        self.var_rate = (1 - a) * self.var_rate + a * (mid - m0) ** 2 / dt
        self.n += 1
        self._last = (now_us, mid)

    @property
    def sigma(self) -> float:
        if self.n < self.warmup or not math.isfinite(self.var_rate):
            return self.prior
        return clamp(math.sqrt(self.var_rate), self.lo, self.hi)


class FillIntensity:
    """Fits lambda(d) = A * exp(-k * d): how often a quote d ticks from fair gets hit.

    Every aggressive order is recorded with the deepest price it reached,
    measured from our fair value just before it. N(d) = orders that reached
    at least depth d in the window, lambda(d) = N(d) / window. Then a least
    squares line through log lambda(d) gives A and k.
    """

    def __init__(
        self,
        window_s: float = 120.0,
        step: float = 0.5,
        max_depth: float = 10.0,
        min_count: int = 5,
        prior_a: float = 1.0,
        prior_k: float = 1.0,
        a_range: tuple[float, float] = (0.01, 100.0),
        k_range: tuple[float, float] = (0.1, 10.0),
        refit_s: float = 5.0,
    ) -> None:
        self.window_us = int(window_s * SEC)
        self.step = step
        self.max_depth = max_depth
        self.min_count = min_count
        self.prior = (prior_a, prior_k)
        self.a_range = a_range
        self.k_range = k_range
        self.refit_us = int(refit_s * SEC)
        self.events: deque[tuple[int, float]] = deque()
        self.fitted = False
        self._params = self.prior
        self._next_fit = 0
        self._batch: tuple[int, Side] | None = None
        self._batch_depth = 0.0

    def on_trade(self, trade: Trade, fair: float | None, now_us: int) -> None:
        if fair is None:
            return
        depth = (trade.price - fair) if trade.aggressor is Side.BUY else (fair - trade.price)
        depth = max(0.0, depth)
        key = (now_us, trade.aggressor)
        if self._batch == key:
            self._batch_depth = max(self._batch_depth, depth)
            return
        self._flush()
        self._batch = key
        self._batch_depth = depth

    def _flush(self) -> None:
        if self._batch is not None:
            self.events.append((self._batch[0], self._batch_depth))
            self._batch = None

    def params(self, now_us: int) -> tuple[float, float]:
        if now_us >= self._next_fit:
            self._next_fit = now_us + self.refit_us
            self._flush()
            cutoff = now_us - self.window_us
            while self.events and self.events[0][0] < cutoff:
                self.events.popleft()
            fit = self._fit(now_us)
            self.fitted = fit is not None
            self._params = fit if fit is not None else self.prior
        return self._params

    def _fit(self, now_us: int) -> tuple[float, float] | None:
        if not self.events:
            return None
        span = min(self.window_us, max(now_us - self.events[0][0], 1)) / SEC
        depths = sorted(d for _, d in self.events)
        xs, ys = [], []
        n = len(depths)
        i = 0
        d = self.step
        while d <= self.max_depth:
            while i < n and depths[i] < d:
                i += 1
            count = n - i
            if count < self.min_count:
                break
            xs.append(d)
            ys.append(math.log(count / span))
            d += self.step
        if len(xs) < 2:
            return None
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        sxx = sum((x - mx) ** 2 for x in xs)
        slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
        k = -slope
        a = math.exp(my - slope * mx)
        if not (math.isfinite(k) and math.isfinite(a)):
            return None
        return clamp(a, *self.a_range), clamp(k, *self.k_range)


class TradeImbalance:
    """(buy volume - sell volume) / total over the last `n` prints. 0 when there's no volume.

    `z` asks how one-sided that is for random flow: if every print's sign
    were a coin flip, signed volume would have variance sum(qty^2).
    Prints from one taker order walking the book are merged first, since
    they are one decision, not several independent coin flips.
    """

    def __init__(self, n: int = 50) -> None:
        self.prints: deque[int] = deque(maxlen=n)
        self._signed = 0
        self._total = 0
        self._sq = 0
        self._key: tuple[int, Side] | None = None

    def on_trade(self, trade: Trade) -> None:
        signed = int(trade.aggressor) * trade.qty
        key = (trade.ts, trade.aggressor)
        if key == self._key and self.prints:
            old = self.prints[-1]
            self.prints[-1] = old + signed
            self._signed += signed
            self._total += trade.qty
            self._sq += (old + signed) ** 2 - old * old
            return
        self._key = key
        if len(self.prints) == self.prints.maxlen:
            old = self.prints[0]
            self._signed -= old
            self._total -= abs(old)
            self._sq -= old * old
        self.prints.append(signed)
        self._signed += signed
        self._total += trade.qty
        self._sq += trade.qty * trade.qty

    @property
    def value(self) -> float:
        return self._signed / self._total if self._total else 0.0

    @property
    def z(self) -> float:
        return self._signed / math.sqrt(self._sq) if self._sq else 0.0


class MarkoutTracker:
    """How much the mid moved against our fills, `horizon_s` after each one.

    markout = side * (mid later - mid at fill). Negative means we got picked
    off. `mean[side]` is an EWMA of that side's markouts and `adverse[side]`
    = max(0, -mean) is the expected loss per lot. Average first, then clip:
    the negative part of pure noise is positive on average, so clipping
    first would charge a premium in a perfectly fair market.

    With decay_s set, the means also fade toward 0 over time. Without it a
    side that got picked off quotes wide, stops getting filled, and never
    sees the evidence that would bring its premium back down.
    """

    def __init__(self, horizon_s: float = 5.0, alpha: float = 0.1, decay_s: float | None = None) -> None:
        self.horizon_us = int(horizon_s * SEC)
        self.alpha = alpha
        self.decay_s = decay_s
        self._t: int | None = None
        self.pending: deque[tuple[int, Side, float]] = deque()
        self.mean = {Side.BUY: 0.0, Side.SELL: 0.0}
        self.count = {Side.BUY: 0, Side.SELL: 0}
        self.total = 0.0

    def on_fill(self, side: Side, mid: float | None, now_us: int) -> None:
        if mid is not None:
            self.pending.append((now_us + self.horizon_us, side, mid))

    def on_mid(self, mid: float, now_us: int) -> None:
        if self.decay_s and self._t is not None and now_us > self._t:
            f = math.exp(-(now_us - self._t) / SEC / self.decay_s)
            for side in self.mean:
                self.mean[side] *= f
        self._t = now_us
        while self.pending and self.pending[0][0] <= now_us:
            _, side, m0 = self.pending.popleft()
            mo = int(side) * (mid - m0)
            self.total += mo
            self.count[side] += 1
            self.mean[side] += self.alpha * (mo - self.mean[side])

    @property
    def adverse(self) -> dict[Side, float]:
        return {s: max(0.0, -m) for s, m in self.mean.items()}
