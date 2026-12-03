from __future__ import annotations

import math

from mm.core.types import SEC, Side
from mm.sim.agents.base import Agent


class MomentumTrader(Agent):
    """Buys when the mid is above its own recent average, sells when below."""

    def __init__(
        self,
        ex,
        fv,
        rng,
        link,
        rate: float,
        lookback_s: float = 10.0,
        threshold: float = 1.0,
        mean_qty: float = 2.0,
        slippage: int = 3,
    ):
        super().__init__(ex, fv, rng, link, rate)
        self.lookback_us = lookback_s * SEC
        self.threshold = threshold
        self.mean_qty = mean_qty
        self.slippage = slippage
        self.avg: float | None = None
        self.last_us = 0

    def act(self) -> None:
        mid = self.ex.top().mid
        if mid is None:
            return
        now = self.loop.now
        if self.avg is None:
            self.avg, self.last_us = mid, now
            return
        a = 1.0 - math.exp(-(now - self.last_us) / self.lookback_us)
        self.avg += a * (mid - self.avg)
        self.last_us = now
        gap = mid - self.avg
        if gap > self.threshold:
            self.sweep(Side.BUY, self._qty(self.mean_qty), self.slippage)
        elif gap < -self.threshold:
            self.sweep(Side.SELL, self._qty(self.mean_qty), self.slippage)
