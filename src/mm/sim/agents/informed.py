from __future__ import annotations

import math

from mm.core.types import SEC, Side, Tif
from mm.sim.agents.base import Agent


class InformedTrader(Agent):
    """Knows where fair value will be `horizon_s` from now.

    Takes liquidity only when the touch is wrong by more than `edge` ticks,
    and never pays more than target - edge. This is the flow that makes
    quoting expensive.
    """

    def __init__(self, ex, fv, rng, link, rate: float, horizon_s: float = 5.0, edge: float = 1.0, mean_qty: float = 3.0):
        super().__init__(ex, fv, rng, link, rate)
        self.horizon_us = int(horizon_s * SEC)
        self.edge = edge
        self.mean_qty = mean_qty

    def act(self) -> None:
        target = self.fv.value_at(self.loop.now + self.horizon_us)
        book = self.ex.book
        ask, bid = book.best_ask(), book.best_bid()
        if ask is not None and target - ask > self.edge:
            self.send(Side.BUY, math.floor(target - self.edge), self._qty(self.mean_qty), Tif.IOC)
        elif bid is not None and bid - target > self.edge:
            self.send(Side.SELL, math.ceil(target + self.edge), self._qty(self.mean_qty), Tif.IOC)
