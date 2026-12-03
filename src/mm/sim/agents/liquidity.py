from __future__ import annotations

import math

from mm.core.types import SEC, Side, Tif
from mm.sim.agents.base import Agent


class LiquidityProvider(Agent):
    """Rests post-only orders around a noisy read of fair value.

    Each order is pulled after a random lifetime, so after a jump the book
    keeps stale orders around for a while. That is what gets picked off.
    """

    def __init__(
        self,
        ex,
        fv,
        rng,
        link,
        rate: float,
        half_spread: float = 1.0,
        depth: float = 3.0,
        mean_qty: float = 3.0,
        lifetime_s: float = 5.0,
        noise: float = 0.5,
    ) -> None:
        super().__init__(ex, fv, rng, link, rate)
        self.half_spread = half_spread
        self.depth = depth
        self.mean_qty = mean_qty
        self.lifetime_us = lifetime_s * SEC
        self.noise = noise

    def act(self) -> None:
        view = self.fv.value_at(self.loop.now) + self.noise * self.rng.standard_normal()
        side = self._side()
        offset = self.half_spread + self.rng.exponential(self.depth)
        if side is Side.BUY:
            price = math.floor(view - offset)
        else:
            price = math.ceil(view + offset)
        if price <= 0:
            return
        cid = self.send(side, price, self._qty(self.mean_qty), Tif.POST)
        life = max(1, int(self.rng.exponential(self.lifetime_us)))
        self.loop.after(life, self.ex.send_cancel, self.owner, cid)
