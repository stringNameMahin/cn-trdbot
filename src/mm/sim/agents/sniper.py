from __future__ import annotations

import math

import numpy as np

from mm.core.types import SEC, Side, Tif
from mm.sim.agents.base import Agent


class Sniper(Agent):
    """Latency arbitrage. Learns about a fair value jump `reaction_us` after it
    happens (think a faster feed from another venue) and fires IOCs at any
    quote still sitting at the old price.

    Only wakes around jumps, not as a Poisson process. Each jump gets `shots`
    shots, 1 / rate seconds apart, so a maker that is slow to pull its quotes
    gets hit more than once. Never pays worse than `edge` ticks inside the new
    value.
    """

    def __init__(
        self,
        ex,
        fv,
        rng,
        link,
        rate: float,
        trigger: float = 3.0,
        reaction_us: int = 100,
        shots: int = 3,
        edge: float = 1.0,
        max_qty: int = 10,
    ):
        super().__init__(ex, fv, rng, link, rate)
        if trigger <= 0 or shots < 1:
            raise ValueError("need trigger > 0 and at least one shot")
        self.trigger = trigger
        self.reaction_us = reaction_us
        self.shots = shots
        self.edge = edge
        self.max_qty = max_qty
        self.jumps = 0

    def self_excite(self, n: float, decay_s: float) -> None:
        raise ValueError("the sniper wakes on jumps, it has no arrival process to excite")

    def start(self) -> None:
        # a step this big is a jump; diffusion moves well under a tick per step
        steps = np.flatnonzero(np.abs(np.diff(self.fv.path)) >= self.trigger) + 1
        gap = max(1, int(SEC / self.rate))
        for i in steps:
            t0 = int(i) * self.fv.step_us + self.reaction_us
            for k in range(self.shots):
                self.loop.at(t0 + k * gap, self.act)
        self.jumps = len(steps)

    def act(self) -> None:
        v = self.fv.value_at(self.loop.now)
        book = self.ex.book
        ask, bid = book.best_ask(), book.best_bid()
        if ask is not None and ask <= v - self.edge:
            self.send(Side.BUY, math.floor(v - self.edge), self.max_qty, Tif.IOC)
        elif bid is not None and bid >= v + self.edge:
            self.send(Side.SELL, math.ceil(v + self.edge), self.max_qty, Tif.IOC)
