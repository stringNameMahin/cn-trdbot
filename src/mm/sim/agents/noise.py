from __future__ import annotations

from mm.sim.agents.base import Agent


class NoiseTrader(Agent):
    """Uninformed taker: random side, random size, crosses the spread."""

    def __init__(self, ex, fv, rng, link, rate: float, mean_qty: float = 2.0, slippage: int = 5) -> None:
        super().__init__(ex, fv, rng, link, rate)
        self.mean_qty = mean_qty
        self.slippage = slippage

    def act(self) -> None:
        self.sweep(self._side(), self._qty(self.mean_qty), self.slippage)
