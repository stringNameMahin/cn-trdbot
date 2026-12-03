from __future__ import annotations

import numpy as np

from mm.core.types import SEC, Side, Tif
from mm.sim.exchange import Exchange, Link
from mm.sim.fundamental import Fundamental


class Agent:
    """Background trader that wakes up as a Poisson process.

    Agents read the book directly when they wake, but their orders still pay
    their link latency. They don't listen for acks or fills.
    """

    def __init__(self, ex: Exchange, fv: Fundamental, rng: np.random.Generator, link: Link, rate: float) -> None:
        if rate <= 0:
            raise ValueError("rate must be positive")
        self.ex = ex
        self.loop = ex.loop
        self.fv = fv
        self.rng = rng
        self.rate = rate
        self.owner = ex.join(None, link, rng)
        self.sent = 0

    def start(self) -> None:
        self.loop.after(self._gap(), self._wake)

    def act(self) -> None:
        raise NotImplementedError

    def _gap(self) -> int:
        return max(1, int(self.rng.exponential(SEC / self.rate)))

    def _wake(self) -> None:
        self.act()
        self.loop.after(self._gap(), self._wake)

    def _qty(self, mean: float) -> int:
        return int(self.rng.geometric(1.0 / mean)) if mean > 1 else 1

    def _side(self) -> Side:
        return Side.BUY if self.rng.random() < 0.5 else Side.SELL

    def send(self, side: Side, price: int | None, qty: int, tif: Tif) -> int:
        self.sent += 1
        self.ex.send_new(self.owner, self.sent, side, price, qty, tif)
        return self.sent

    def sweep(self, side: Side, qty: int, slippage: int) -> None:
        """Aggressive IOC up to `slippage` ticks through the far touch."""
        if side is Side.BUY:
            ask = self.ex.book.best_ask()
            if ask is not None:
                self.send(side, ask + slippage, qty, Tif.IOC)
        else:
            bid = self.ex.book.best_bid()
            if bid is not None and bid - slippage > 0:
                self.send(side, bid - slippage, qty, Tif.IOC)
