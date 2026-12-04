from __future__ import annotations

import math

import numpy as np

from mm.core.types import SEC, Side, Tif
from mm.sim.exchange import Exchange, Link
from mm.sim.fundamental import Fundamental


class Agent:
    """Background trader that wakes up as a Poisson process.

    Agents read the book directly when they wake, but their orders still pay
    their link latency. They don't listen for acks or fills.

    self_excite(n, decay_s) turns the wakeups into a Hawkes process: each one
    raises the rate for a while (time constant decay_s), so activity comes in
    clusters. n is the share of wakeups set off by earlier ones; the baseline
    is scaled by (1 - n) so the long-run rate is still `rate`.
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
        self.excite = 0.0
        self._beta = 0.0
        self._excess = 0.0

    def self_excite(self, n: float, decay_s: float) -> None:
        if not 0 <= n < 1 or decay_s <= 0:
            raise ValueError("need 0 <= n < 1 and decay_s > 0")
        self.excite = n
        self._beta = 1.0 / decay_s

    def start(self) -> None:
        self.loop.after(self._gap(), self._wake)

    def act(self) -> None:
        raise NotImplementedError

    def _gap(self) -> int:
        if not self.excite:
            return max(1, int(self.rng.exponential(SEC / self.rate)))
        # exact draw for an exponential kernel (Dassios and Zhao 2013): the
        # sooner of a baseline arrival and one from the boost that's fading
        s = self.rng.exponential(1.0 / (self.rate * (1 - self.excite)))
        if self._excess > 0:
            d = 1.0 + self._beta * math.log(1.0 - self.rng.random()) / self._excess
            if d > 0:
                s = min(s, -math.log(d) / self._beta)
        self._excess *= math.exp(-self._beta * s)
        return max(1, int(s * SEC))

    def _wake(self) -> None:
        self._excess += self.excite * self._beta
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
