from __future__ import annotations

from mm.core.types import Side, Tif
from mm.sim.agents.base import Agent


class Spoofer(Agent):
    """Fakes depth to drag a depth-reading maker's fair value, then trades against it.

    On a wake it joins the best bid (or ask) with a big post-only order it
    never means to trade. The touch price stays put, only the displayed size
    changes, so a microprice moves toward the other side. hold_us later, if
    someone has stepped in ahead of the fake bid, it sells into them with an
    IOC (buys, for a fake ask). Then it pulls the fake order either way.
    """

    def __init__(self, ex, fv, rng, link, rate: float, size: int = 30, qty: int = 3, hold_us: int = 4000):
        super().__init__(ex, fv, rng, link, rate)
        if size < 1 or qty < 1 or hold_us < 0:
            raise ValueError("need size, qty >= 1 and hold_us >= 0")
        self.size = size
        self.qty = qty
        self.hold_us = hold_us
        self.busy = False
        self.spoofs = 0
        self.strikes = 0

    def act(self) -> None:
        if self.busy:
            return
        bid, ask = self.ex.book.best_bid(), self.ex.book.best_ask()
        if bid is None or ask is None:
            return
        fake = self._side()
        ref = bid if fake is Side.BUY else ask
        cid = self.send(fake, ref, self.size, Tif.POST)
        self.busy = True
        self.spoofs += 1
        self.loop.after(self.hold_us, self._strike, fake, ref, cid)

    def _strike(self, fake: Side, ref: int, cid: int) -> None:
        book = self.ex.book
        if fake is Side.BUY:
            bid = book.best_bid()
            if bid is not None and bid > ref:
                self.send(Side.SELL, bid, self.qty, Tif.IOC)
                self.strikes += 1
        else:
            ask = book.best_ask()
            if ask is not None and ask < ref:
                self.send(Side.BUY, ask, self.qty, Tif.IOC)
                self.strikes += 1
        self.ex.send_cancel(self.owner, cid)
        self.busy = False
