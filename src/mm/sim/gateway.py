from __future__ import annotations

from mm.core.types import Side, Tif
from mm.sim.exchange import Exchange


class SimGateway:
    """Gateway into the simulated exchange. `owner` is set once we've joined."""

    def __init__(self, ex: Exchange) -> None:
        self.ex = ex
        self.owner = 0

    def submit(self, cid: int, side: Side, price: int, qty: int, tif: Tif) -> None:
        self.ex.send_new(self.owner, cid, side, price, qty, tif)

    def cancel(self, cid: int) -> None:
        self.ex.send_cancel(self.owner, cid)
