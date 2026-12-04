from __future__ import annotations

import math

from mm.core.types import BookTop, QuoteIntent, Side, Tif
from mm.risk.gate import RiskGate
from mm.risk.oms import OrderManager
from mm.strategy.interface import Gateway


def round_quotes(fair: float, bid_off: float, ask_off: float, top: BookTop) -> tuple[int | None, int | None]:
    """Snap theoretical quotes to ticks, always rounding away from fair.

    Also keeps us post-only against the touch we last saw. Returns
    (bid, ask) with bid < ask, either one None if it can't be placed.
    """
    bid = math.floor(fair - bid_off)
    ask = math.ceil(fair + ask_off)
    if bid >= ask:
        # skew can push the theoretical quotes through each other; quote around their midpoint
        c = fair + (ask_off - bid_off) / 2
        bid, ask = math.ceil(c) - 1, math.floor(c) + 1
    if top.ask is not None:
        bid = min(bid, top.ask - 1)
    if top.bid is not None:
        ask = max(ask, top.bid + 1)
    return (bid if bid > 0 else None), (ask if ask > 0 else None)


class QuoteManager:
    """Turns the quotes we want into the smallest set of cancels and new orders.

    A resting order is kept if it is at most `tolerance` ticks less
    aggressive than what we want. It is never kept if it is more
    aggressive, so the tolerance can only make us safer, not riskier.
    Nothing is kept on a side the soft limit has shut.
    """

    def __init__(
        self, oms: OrderManager, gate: RiskGate, gateway: Gateway, tif: Tif = Tif.POST, tolerance: int = 0
    ) -> None:
        if tolerance < 0:
            raise ValueError("tolerance must be >= 0")
        self.oms = oms
        self.gate = gate
        self.gateway = gateway
        self.tif = tif
        self.tolerance = tolerance
        self.sent = 0
        self.cancelled = 0

    def _close_enough(self, side: Side, have: int, want: int) -> bool:
        behind = want - have if side is Side.BUY else have - want
        return 0 <= behind <= self.tolerance

    def update(self, intent: QuoteIntent, now_us: int) -> None:
        for side, want in ((Side.BUY, intent.bid), (Side.SELL, intent.ask)):
            keep = None
            shut = self.gate.soft_blocked(side)
            for o in self.oms.working(side):
                if (
                    want is not None
                    and not shut
                    and keep is None
                    and o.remaining <= want.qty
                    and self._close_enough(side, o.price, want.price)
                ):
                    keep = o
                else:
                    self._cancel(o.oid)
            if want is None or keep is not None:
                continue
            if self.gate.check(side, want.price, want.qty, intent.fair) is None:
                o = self.oms.new(side, want.price, want.qty, self.tif, now_us)
                self.gateway.submit(o.oid, side, o.price, o.qty, self.tif)
                self.sent += 1

    def cancel_all(self) -> None:
        for oid in list(self.oms.orders):
            self._cancel(oid)

    def _cancel(self, oid: int) -> None:
        if self.oms.request_cancel(oid):
            self.gateway.cancel(oid)
            self.cancelled += 1
