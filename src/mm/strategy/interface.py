from __future__ import annotations

from typing import Protocol

from mm.core.types import BookTop, Fill, QuoteIntent, Side, Tif, Trade


class Strategy(Protocol):
    def on_book(self, top: BookTop, now_us: int) -> None: ...

    def on_trade(self, trade: Trade, now_us: int) -> None: ...

    def on_fill(self, fill: Fill, now_us: int) -> None: ...

    def desired_quotes(self, now_us: int, position: int) -> QuoteIntent: ...


class Gateway(Protocol):
    """Anything that can carry our orders to a venue: the simulator now, a tournament adapter later."""

    def submit(self, cid: int, side: Side, price: int, qty: int, tif: Tif) -> None: ...

    def cancel(self, cid: int) -> None: ...
