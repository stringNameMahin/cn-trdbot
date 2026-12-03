from __future__ import annotations

from mm.core.types import BookTop, Fill, Quote, QuoteIntent, Trade
from mm.strategy.quoting import round_quotes


class FixedSpread:
    """Fixed distance around the mid, no skew, no learning. A baseline, not a strategy."""

    def __init__(self, half_spread: float, size: int) -> None:
        if half_spread < 0 or size <= 0:
            raise ValueError("need half_spread >= 0 and size > 0")
        self.half_spread = half_spread
        self.size = size
        self.top: BookTop | None = None
        self.fair: float | None = None

    def on_book(self, top: BookTop, now_us: int) -> None:
        self.top = top
        if top.two_sided:
            self.fair = top.mid

    def on_trade(self, trade: Trade, now_us: int) -> None:
        pass

    def on_fill(self, fill: Fill, now_us: int) -> None:
        pass

    def desired_quotes(self, now_us: int, position: int) -> QuoteIntent:
        if self.top is None or self.fair is None:
            return QuoteIntent()
        h = self.half_spread
        if not self.top.two_sided:
            h *= 2
        bid, ask = round_quotes(self.fair, h, h, self.top)
        return QuoteIntent(
            Quote(bid, self.size) if bid is not None else None,
            Quote(ask, self.size) if ask is not None else None,
            self.fair,
        )
