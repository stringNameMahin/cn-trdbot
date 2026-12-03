from __future__ import annotations

import math

from mm.core.types import BookTop, Fill, Quote, QuoteIntent, Trade
from mm.strategy.estimators import EwmaVol, FillIntensity, fair_value
from mm.strategy.quoting import round_quotes


def glft_offsets(sigma: float, a: float, k: float, gamma: float, q: float) -> tuple[float, float]:
    """Long-horizon optimal quote distances from Gueant, Lehalle, Fernandez-Tapia (2013).

    sigma in ticks/sqrt(s), a in fills/s, k per tick, q in quote lots.
    Returns (bid offset, ask offset) in ticks from fair value.
    Spread is 2*c1 + c2 and the reservation price shifts by -q*c2, so being
    long lowers both quotes.
    """
    if sigma < 0 or a <= 0 or k <= 0 or gamma <= 0:
        raise ValueError("need sigma >= 0 and a, k, gamma > 0")
    x = gamma / k
    if x < 1e-9:
        c1 = 1.0 / k
        base = math.e
    else:
        c1 = math.log1p(x) / gamma
        base = math.exp((1.0 + 1.0 / x) * math.log1p(x))
    c2 = math.sqrt(sigma * sigma * gamma / (2.0 * k * a) * base)
    half = c1 + c2 / 2
    return half + q * c2, half - q * c2


class Glft:
    """GLFT quotes with sigma, A and k estimated online. No hand-set spread anywhere."""

    def __init__(
        self,
        gamma: float,
        size: int,
        vol: EwmaVol | None = None,
        intensity: FillIntensity | None = None,
        max_adj: float = 0.5,
        min_half_spread: float = 0.5,
    ) -> None:
        if gamma <= 0 or size <= 0:
            raise ValueError("need gamma > 0 and size > 0")
        self.gamma = gamma
        self.size = size
        self.vol = vol or EwmaVol()
        self.intensity = intensity or FillIntensity()
        self.max_adj = max_adj
        self.min_half_spread = min_half_spread
        self.top: BookTop | None = None
        self.fair: float | None = None
        self.last = (0.0, 0.0)

    def on_book(self, top: BookTop, now_us: int) -> None:
        self.top = top
        fv = fair_value(top, self.max_adj)
        if fv is not None:
            self.fair = fv
            self.vol.update(top.mid, now_us)

    def on_trade(self, trade: Trade, now_us: int) -> None:
        self.intensity.on_trade(trade, self.fair, now_us)

    def on_fill(self, fill: Fill, now_us: int) -> None:
        pass

    def offsets(self, now_us: int, position: int) -> tuple[float, float]:
        a, k = self.intensity.params(now_us)
        bid, ask = glft_offsets(self.vol.sigma, a, k, self.gamma, position / self.size)
        floor = self.min_half_spread
        # skew may move a quote through fair, but the total spread never goes below the floor
        width = bid + ask
        if width < 2 * floor:
            pad = floor - width / 2
            bid, ask = bid + pad, ask + pad
        if self.top is not None and not self.top.two_sided:
            # double the width, keep the skew (scaling a negative offset would tighten it)
            half = (bid + ask) / 2
            bid, ask = bid + half, ask + half
        self.last = (bid, ask)
        return bid, ask

    def desired_quotes(self, now_us: int, position: int) -> QuoteIntent:
        if self.top is None or self.fair is None:
            return QuoteIntent()
        bid_off, ask_off = self.offsets(now_us, position)
        bid, ask = round_quotes(self.fair, bid_off, ask_off, self.top)
        return QuoteIntent(
            Quote(bid, self.size) if bid is not None else None,
            Quote(ask, self.size) if ask is not None else None,
            self.fair,
        )
