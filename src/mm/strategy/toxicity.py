from __future__ import annotations

import math
from collections import deque

from mm.core.types import SEC, BookTop, Fill, QuoteIntent, Side, Trade
from mm.strategy.estimators import MarkoutTracker, TradeImbalance, clamp
from mm.strategy.glft import Glft


class Toxicity:
    """Adverse-selection defense that sits on top of any quote offsets.

    Three signals, each scaled to [0, 1]:
      as     markouts of our own fills. Can't be faked, but arrives late.
      imb    how one-sided recent taker flow is, as a z-score vs random signs
      burst  burst_n or more of our fills on one side inside burst_window_s
    score is their mean. Response:
      - each side gets a premium equal to how much that side has been losing
        to markouts (Glosten-Milgrom: the spread has to pay for informed flow)
      - both offsets widen by beta * score * half the spread
      - a burst that lines up with the flow pulls that side for cooldown_s
    """

    def __init__(
        self,
        beta: float = 1.0,
        z_on: float = 2.0,
        burst_n: int = 3,
        burst_window_s: float = 2.0,
        cooldown_s: float = 5.0,
        horizon_s: float = 5.0,
        decay_s: float = 30.0,
        imb_n: int = 50,
    ) -> None:
        if beta < 0 or z_on <= 0 or burst_n < 1 or burst_window_s <= 0 or cooldown_s < 0:
            raise ValueError("bad toxicity settings")
        self.beta = beta
        self.z_on = z_on
        self.burst_n = burst_n
        self.burst_us = int(burst_window_s * SEC)
        self.cooldown_us = int(cooldown_s * SEC)
        self.horizon_s = horizon_s
        self.markouts = MarkoutTracker(horizon_s, decay_s=decay_s)
        self.imbalance = TradeImbalance(imb_n)
        self.recent: dict[Side, deque[int]] = {Side.BUY: deque(), Side.SELL: deque()}
        self.pulled_until = {Side.BUY: 0, Side.SELL: 0}
        self.pulls = 0
        self.score = 0.0

    def on_mid(self, mid: float, now_us: int) -> None:
        self.markouts.on_mid(mid, now_us)

    def on_trade(self, trade: Trade) -> None:
        self.imbalance.on_trade(trade)

    def on_fill(self, fill: Fill, mid: float | None, now_us: int) -> None:
        self.markouts.on_fill(fill.side, mid, now_us)
        self.recent[fill.side].append(now_us)
        # our bid getting hit again and again while sellers dominate: step aside
        if self._burst(fill.side, now_us) and int(fill.side) * self.imbalance.z <= -self.z_on:
            if now_us >= self.pulled_until[fill.side]:
                self.pulls += 1
            self.pulled_until[fill.side] = now_us + self.cooldown_us

    def _burst(self, side: Side, now_us: int) -> bool:
        q = self.recent[side]
        while q and q[0] <= now_us - self.burst_us:
            q.popleft()
        return len(q) >= self.burst_n

    def adjust(self, bid_off: float, ask_off: float, sigma: float, now_us: int) -> tuple[float, float]:
        prem_bid = self.markouts.adverse[Side.BUY]
        prem_ask = self.markouts.adverse[Side.SELL]
        typical_move = sigma * math.sqrt(self.horizon_s)
        s_as = min(1.0, (prem_bid + prem_ask) / 2 / typical_move) if typical_move > 0 else 0.0
        s_imb = clamp((abs(self.imbalance.z) - self.z_on) / self.z_on, 0.0, 1.0)
        s_burst = 1.0 if self._burst(Side.BUY, now_us) or self._burst(Side.SELL, now_us) else 0.0
        self.score = (s_as + s_imb + s_burst) / 3
        # widen by adding, never by scaling: a skewed offset can be negative
        pad = self.beta * self.score * max(0.0, (bid_off + ask_off) / 2)
        return bid_off + prem_bid + pad, ask_off + prem_ask + pad

    def allows(self, side: Side, now_us: int) -> bool:
        return now_us >= self.pulled_until[side]


class GlftTox(Glft):
    """GLFT with the toxicity defense layered on its offsets."""

    def __init__(self, *args, toxicity: Toxicity | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.tox = toxicity or Toxicity()

    def on_book(self, top: BookTop, now_us: int) -> None:
        super().on_book(top, now_us)
        if top.two_sided:
            self.tox.on_mid(top.mid, now_us)

    def on_trade(self, trade: Trade, now_us: int) -> None:
        super().on_trade(trade, now_us)
        self.tox.on_trade(trade)

    def on_fill(self, fill: Fill, now_us: int) -> None:
        mid = self.top.mid if self.top is not None and self.top.two_sided else None
        self.tox.on_fill(fill, mid, now_us)

    def offsets(self, now_us: int, position: int) -> tuple[float, float]:
        bid, ask = super().offsets(now_us, position)
        self.last = self.tox.adjust(bid, ask, self.vol.sigma, now_us)
        return self.last

    def desired_quotes(self, now_us: int, position: int) -> QuoteIntent:
        intent = super().desired_quotes(now_us, position)
        return QuoteIntent(
            intent.bid if self.tox.allows(Side.BUY, now_us) else None,
            intent.ask if self.tox.allows(Side.SELL, now_us) else None,
            intent.fair,
        )
