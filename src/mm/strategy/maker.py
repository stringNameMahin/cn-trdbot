from __future__ import annotations

from collections.abc import Callable

from mm.accounting.ledger import Ledger
from mm.core.types import Ack, BookTop, Fill, Trade
from mm.risk.gate import Limits, RiskGate
from mm.risk.oms import OrderManager
from mm.strategy.interface import Gateway, Strategy
from mm.strategy.quoting import QuoteManager


class MarketMaker:
    """Venue callbacks in, quotes out. Everything goes through the risk gate.

    If the strategy throws, we pull every order and stop quoting for the
    rest of the session. Acks and fills keep being processed after that so
    the books stay right.
    """

    def __init__(self, strategy: Strategy, limits: Limits, gateway: Gateway, clock: Callable[[], int]) -> None:
        self.strategy = strategy
        self.clock = clock
        self.oms = OrderManager()
        self.gate = RiskGate(limits, self.oms)
        self.quotes = QuoteManager(self.oms, self.gate, gateway)
        self.ledger = Ledger()
        self.halted = False
        self.error: str | None = None
        self.decisions = 0

    def on_market(self, top: BookTop, trades: list[Trade]) -> None:
        if self.halted:
            return
        now = self.clock()
        try:
            self.strategy.on_book(top, now)
            for t in trades:
                self.strategy.on_trade(t, now)
        except Exception as e:
            self.halt(f"strategy error: {e!r}")
            return
        self._requote(now)

    def on_ack(self, ack: Ack) -> None:
        self.oms.on_ack(ack)

    def on_fill(self, fill: Fill) -> None:
        self.oms.on_fill(fill)
        self.ledger.apply(fill.side, fill.price, fill.qty, fill.fee)
        if self.halted:
            return
        now = self.clock()
        try:
            self.strategy.on_fill(fill, now)
        except Exception as e:
            self.halt(f"strategy error: {e!r}")
            return
        self._requote(now)

    def halt(self, reason: str) -> None:
        if self.halted:
            return
        self.halted = True
        self.gate.halted = True
        self.error = reason
        self.quotes.cancel_all()

    def _requote(self, now: int) -> None:
        try:
            intent = self.strategy.desired_quotes(now, self.oms.position)
        except Exception as e:
            self.halt(f"strategy error: {e!r}")
            return
        self.decisions += 1
        self.quotes.update(intent, now)
