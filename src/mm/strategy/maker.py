from __future__ import annotations

from collections.abc import Callable

from mm.accounting.ledger import Ledger, mid_mark
from mm.core.types import CASH_SCALE, Ack, BookTop, Fill, Quote, QuoteIntent, Side, Trade
from mm.risk.gate import Limits, RiskGate
from mm.risk.killswitch import KillSwitch
from mm.risk.oms import OrderManager
from mm.strategy.interface import Gateway, Strategy
from mm.strategy.quoting import QuoteManager


class MarketMaker:
    """Venue callbacks in, quotes out. Everything goes through the risk gate.

    If the strategy throws, we pull every order and stop quoting for the
    rest of the session. Acks and fills keep being processed after that so
    the books stay right.
    """

    def __init__(
        self,
        strategy: Strategy,
        limits: Limits,
        gateway: Gateway,
        clock: Callable[[], int],
        tolerance: int = 0,
        killswitch: KillSwitch | None = None,
    ) -> None:
        self.strategy = strategy
        self.killswitch = killswitch
        self.clock = clock
        self.oms = OrderManager()
        self.gate = RiskGate(limits, self.oms)
        self.quotes = QuoteManager(self.oms, self.gate, gateway, tolerance=tolerance)
        self.ledger = Ledger()
        self.halted = False
        self.error: str | None = None
        self.decisions = 0

    def on_market(self, top: BookTop, trades: list[Trade], own: dict[tuple[Side, int], int] | None = None) -> None:
        if self.halted:
            return
        now = self.clock()
        try:
            # the trades happened before this snapshot, so they go first
            for t in trades:
                self.strategy.on_trade(t, now)
            self.strategy.on_book(self.without_own(top, own), now)
        except Exception as e:
            self.halt(f"strategy error: {e!r}")
            return
        if self.killswitch is not None and top.two_sided:
            ks = self.killswitch
            if ks.on_equity(self.ledger.equity(mid_mark(top.bid, top.ask)) / CASH_SCALE, now):
                self.halt(f"kill switch: {ks.reason}")
                return
            if ks.on_mid(top.mid, now):
                self.quotes.cancel_all()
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

    def without_own(self, top: BookTop, own: dict[tuple[Side, int], int] | None = None) -> BookTop:
        """The book as everyone else sees it, minus our open orders.

        Without this the strategy reads its own quote as market liquidity,
        moves fair value, requotes, and chases itself around a thin book.
        Best is `own` from the venue: exactly what was ours in this snapshot.
        If the venue can't tell us, fall back to every order the OMS knows,
        pending ones included. That guess is wrong while orders are in
        flight, and it can eat someone else's size at a price we share.
        """
        if not top.bid_depth and not top.ask_depth:
            return top
        if own is None:
            own = {}
            for o in self.oms.orders.values():
                key = (o.side, o.price)
                own[key] = own.get(key, 0) + o.remaining
        if not own:
            return top
        bids = tuple((p, q - own.get((Side.BUY, p), 0)) for p, q in top.bid_depth if q > own.get((Side.BUY, p), 0))
        asks = tuple((p, q - own.get((Side.SELL, p), 0)) for p, q in top.ask_depth if q > own.get((Side.SELL, p), 0))
        return BookTop.from_depth(top.ts, bids, asks)

    def halt(self, reason: str) -> None:
        if self.halted:
            return
        self.halted = True
        self.gate.halted = True
        self.error = reason
        self.quotes.cancel_all()

    def _requote(self, now: int) -> None:
        if self.killswitch is not None and not self.killswitch.allows(now):
            return
        try:
            intent = self.strategy.desired_quotes(now, self.oms.position)
        except Exception as e:
            self.halt(f"strategy error: {e!r}")
            return
        if not isinstance(intent, QuoteIntent) or not (_ok(intent.bid) and _ok(intent.ask)):
            self.halt(f"strategy error: bad quotes {intent!r}")
            return
        self.decisions += 1
        self.quotes.update(intent, now)


def _ok(q: Quote | None) -> bool:
    # prices and sizes have to be ints; whether they're sane is the gate's call
    return q is None or (isinstance(q, Quote) and type(q.price) is int and type(q.qty) is int)
