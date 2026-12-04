from __future__ import annotations

from dataclasses import dataclass, field

from mm.core.orderbook import OrderBook
from mm.core.types import Match, Order, Reject, Side, Tif


@dataclass(slots=True)
class Result:
    oid: int
    matches: list[Match] = field(default_factory=list)
    stp_cancels: list[Order] = field(default_factory=list)
    rested: bool = False
    cancelled_qty: int = 0
    reject: Reject | None = None


class MatchingEngine:
    """Price-time priority matching for one instrument.

    Fills happen at the resting order's price. Self-trade prevention cancels
    the resting order and keeps matching. Bad input gives a reject code,
    never an exception.
    """

    def __init__(self, book: OrderBook | None = None) -> None:
        self.book = book if book is not None else OrderBook()

    def submit(self, order: Order, tif: Tif = Tif.GTC) -> Result:
        res = Result(order.oid)
        if type(order.qty) is not int or order.qty <= 0:
            res.reject = Reject.BAD_QTY
        elif order.price is not None and (type(order.price) is not int or order.price <= 0):
            res.reject = Reject.BAD_PRICE
        elif order.price is None and tif is not Tif.IOC:
            res.reject = Reject.BAD_PRICE
        elif order.oid in self.book.orders:
            res.reject = Reject.DUPLICATE_ID
        elif tif is Tif.POST and self._would_cross(order):
            res.reject = Reject.WOULD_CROSS
        if res.reject is not None:
            return res

        self._match(order, res)

        if order.remaining:
            if tif is Tif.IOC:
                res.cancelled_qty = order.remaining
                order.cancelled += order.remaining
                order.remaining = 0
            else:
                self.book.add(order)
                res.rested = True
        return res

    def cancel(self, oid: int) -> Order | None:
        order = self.book.remove(oid)
        if order is not None:
            order.cancelled += order.remaining
            order.remaining = 0
        return order

    def _would_cross(self, order: Order) -> bool:
        if order.side is Side.BUY:
            ask = self.book.best_ask()
            return ask is not None and order.price >= ask
        bid = self.book.best_bid()
        return bid is not None and order.price <= bid

    def _match(self, taker: Order, res: Result) -> None:
        buying = taker.side is Side.BUY
        levels = self.book.asks if buying else self.book.bids
        index = self.book.orders
        limit = taker.price

        while taker.remaining and levels:
            price, level = levels.peekitem(0 if buying else -1)
            if limit is not None and (price > limit if buying else price < limit):
                break
            orders = level.orders
            while taker.remaining and orders:
                maker = next(iter(orders.values()))
                if maker.owner == taker.owner:
                    del orders[maker.oid]
                    del index[maker.oid]
                    level.qty -= maker.remaining
                    maker.cancelled += maker.remaining
                    maker.remaining = 0
                    res.stp_cancels.append(maker)
                    continue
                qty = min(taker.remaining, maker.remaining)
                maker.remaining -= qty
                maker.filled += qty
                taker.remaining -= qty
                taker.filled += qty
                level.qty -= qty
                res.matches.append(
                    Match(price, qty, maker.oid, taker.oid, maker.owner, taker.owner, taker.side)
                )
                if not maker.remaining:
                    del orders[maker.oid]
                    del index[maker.oid]
            if not orders:
                del levels[price]
