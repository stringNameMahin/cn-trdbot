from __future__ import annotations

from sortedcontainers import SortedDict

from mm.core.types import BookTop, Order, Side


class Level:
    __slots__ = ("price", "orders", "qty")

    def __init__(self, price: int) -> None:
        self.price = price
        # dicts keep insertion order, which gives us FIFO for free
        self.orders: dict[int, Order] = {}
        self.qty = 0


class OrderBook:
    def __init__(self) -> None:
        self.bids: SortedDict = SortedDict()
        self.asks: SortedDict = SortedDict()
        self.orders: dict[int, Order] = {}

    def __len__(self) -> int:
        return len(self.orders)

    def __contains__(self, oid: int) -> bool:
        return oid in self.orders

    def levels(self, side: Side) -> SortedDict:
        return self.bids if side is Side.BUY else self.asks

    def best_bid(self) -> int | None:
        return self.bids.peekitem(-1)[0] if self.bids else None

    def best_ask(self) -> int | None:
        return self.asks.peekitem(0)[0] if self.asks else None

    def best_level(self, side: Side) -> Level | None:
        levels = self.levels(side)
        if not levels:
            return None
        return levels.peekitem(-1 if side is Side.BUY else 0)[1]

    def add(self, order: Order) -> None:
        levels = self.levels(order.side)
        level = levels.get(order.price)
        if level is None:
            level = Level(order.price)
            levels[order.price] = level
        level.orders[order.oid] = order
        level.qty += order.remaining
        self.orders[order.oid] = order

    def remove(self, oid: int) -> Order | None:
        order = self.orders.pop(oid, None)
        if order is None:
            return None
        levels = self.levels(order.side)
        level = levels[order.price]
        del level.orders[oid]
        level.qty -= order.remaining
        if not level.orders:
            del levels[order.price]
        return order

    def top(self, ts: int = 0, levels: int = 0) -> BookTop:
        if levels:
            return BookTop.from_depth(ts, tuple(self.depth(Side.BUY, levels)), tuple(self.depth(Side.SELL, levels)))
        b = self.best_level(Side.BUY)
        a = self.best_level(Side.SELL)
        return BookTop(
            ts,
            b.price if b else None,
            b.qty if b else 0,
            a.price if a else None,
            a.qty if a else 0,
        )

    def depth(self, side: Side, n: int) -> list[tuple[int, int]]:
        levels = self.levels(side)
        keys = reversed(levels) if side is Side.BUY else iter(levels)
        out = []
        for price in keys:
            if len(out) == n:
                break
            out.append((price, levels[price].qty))
        return out

    def snapshot(self) -> dict[Side, list[tuple[int, int, int]]]:
        """(price, oid, remaining) per side, best price first, FIFO inside a level."""
        snap = {}
        for side in (Side.BUY, Side.SELL):
            levels = self.levels(side)
            keys = reversed(levels) if side is Side.BUY else iter(levels)
            snap[side] = [(p, o.oid, o.remaining) for p in keys for o in levels[p].orders.values()]
        return snap
