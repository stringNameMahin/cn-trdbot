from __future__ import annotations

from mm.core.orderbook import OrderBook
from mm.core.types import Order, Side


class InvariantError(AssertionError):
    pass


def check_order(o: Order) -> None:
    if min(o.filled, o.remaining, o.cancelled) < 0:
        raise InvariantError(f"negative quantity on order {o.oid}: {o}")
    if o.filled + o.remaining + o.cancelled != o.qty:
        raise InvariantError(f"order {o.oid} does not add up: {o}")


def check_book(book: OrderBook) -> None:
    bid, ask = book.best_bid(), book.best_ask()
    if bid is not None and ask is not None and bid >= ask:
        raise InvariantError(f"crossed book: bid {bid} >= ask {ask}")

    seen = 0
    for side in (Side.BUY, Side.SELL):
        for price, level in book.levels(side).items():
            if level.price != price:
                raise InvariantError(f"level keyed {price} holds price {level.price}")
            if not level.orders:
                raise InvariantError(f"empty level left at {price}")
            total = 0
            for oid, o in level.orders.items():
                if book.orders.get(oid) is not o:
                    raise InvariantError(f"order {oid} missing from index")
                if o.side is not side or o.price != price:
                    raise InvariantError(f"order {oid} sits on the wrong level")
                if o.remaining <= 0:
                    raise InvariantError(f"order {oid} rests with no quantity")
                check_order(o)
                total += o.remaining
            if total != level.qty:
                raise InvariantError(f"level {price} qty {level.qty} != sum {total}")
            seen += len(level.orders)
    if seen != len(book.orders):
        raise InvariantError(f"index has {len(book.orders)} orders, levels have {seen}")
