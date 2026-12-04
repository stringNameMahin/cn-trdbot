from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from mm.core.types import Ack, AckKind, Fill, Side, Tif


class State(Enum):
    PENDING_NEW = "pending_new"
    LIVE = "live"
    PENDING_CANCEL = "pending_cancel"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


TERMINAL = frozenset({State.FILLED, State.CANCELLED, State.REJECTED})

ALLOWED = {
    State.PENDING_NEW: {State.LIVE, State.PENDING_CANCEL, State.FILLED, State.CANCELLED, State.REJECTED},
    State.LIVE: {State.PENDING_CANCEL, State.FILLED, State.CANCELLED},
    # a cancel can be rejected while the order is still alive, so it goes back to LIVE
    State.PENDING_CANCEL: {State.LIVE, State.FILLED, State.CANCELLED, State.REJECTED},
}


class OmsError(Exception):
    pass


@dataclass(slots=True)
class OmsOrder:
    oid: int
    side: Side
    price: int
    qty: int
    tif: Tif
    sent_us: int
    remaining: int
    state: State = State.PENDING_NEW
    acked: bool = False


class OrderManager:
    """Our view of our own orders, built only from what we sent and what came back.

    An order counts toward exposure from the moment we send it until a
    terminal message arrives. A cancel request does not reduce exposure,
    the cancel ack does.
    """

    def __init__(self) -> None:
        self.orders: dict[int, OmsOrder] = {}
        self.position = 0
        self.exposure = {Side.BUY: 0, Side.SELL: 0}
        self.late_cancel_rejects = 0
        self._next_oid = 1

    def new(self, side: Side, price: int, qty: int, tif: Tif, now_us: int) -> OmsOrder:
        o = OmsOrder(self._next_oid, side, price, qty, tif, now_us, qty)
        self._next_oid += 1
        self.orders[o.oid] = o
        self.exposure[side] += qty
        return o

    def request_cancel(self, oid: int) -> bool:
        o = self.orders.get(oid)
        if o is None or o.state not in (State.PENDING_NEW, State.LIVE):
            return False
        self._move(o, State.PENDING_CANCEL)
        return True

    def on_ack(self, ack: Ack) -> None:
        o = self.orders.get(ack.oid)
        if o is None:
            # cancel that lost the race against a fill or another cancel
            if ack.kind is AckKind.CANCEL_REJECTED:
                self.late_cancel_rejects += 1
                return
            raise OmsError(f"{ack.kind.value} for unknown order {ack.oid}")

        if ack.kind is AckKind.ACCEPTED:
            if o.acked:
                raise OmsError(f"order {o.oid} acked twice")
            o.acked = True
            if o.state is State.PENDING_NEW:
                self._move(o, State.LIVE)
        elif ack.kind is AckKind.REJECTED:
            if o.acked:
                # it may still be resting, so dropping its exposure here would be unsafe
                raise OmsError(f"order {o.oid} rejected after it was accepted")
            self._move(o, State.REJECTED)
        elif ack.kind is AckKind.CANCELLED:
            self._move(o, State.CANCELLED)
        elif ack.kind is AckKind.CANCEL_REJECTED:
            if o.state is State.PENDING_CANCEL:
                self._move(o, State.LIVE)

    def on_fill(self, fill: Fill) -> None:
        o = self.orders.get(fill.oid)
        if o is None:
            raise OmsError(f"fill for unknown or finished order {fill.oid}")
        if fill.side is not o.side or fill.qty <= 0 or fill.qty > o.remaining:
            raise OmsError(f"bad fill {fill} for {o}")
        o.remaining -= fill.qty
        self.exposure[o.side] -= fill.qty
        self.position += int(o.side) * fill.qty
        if o.remaining == 0:
            self._move(o, State.FILLED)

    def working(self, side: Side) -> list[OmsOrder]:
        return [o for o in self.orders.values() if o.side is side and o.state is not State.PENDING_CANCEL]

    def open_orders(self) -> int:
        return len(self.orders)

    def check(self) -> None:
        for side in (Side.BUY, Side.SELL):
            total = sum(o.remaining for o in self.orders.values() if o.side is side)
            if total != self.exposure[side]:
                raise OmsError(f"{side.name} exposure {self.exposure[side]} != {total}")

    def _move(self, o: OmsOrder, to: State) -> None:
        if o.state in TERMINAL or to not in ALLOWED[o.state]:
            raise OmsError(f"illegal transition {o.state.value} -> {to.value} for order {o.oid}")
        o.state = to
        if to in TERMINAL:
            self.exposure[o.side] -= o.remaining
            o.remaining = 0
            del self.orders[o.oid]
