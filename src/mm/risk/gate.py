from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from enum import Enum

from mm.core.types import Side
from mm.risk.oms import OrderManager


@dataclass(frozen=True, slots=True)
class Limits:
    max_position: int
    soft_position: int
    max_order_qty: int
    collar: int
    max_open_orders: int

    def __post_init__(self) -> None:
        if not 0 < self.soft_position <= self.max_position:
            raise ValueError("need 0 < soft_position <= max_position")
        if not 0 < self.max_order_qty <= self.max_position:
            raise ValueError("need 0 < max_order_qty <= max_position")
        if self.collar <= 0 or self.max_open_orders <= 0:
            raise ValueError("collar and max_open_orders must be positive")


class Block(Enum):
    HALTED = "halted"
    SIZE = "size"
    PRICE = "price"
    COLLAR = "collar"
    OPEN_ORDERS = "open_orders"
    SOFT_LIMIT = "soft_limit"
    POSITION = "position"


class RiskGate:
    """Last check before anything reaches the venue.

    The position test is worst case: our known position plus every order on
    that side that could still fill (pending, live or pending cancel), plus
    the new one. Fills that are already in flight are covered because the
    order they belong to is still counted in exposure.
    """

    def __init__(self, limits: Limits, oms: OrderManager) -> None:
        self.limits = limits
        self.oms = oms
        self.halted = False
        self.blocks: Counter[Block] = Counter()

    def check(self, side: Side, price: int, qty: int, fair: float | None) -> Block | None:
        why = self._check(side, price, qty, fair)
        if why is not None:
            self.blocks[why] += 1
        return why

    def _check(self, side: Side, price: int, qty: int, fair: float | None) -> Block | None:
        lim = self.limits
        if self.halted:
            return Block.HALTED
        # type() and not isinstance: a bool or a float that happens to be whole is still a bug
        if type(qty) is not int or qty <= 0 or qty > lim.max_order_qty:
            return Block.SIZE
        if type(price) is not int or price <= 0:
            return Block.PRICE
        if fair is None or not math.isfinite(fair) or abs(price - fair) > lim.collar:
            return Block.COLLAR
        if self.oms.open_orders() >= lim.max_open_orders:
            return Block.OPEN_ORDERS
        if self.soft_blocked(side):
            return Block.SOFT_LIMIT
        q = self.oms.position
        if side is Side.BUY:
            if q + self.oms.exposure[Side.BUY] + qty > lim.max_position:
                return Block.POSITION
        elif q - self.oms.exposure[Side.SELL] - qty < -lim.max_position:
            return Block.POSITION
        return None

    def soft_blocked(self, side: Side) -> bool:
        """Past the soft limit only the side that brings us back may quote."""
        q, soft = self.oms.position, self.limits.soft_position
        return q >= soft if side is Side.BUY else q <= -soft

    def worst_case(self) -> tuple[int, int]:
        q = self.oms.position
        return q + self.oms.exposure[Side.BUY], q - self.oms.exposure[Side.SELL]
