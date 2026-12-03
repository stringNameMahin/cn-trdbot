from __future__ import annotations

from collections import deque

from mm.core.invariants import InvariantError
from mm.core.types import CASH_SCALE, Match, Side


def tick_mark(price: int) -> int:
    return price * CASH_SCALE


def mid_mark(bid: int, ask: int) -> int:
    # CASH_SCALE is even, so a half-tick mid is still an exact int
    return (bid + ask) * CASH_SCALE // 2


class Ledger:
    """Cash, position and PnL for one account, all exact ints.

    Open lots are matched FIFO, so equity always splits exactly into
    realized + unrealized - fees.
    """

    __slots__ = ("position", "peak", "cash", "fees", "realized", "volume", "fills", "_lots")

    def __init__(self) -> None:
        self.position = 0
        self.peak = 0
        self.cash = 0
        self.fees = 0
        self.realized = 0
        self.volume = 0
        self.fills = 0
        self._lots: deque[list[int]] = deque()  # [price, signed qty], all one sign

    def apply(self, side: Side, price: int, qty: int, fee: int) -> None:
        signed = int(side) * qty
        self.cash -= signed * price * CASH_SCALE + fee
        self.fees += fee
        self.volume += qty
        self.fills += 1

        left = signed
        lots = self._lots
        while left and lots and (lots[0][1] > 0) != (left > 0):
            lot = lots[0]
            close = min(abs(left), abs(lot[1]))
            sign = 1 if lot[1] > 0 else -1
            self.realized += sign * close * (price - lot[0]) * CASH_SCALE
            lot[1] -= sign * close
            left += sign * close
            if lot[1] == 0:
                lots.popleft()
        if left:
            lots.append([price, left])
        self.position += signed
        if abs(self.position) > self.peak:
            self.peak = abs(self.position)

    def unrealized(self, mark: int) -> int:
        return sum(q * (mark - px * CASH_SCALE) for px, q in self._lots)

    def equity(self, mark: int) -> int:
        return self.cash + self.position * mark


class Accounts:
    """Every participant's ledger plus the venue's fee account."""

    def __init__(self) -> None:
        self.ledgers: dict[int, Ledger] = {}
        self.fee_income = 0

    def __getitem__(self, owner: int) -> Ledger:
        return self.ledgers[owner]

    def open(self, owner: int) -> Ledger:
        if owner in self.ledgers:
            raise ValueError(f"account {owner} already open")
        led = self.ledgers[owner] = Ledger()
        return led

    def settle(self, m: Match, maker_rate: int, taker_rate: int) -> tuple[int, int]:
        maker_fee = m.qty * maker_rate
        taker_fee = m.qty * taker_rate
        self.ledgers[m.maker_owner].apply(m.aggressor.opposite, m.price, m.qty, maker_fee)
        self.ledgers[m.taker_owner].apply(m.aggressor, m.price, m.qty, taker_fee)
        self.fee_income += maker_fee + taker_fee
        return maker_fee, taker_fee

    def check(self) -> None:
        pos = sum(led.position for led in self.ledgers.values())
        cash = sum(led.cash for led in self.ledgers.values()) + self.fee_income
        if pos != 0:
            raise InvariantError(f"positions do not net to zero: {pos}")
        if cash != 0:
            raise InvariantError(f"cash is not conserved: off by {cash}")
