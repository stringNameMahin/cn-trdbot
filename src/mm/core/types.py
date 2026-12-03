from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum

# Prices are int ticks, sizes are int lots, time is int microseconds.
# Cash is int milli-ticks per lot so fees and half-tick mids stay exact.
CASH_SCALE = 1000
MS = 1_000
SEC = 1_000_000


class Side(IntEnum):
    BUY = 1
    SELL = -1

    @property
    def opposite(self) -> Side:
        return Side.SELL if self is Side.BUY else Side.BUY


class Tif(Enum):
    GTC = "gtc"
    IOC = "ioc"
    POST = "post"


class Reject(Enum):
    BAD_QTY = "bad_qty"
    BAD_PRICE = "bad_price"
    DUPLICATE_ID = "duplicate_id"
    UNKNOWN_ORDER = "unknown_order"
    WOULD_CROSS = "would_cross"


class AckKind(Enum):
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    CANCELLED = "cancelled"
    CANCEL_REJECTED = "cancel_rejected"


@dataclass(slots=True)
class Order:
    oid: int
    owner: int
    side: Side
    price: int | None  # None means market order
    qty: int
    remaining: int = field(init=False)
    filled: int = 0
    cancelled: int = 0

    def __post_init__(self) -> None:
        self.remaining = self.qty


@dataclass(frozen=True, slots=True)
class Match:
    price: int
    qty: int
    maker_oid: int
    taker_oid: int
    maker_owner: int
    taker_owner: int
    aggressor: Side


@dataclass(frozen=True, slots=True)
class Trade:
    ts: int
    price: int
    qty: int
    aggressor: Side


@dataclass(frozen=True, slots=True)
class Fill:
    ts: int
    oid: int
    side: Side
    price: int
    qty: int
    maker: bool
    fee: int


@dataclass(frozen=True, slots=True)
class Ack:
    ts: int
    oid: int
    kind: AckKind
    reason: Reject | None = None
    qty: int = 0


@dataclass(frozen=True, slots=True)
class BookTop:
    ts: int
    bid: int | None
    bid_qty: int
    ask: int | None
    ask_qty: int
    # a few levels of (price, qty) per side, best first; empty if the feed has no depth
    bid_depth: tuple[tuple[int, int], ...] = ()
    ask_depth: tuple[tuple[int, int], ...] = ()

    @classmethod
    def from_depth(cls, ts: int, bids: tuple, asks: tuple) -> BookTop:
        return cls(
            ts,
            bids[0][0] if bids else None,
            bids[0][1] if bids else 0,
            asks[0][0] if asks else None,
            asks[0][1] if asks else 0,
            bids,
            asks,
        )

    @property
    def two_sided(self) -> bool:
        return self.bid is not None and self.ask is not None

    @property
    def mid(self) -> float | None:
        if self.bid is None or self.ask is None:
            return None
        return (self.bid + self.ask) / 2

    @property
    def spread(self) -> int | None:
        if self.bid is None or self.ask is None:
            return None
        return self.ask - self.bid


@dataclass(frozen=True, slots=True)
class Quote:
    price: int
    qty: int


@dataclass(frozen=True, slots=True)
class QuoteIntent:
    bid: Quote | None = None
    ask: Quote | None = None
    fair: float | None = None
