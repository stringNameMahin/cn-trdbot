from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from mm.accounting.ledger import Accounts
from mm.core.matching import MatchingEngine
from mm.core.types import Ack, AckKind, BookTop, Fill, Match, Order, Reject, Side, Tif, Trade
from mm.sim.engine import EventLoop


@dataclass(frozen=True, slots=True)
class Link:
    latency_us: int
    md_latency_us: int = 0
    jitter_us: int = 0


class Member:
    __slots__ = ("owner", "handler", "link", "rng", "subscribed", "oid_of", "last_in", "last_out", "last_md")

    def __init__(self, owner: int, handler: Any, link: Link, rng: np.random.Generator | None, subscribed: bool):
        self.owner = owner
        self.handler = handler
        self.link = link
        self.rng = rng
        self.subscribed = subscribed
        self.oid_of: dict[int, int] = {}
        self.last_in = 0
        self.last_out = 0
        self.last_md = 0

    def delay(self, base: int) -> int:
        j = self.link.jitter_us
        if j and self.rng is not None:
            return base + int(self.rng.integers(0, j + 1))
        return base


class Exchange:
    """The venue: matching engine plus latency, fees, clearing and market data.

    Each member has its own FIFO channels, so jitter can delay a message but
    never reorder messages on the same channel (like a TCP session).
    Handlers get on_ack(Ack), on_fill(Fill) and, if subscribed,
    on_market(BookTop, list[Trade], own). `own` maps (side, price) to the
    member's own resting qty at publish time, which is what a real member
    gets from an order-level feed plus its own order ids. A member with no
    handler gets nothing back.
    Taps see the same things with zero latency, for measurement only.
    """

    def __init__(self, loop: EventLoop, maker_fee: int = 0, taker_fee: int = 0, depth_levels: int = 3) -> None:
        self.loop = loop
        self.depth_levels = depth_levels
        self.engine = MatchingEngine()
        self.book = self.engine.book
        self.accounts = Accounts()
        self.maker_fee = maker_fee
        self.taker_fee = taker_fee
        self.members: dict[int, Member] = {}
        self.taps: list[Callable[[BookTop, list[Trade]], None]] = []
        self.match_taps: list[Callable[[Match], None]] = []
        self.orders_in = 0
        self.cancels_in = 0
        self.trade_count = 0
        self._subs: list[Member] = []
        self._resting: dict[int, tuple[Member, int]] = {}
        self._next_oid = 1
        self._last_top: tuple | None = None
        self._hash = hashlib.sha256()

    def join(self, handler: Any, link: Link, rng: np.random.Generator | None = None, subscribe: bool = False) -> int:
        owner = len(self.members) + 1
        m = Member(owner, handler, link, rng, subscribe)
        self.members[owner] = m
        self.accounts.open(owner)
        if subscribe:
            if handler is None:
                raise ValueError("a subscriber needs a handler")
            self._subs.append(m)
        return owner

    def top(self) -> BookTop:
        return self.book.top(self.loop.now)

    def digest(self) -> str:
        return self._hash.hexdigest()

    # participant side

    def send_new(self, owner: int, cid: int, side: Side, price: int | None, qty: int, tif: Tif) -> None:
        m = self.members[owner]
        self.loop.at(self._inbound(m), self._on_new, m, cid, side, price, qty, tif)

    def send_cancel(self, owner: int, cid: int) -> None:
        m = self.members[owner]
        self.loop.at(self._inbound(m), self._on_cancel, m, cid)

    # venue side

    def _on_new(self, m: Member, cid: int, side: Side, price: int | None, qty: int, tif: Tif) -> None:
        now = self.loop.now
        self.orders_in += 1
        oid = self._next_oid
        self._next_oid += 1
        res = self.engine.submit(Order(oid, m.owner, side, price, qty), tif)
        self._log(f"N {now} {m.owner} {cid} {int(side)} {price} {qty} {tif.value}")

        if res.reject is not None:
            self._log(f"R {res.reject.value}")
            self._reply(m, "on_ack", Ack(now, cid, AckKind.REJECTED, res.reject))
            return
        self._reply(m, "on_ack", Ack(now, cid, AckKind.ACCEPTED))
        if res.rested:
            self._resting[oid] = (m, cid)
            m.oid_of[cid] = oid

        trades = []
        for x in res.matches:
            for tap in self.match_taps:
                tap(x)
            maker_fee, taker_fee = self.accounts.settle(x, self.maker_fee, self.taker_fee)
            maker, mcid = self._resting[x.maker_oid]
            if x.maker_oid not in self.book:
                del self._resting[x.maker_oid]
                del maker.oid_of[mcid]
            self._reply(maker, "on_fill", Fill(now, mcid, side.opposite, x.price, x.qty, True, maker_fee))
            self._reply(m, "on_fill", Fill(now, cid, side, x.price, x.qty, False, taker_fee))
            trades.append(Trade(now, x.price, x.qty, side))
            self._log(f"M {x.price} {x.qty} {x.maker_oid} {oid}")
        self.trade_count += len(trades)

        for o in res.stp_cancels:
            owner, ocid = self._resting.pop(o.oid)
            del owner.oid_of[ocid]
            self._reply(owner, "on_ack", Ack(now, ocid, AckKind.CANCELLED, None, o.cancelled))
            self._log(f"S {o.oid}")
        if res.cancelled_qty:
            self._reply(m, "on_ack", Ack(now, cid, AckKind.CANCELLED, None, res.cancelled_qty))

        self._publish(trades)

    def _on_cancel(self, m: Member, cid: int) -> None:
        now = self.loop.now
        self.cancels_in += 1
        oid = m.oid_of.pop(cid, None)
        order = self.engine.cancel(oid) if oid is not None else None
        self._log(f"C {now} {m.owner} {cid} {order is not None}")
        if order is None:
            self._reply(m, "on_ack", Ack(now, cid, AckKind.CANCEL_REJECTED, Reject.UNKNOWN_ORDER))
            return
        del self._resting[oid]
        self._reply(m, "on_ack", Ack(now, cid, AckKind.CANCELLED, None, order.cancelled))
        self._publish([])

    def _publish(self, trades: list[Trade]) -> None:
        top = self.book.top(self.loop.now, self.depth_levels)
        key = (top.bid_depth, top.ask_depth)
        if not trades and key == self._last_top:
            return
        self._last_top = key
        now = self.loop.now
        for m in self._subs:
            t = max(now + m.delay(m.link.md_latency_us), m.last_md)
            m.last_md = t
            self.loop.at(t, m.handler.on_market, top, trades, self._own(m))
        for tap in self.taps:
            tap(top, trades)

    def _own(self, m: Member) -> dict[tuple[Side, int], int]:
        own: dict[tuple[Side, int], int] = {}
        for oid in m.oid_of.values():
            o = self.book.orders[oid]
            key = (o.side, o.price)
            own[key] = own.get(key, 0) + o.remaining
        return own

    def _inbound(self, m: Member) -> int:
        t = max(self.loop.now + m.delay(m.link.latency_us), m.last_in)
        m.last_in = t
        return t

    def _reply(self, m: Member, method: str, msg: Any) -> None:
        if m.handler is None:
            return
        t = max(self.loop.now + m.delay(m.link.latency_us), m.last_out)
        m.last_out = t
        self.loop.at(t, getattr(m.handler, method), msg)

    def _log(self, line: str) -> None:
        self._hash.update(line.encode())
        self._hash.update(b"\n")
