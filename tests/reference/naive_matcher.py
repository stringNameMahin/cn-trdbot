"""A slow, obviously-correct matcher used only as a test oracle.

It keeps one flat list of resting orders and rescans it for every fill.
No sorted containers, no per-level bookkeeping, nothing clever.
"""

from dataclasses import dataclass

from mm.core.types import Reject, Side, Tif


@dataclass
class Resting:
    seq: int
    oid: int
    owner: int
    side: Side
    price: int
    remaining: int


class NaiveMatcher:
    def __init__(self):
        self.resting: list[Resting] = []
        self.seq = 0

    def submit(self, oid, owner, side, price, qty, tif):
        out = {"matches": [], "stp": [], "rested": False, "cancelled": 0, "reject": None}
        if qty <= 0:
            out["reject"] = Reject.BAD_QTY
        elif price is not None and price <= 0:
            out["reject"] = Reject.BAD_PRICE
        elif price is None and tif is not Tif.IOC:
            out["reject"] = Reject.BAD_PRICE
        elif any(r.oid == oid for r in self.resting):
            out["reject"] = Reject.DUPLICATE_ID
        elif tif is Tif.POST and self._crossable(side, price):
            out["reject"] = Reject.WOULD_CROSS
        if out["reject"] is not None:
            return out

        remaining = qty
        while remaining:
            cands = self._crossable(side, price)
            if not cands:
                break
            if side is Side.BUY:
                best = min(cands, key=lambda r: (r.price, r.seq))
            else:
                best = min(cands, key=lambda r: (-r.price, r.seq))
            if best.owner == owner:
                self.resting.remove(best)
                out["stp"].append(best.oid)
                continue
            q = min(remaining, best.remaining)
            best.remaining -= q
            remaining -= q
            out["matches"].append((best.price, q, best.oid, oid))
            if best.remaining == 0:
                self.resting.remove(best)

        if remaining:
            if tif is Tif.IOC:
                out["cancelled"] = remaining
            else:
                self.seq += 1
                self.resting.append(Resting(self.seq, oid, owner, side, price, remaining))
                out["rested"] = True
        return out

    def cancel(self, oid):
        for r in self.resting:
            if r.oid == oid:
                self.resting.remove(r)
                return True
        return False

    def snapshot(self):
        bids = sorted((r for r in self.resting if r.side is Side.BUY), key=lambda r: (-r.price, r.seq))
        asks = sorted((r for r in self.resting if r.side is Side.SELL), key=lambda r: (r.price, r.seq))
        return {
            Side.BUY: [(r.price, r.oid, r.remaining) for r in bids],
            Side.SELL: [(r.price, r.oid, r.remaining) for r in asks],
        }

    def _crossable(self, side, price):
        if side is Side.BUY:
            return [r for r in self.resting if r.side is Side.SELL and (price is None or r.price <= price)]
        return [r for r in self.resting if r.side is Side.BUY and (price is None or r.price >= price)]
