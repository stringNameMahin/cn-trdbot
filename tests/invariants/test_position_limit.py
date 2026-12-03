"""I6: |q| <= Qmax at every step, even if everything that could fill does.

A fake venue sits between us and the OMS with FIFO queues in both
directions. Hypothesis decides when the venue reads our messages, when it
fills resting orders (including ones we already asked to cancel) and when
its replies reach us.
"""

from collections import deque

from hypothesis import given
from hypothesis import strategies as st

from mm.core.types import Ack, AckKind, Fill, Side, Tif
from mm.risk.gate import Limits, RiskGate
from mm.risk.oms import OrderManager

LIMITS = Limits(max_position=10, soft_position=8, max_order_qty=5, collar=50, max_open_orders=6)


class Venue:
    def __init__(self):
        self.inbox = deque()
        self.outbox = deque()
        self.resting = {}
        self.position = 0

    def read_one(self):
        kind, oid, side, qty = self.inbox.popleft()
        if kind == "new":
            self.resting[oid] = [side, qty]
            self.outbox.append(Ack(0, oid, AckKind.ACCEPTED))
        elif oid in self.resting:
            _, left = self.resting.pop(oid)
            self.outbox.append(Ack(0, oid, AckKind.CANCELLED, None, left))
        else:
            self.outbox.append(Ack(0, oid, AckKind.CANCEL_REJECTED))

    def fill(self, pick, frac):
        oid = sorted(self.resting)[pick % len(self.resting)]
        side, left = self.resting[oid]
        qty = max(1, round(left * frac))
        self.position += int(side) * qty
        self.outbox.append(Fill(0, oid, side, 100, qty, True, 0))
        if qty == left:
            del self.resting[oid]
        else:
            self.resting[oid][1] -= qty

    def worst_case(self):
        long = self.position + sum(q for s, q in self.resting.values() if s is Side.BUY)
        short = self.position - sum(q for s, q in self.resting.values() if s is Side.SELL)
        long += sum(q for k, _, s, q in self.inbox if k == "new" and s is Side.BUY)
        short -= sum(q for k, _, s, q in self.inbox if k == "new" and s is Side.SELL)
        return long, short


steps = st.lists(
    st.one_of(
        st.tuples(st.just("quote"), st.sampled_from([Side.BUY, Side.SELL]), st.integers(1, 5)),
        st.tuples(st.just("cancel"), st.integers(0, 50)),
        st.tuples(st.just("venue")),
        st.tuples(st.just("fill"), st.integers(0, 50), st.floats(0, 1)),
        st.tuples(st.just("deliver")),
    ),
    max_size=150,
)


@given(steps)
def test_position_never_exceeds_limit(script):
    oms = OrderManager()
    gate = RiskGate(LIMITS, oms)
    venue = Venue()

    for step in script:
        kind = step[0]
        if kind == "quote":
            _, side, qty = step
            price = 99 if side is Side.BUY else 101
            if gate.check(side, price, qty, 100.0) is None:
                o = oms.new(side, price, qty, Tif.POST, 0)
                venue.inbox.append(("new", o.oid, side, qty))
        elif kind == "cancel":
            live = sorted(oms.orders)
            if live:
                oid = live[step[1] % len(live)]
                if oms.request_cancel(oid):
                    venue.inbox.append(("cancel", oid, None, 0))
        elif kind == "venue" and venue.inbox:
            venue.read_one()
        elif kind == "fill" and venue.resting:
            venue.fill(step[1], step[2])
        elif kind == "deliver" and venue.outbox:
            deliver(oms, venue.outbox.popleft())

        long, short = venue.worst_case()
        assert abs(venue.position) <= LIMITS.max_position
        assert long <= LIMITS.max_position and short >= -LIMITS.max_position
        oms.check()

    while venue.inbox or venue.outbox:
        if venue.inbox:
            venue.read_one()
        while venue.outbox:
            deliver(oms, venue.outbox.popleft())
    assert oms.position == venue.position


def deliver(oms, msg):
    if isinstance(msg, Fill):
        oms.on_fill(msg)
    else:
        oms.on_ack(msg)
