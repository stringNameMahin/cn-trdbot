"""I1, I2, I3, I11: the real engine against the naive reference, op by op."""

from hypothesis import given
from hypothesis import strategies as st

from mm.core.invariants import check_book, check_order
from mm.core.matching import MatchingEngine
from mm.core.types import Order, Side, Tif
from tests.reference.naive_matcher import NaiveMatcher

owners = st.integers(1, 3)
sides = st.sampled_from([Side.BUY, Side.SELL])
prices = st.integers(95, 105) | st.just(0)
qtys = st.integers(1, 10) | st.just(0)

new_op = st.tuples(st.just("new"), owners, sides, prices, qtys, st.sampled_from(list(Tif)))
market_op = st.tuples(st.just("market"), owners, sides, st.integers(1, 25))
cancel_op = st.tuples(st.just("cancel"), st.integers(0, 80))
ops_strategy = st.lists(st.one_of(new_op, new_op, market_op, cancel_op), max_size=80)


def run_both(ops):
    eng, ref = MatchingEngine(), NaiveMatcher()
    orders, oids = [], []
    for op in ops:
        if op[0] == "cancel":
            if not oids:
                continue
            oid = oids[op[1] % len(oids)]
            got = eng.cancel(oid) is not None
            assert got == ref.cancel(oid)
        else:
            if op[0] == "new":
                _, owner, side, price, qty, tif = op
            else:
                _, owner, side, qty = op
                price, tif = None, Tif.IOC
            oid = len(oids) + 1
            oids.append(oid)
            order = Order(oid, owner, side, price, qty)
            res = eng.submit(order, tif)
            want = ref.submit(oid, owner, side, price, qty, tif)

            assert res.reject == want["reject"]
            assert [(m.price, m.qty, m.maker_oid, m.taker_oid) for m in res.matches] == want["matches"]
            assert [o.oid for o in res.stp_cancels] == want["stp"]
            assert res.rested == want["rested"]
            assert res.cancelled_qty == want["cancelled"]
            for m in res.matches:
                assert m.maker_owner != m.taker_owner
                assert m.aggressor is side
            if res.reject is None:
                orders.append(order)

        check_book(eng.book)
        assert eng.book.snapshot() == ref.snapshot()
    return eng, orders


@given(ops_strategy)
def test_engine_matches_reference(ops):
    eng, orders = run_both(ops)
    for o in orders:
        check_order(o)
        if o.remaining:
            assert o.oid in eng.book


@given(ops_strategy)
def test_buys_and_sells_fill_the_same_amount(ops):
    _, orders = run_both(ops)
    bought = sum(o.filled for o in orders if o.side is Side.BUY)
    sold = sum(o.filled for o in orders if o.side is Side.SELL)
    assert bought == sold


def test_reference_agrees_on_a_hand_case():
    ops = [
        ("new", 1, Side.SELL, 101, 3, Tif.GTC),
        ("new", 2, Side.SELL, 100, 2, Tif.GTC),
        ("new", 1, Side.BUY, 99, 4, Tif.GTC),
        ("market", 1, Side.BUY, 4),
        ("new", 3, Side.SELL, 99, 6, Tif.GTC),
        ("cancel", 0),
    ]
    eng, _ = run_both(ops)
    assert eng.book.snapshot()[Side.SELL] == [(99, 5, 2)]
