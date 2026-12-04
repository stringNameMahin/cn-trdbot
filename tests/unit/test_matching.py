from mm.core.invariants import check_book, check_order
from mm.core.matching import MatchingEngine
from mm.core.types import Order, Reject, Side, Tif

BUY, SELL = Side.BUY, Side.SELL


def submit(eng, oid, owner, side, price, qty, tif=Tif.GTC):
    order = Order(oid, owner, side, price, qty)
    return order, eng.submit(order, tif)


def test_rests_when_not_crossing():
    eng = MatchingEngine()
    _, res = submit(eng, 1, 1, BUY, 100, 5)
    assert res.rested and not res.matches
    assert eng.book.best_bid() == 100


def test_fills_at_resting_price_with_price_time_priority():
    eng = MatchingEngine()
    submit(eng, 1, 1, SELL, 101, 2)
    submit(eng, 2, 2, SELL, 101, 3)
    submit(eng, 3, 3, SELL, 100, 1)
    taker, res = submit(eng, 4, 4, BUY, 105, 4)
    got = [(m.price, m.qty, m.maker_oid) for m in res.matches]
    assert got == [(100, 1, 3), (101, 2, 1), (101, 1, 2)]
    assert taker.filled == 4 and not res.rested
    assert eng.book.snapshot()[SELL] == [(101, 2, 2)]
    check_book(eng.book)


def test_partial_fill_rests_the_rest():
    eng = MatchingEngine()
    submit(eng, 1, 1, SELL, 100, 2)
    taker, res = submit(eng, 2, 2, BUY, 100, 5)
    assert res.rested and taker.remaining == 3
    assert eng.book.best_bid() == 100 and eng.book.best_ask() is None


def test_ioc_and_market_never_rest():
    eng = MatchingEngine()
    submit(eng, 1, 1, SELL, 100, 2)
    ioc, res = submit(eng, 2, 2, BUY, 100, 5, Tif.IOC)
    assert res.cancelled_qty == 3 and not res.rested
    check_order(ioc)
    submit(eng, 3, 1, SELL, 100, 2)
    submit(eng, 4, 1, SELL, 110, 2)
    mkt, res = submit(eng, 5, 2, BUY, None, 10, Tif.IOC)
    assert [m.price for m in res.matches] == [100, 110]
    assert res.cancelled_qty == 6 and len(eng.book) == 0
    check_order(mkt)


def test_market_order_must_be_ioc():
    eng = MatchingEngine()
    _, res = submit(eng, 1, 1, BUY, None, 1, Tif.GTC)
    assert res.reject is Reject.BAD_PRICE


def test_rejects():
    eng = MatchingEngine()
    assert submit(eng, 1, 1, BUY, 100, 0)[1].reject is Reject.BAD_QTY
    assert submit(eng, 1, 1, BUY, 0, 1)[1].reject is Reject.BAD_PRICE
    submit(eng, 1, 1, BUY, 100, 1)
    assert submit(eng, 1, 1, BUY, 99, 1)[1].reject is Reject.DUPLICATE_ID
    assert len(eng.book) == 1


def test_post_only_rejects_when_crossing():
    eng = MatchingEngine()
    submit(eng, 1, 1, SELL, 100, 1)
    assert submit(eng, 2, 2, BUY, 100, 1, Tif.POST)[1].reject is Reject.WOULD_CROSS
    assert submit(eng, 3, 2, BUY, 99, 1, Tif.POST)[1].rested


def test_self_trade_prevention_cancels_resting_and_continues():
    eng = MatchingEngine()
    submit(eng, 1, 7, SELL, 100, 2)
    submit(eng, 2, 8, SELL, 100, 2)
    taker, res = submit(eng, 3, 7, BUY, 100, 3)
    assert [o.oid for o in res.stp_cancels] == [1]
    assert [(m.maker_oid, m.qty) for m in res.matches] == [(2, 2)]
    assert res.rested and taker.remaining == 1
    assert all(m.maker_owner != m.taker_owner for m in res.matches)
    check_book(eng.book)


def test_cancel():
    eng = MatchingEngine()
    order, _ = submit(eng, 1, 1, BUY, 100, 4)
    assert eng.cancel(1) is order
    assert order.cancelled == 4 and order.remaining == 0
    assert eng.cancel(1) is None
    check_order(order)


def test_prices_and_sizes_must_be_ints():
    # a NaN limit never compares as through the book, so without this it would sweep every level
    eng = MatchingEngine()
    submit(eng, 1, 1, SELL, 101, 2)
    submit(eng, 2, 1, SELL, 900, 2)
    for oid, price, qty, why in (
        (3, float("nan"), 5, Reject.BAD_PRICE),
        (4, 100.5, 1, Reject.BAD_PRICE),
        (5, True, 1, Reject.BAD_PRICE),
        (6, 100, 2.0, Reject.BAD_QTY),
    ):
        _, res = submit(eng, oid, 2, BUY, price, qty, Tif.POST)
        assert res.reject is why and not res.matches and not res.rested
    assert eng.book.snapshot()[SELL] == [(101, 1, 2), (900, 2, 2)]
    check_book(eng.book)
