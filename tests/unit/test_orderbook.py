from mm.core.invariants import check_book
from mm.core.orderbook import OrderBook
from mm.core.types import Order, Side


def make(oid, side, price, qty, owner=1):
    return Order(oid, owner, side, price, qty)


def test_empty_book():
    book = OrderBook()
    top = book.top()
    assert top.bid is None and top.ask is None and top.mid is None
    assert book.depth(Side.BUY, 5) == []


def test_best_prices_and_level_qty():
    book = OrderBook()
    book.add(make(1, Side.BUY, 99, 5))
    book.add(make(2, Side.BUY, 100, 3))
    book.add(make(3, Side.BUY, 100, 4))
    book.add(make(4, Side.SELL, 102, 7))
    check_book(book)
    top = book.top(ts=5)
    assert (top.bid, top.bid_qty, top.ask, top.ask_qty) == (100, 7, 102, 7)
    assert top.mid == 101.0 and top.spread == 2
    assert book.depth(Side.BUY, 5) == [(100, 7), (99, 5)]


def test_fifo_order_inside_level():
    book = OrderBook()
    for oid in (5, 2, 9):
        book.add(make(oid, Side.SELL, 50, 1))
    assert [oid for _, oid, _ in book.snapshot()[Side.SELL]] == [5, 2, 9]


def test_remove_cleans_up_empty_level():
    book = OrderBook()
    book.add(make(1, Side.SELL, 101, 2))
    book.add(make(2, Side.SELL, 103, 2))
    assert book.remove(1).oid == 1
    assert book.best_ask() == 103
    assert book.remove(1) is None
    assert 101 not in book.asks
    check_book(book)
