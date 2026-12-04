import pytest

from mm.core.types import SEC, BookTop, QuoteIntent
from mm.strategy.factory import build_strategy
from tests.helpers import strategy

NAMES = ["fixed", "glft", "glft_tox"]
SIDES = {"bid only": (1, 0), "ask only": (0, 1), "empty": (0, 0)}


def book(bid, ask, keep=(1, 1)):
    return BookTop.from_depth(0, ((bid, 5),)[: keep[0]], ((ask, 5),)[: keep[1]])


def quotes(name, q, *books):
    s = build_strategy(strategy(name)).strategy
    for i, top in enumerate(books):
        s.on_book(top, i * SEC)
    return s.desired_quotes(len(books) * SEC, q)


@pytest.mark.parametrize("name", NAMES)
def test_no_quotes_until_the_book_has_been_two_sided(name):
    assert quotes(name, 0, book(9999, 10001, (0, 1))) == QuoteIntent()


@pytest.mark.parametrize("sides", SIDES)
@pytest.mark.parametrize("q", [0, 10, -10, 24])
@pytest.mark.parametrize("name", NAMES)
def test_thin_book_still_quotes_post_only_off_the_last_fair(name, q, sides):
    thin = book(9999, 10001, SIDES[sides])
    got = quotes(name, q, book(9999, 10001), thin)
    assert got.bid is not None and got.ask is not None
    assert 0 < got.bid.price < got.ask.price
    assert thin.ask is None or got.bid.price < thin.ask
    assert thin.bid is None or got.ask.price > thin.bid


@pytest.mark.parametrize("sides", SIDES)
@pytest.mark.parametrize("q", [0, 10, -10, 24])
@pytest.mark.parametrize("name", NAMES)
def test_thin_book_quotes_wider(name, q, sides):
    # wide enough that the post-only clamp never moves a quote, so only the width shows
    normal = quotes(name, q, book(9950, 10050))
    got = quotes(name, q, book(9950, 10050), book(9950, 10050, SIDES[sides]))
    assert got.ask.price - got.bid.price > normal.ask.price - normal.bid.price
