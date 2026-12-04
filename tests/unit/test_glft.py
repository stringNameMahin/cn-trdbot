import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from mm.core.types import BookTop
from mm.strategy.glft import Glft, glft_offsets

sigmas = st.floats(0.01, 20)
rates = st.floats(0.05, 50)
ks = st.floats(0.1, 10)
gammas = st.floats(1e-4, 5)


def test_worked_example_by_hand():
    # sigma=1, A=2, k=1.5, gamma=0.1
    # c1 = ln(1 + 0.1/1.5) / 0.1 = 0.645385
    # c2 = sqrt(1 * 0.1 / (2 * 1.5 * 2) * (1 + 0.1/1.5)^16) = sqrt(0.0166667 * 2.808404) = 0.216349
    assert glft_offsets(1.0, 2.0, 1.5, 0.1, 0) == pytest.approx((0.753560, 0.753560), abs=1e-6)
    assert glft_offsets(1.0, 2.0, 1.5, 0.1, 2) == pytest.approx((1.186257, 0.320862), abs=1e-6)
    assert glft_offsets(1.0, 2.0, 1.5, 0.1, -3) == pytest.approx((0.104514, 1.402605), abs=1e-6)
    # sigma=2 doubles c2 and leaves c1 alone: 0.645385 + 0.216349 = 0.861734
    assert glft_offsets(2.0, 2.0, 1.5, 0.1, 0) == pytest.approx((0.861734, 0.861734), abs=1e-6)


@given(sigmas, rates, ks, gammas)
def test_symmetric_when_flat(sigma, a, k, gamma):
    bid, ask = glft_offsets(sigma, a, k, gamma, 0)
    assert bid == pytest.approx(ask)
    assert bid > 0


@given(sigmas, rates, ks, gammas, st.floats(0.1, 20))
def test_long_inventory_skews_quotes_down(sigma, a, k, gamma, q):
    flat_bid, flat_ask = glft_offsets(sigma, a, k, gamma, 0)
    bid, ask = glft_offsets(sigma, a, k, gamma, q)
    # further from fair on the bid, closer on the ask: we want to sell
    assert bid > flat_bid and ask < flat_ask
    # skew moves the reservation price, the spread itself doesn't change
    assert bid + ask == pytest.approx(flat_bid + flat_ask)


@given(rates, ks, gammas, sigmas)
def test_spread_grows_linearly_with_vol(a, k, gamma, sigma):
    # the vol part of the spread is c2, and c2 is proportional to sigma
    w0 = sum(glft_offsets(0.0, a, k, gamma, 0))
    w1 = sum(glft_offsets(sigma, a, k, gamma, 0))
    w2 = sum(glft_offsets(2 * sigma, a, k, gamma, 0))
    assert w1 > w0
    assert w2 - w0 == pytest.approx(2 * (w1 - w0), rel=1e-6)


def test_small_gamma_limit_is_one_over_k():
    bid, ask = glft_offsets(1.0, 2.0, 1.5, 1e-12, 0)
    assert bid == pytest.approx(1 / 1.5, rel=1e-4)
    assert ask == pytest.approx(1 / 1.5, rel=1e-4)
    near = glft_offsets(1.0, 2.0, 1.5, 1e-6, 0)
    assert near[0] == pytest.approx(bid, rel=1e-3)


def test_bad_inputs():
    for args in [(1, 0, 1, 1), (1, 1, 0, 1), (1, 1, 1, 0), (-1, 1, 1, 1)]:
        with pytest.raises(ValueError):
            glft_offsets(*args, 0)
    with pytest.raises(ValueError):
        Glft(gamma=0, size=1)


def test_strategy_quotes_around_fair_and_skews():
    s = Glft(gamma=0.1, size=2)
    assert s.desired_quotes(0, 0).bid is None
    s.on_book(BookTop(0, 99, 5, 103, 5), 0)
    flat = s.desired_quotes(0, 0)
    long = s.desired_quotes(0, 20)
    assert flat.bid.price < 101 < flat.ask.price
    assert long.bid.price <= flat.bid.price and long.ask.price <= flat.ask.price
    assert long.bid.price < long.ask.price


def test_min_half_spread_floor():
    s = Glft(gamma=0.1, size=1, min_half_spread=2.0)
    s.on_book(BookTop(0, 90, 5, 110, 5), 0)
    bid, ask = s.offsets(0, 0)
    assert bid + ask == pytest.approx(4.0)


def test_one_sided_book_doubles_width_and_keeps_skew():
    s = Glft(gamma=0.1, size=1)
    s.on_book(BookTop(0, 99, 5, 103, 5), 0)
    two = s.offsets(0, -40)
    s.on_book(BookTop(0, None, 0, 103, 5), 0)
    one = s.offsets(0, -40)
    assert sum(one) == pytest.approx(2 * sum(two))
    assert one[0] - one[1] == pytest.approx(two[0] - two[1])
    assert math.isfinite(one[0])
