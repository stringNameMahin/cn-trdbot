"""I4 conservation and I5 ledger identity on random fill streams."""

from hypothesis import given
from hypothesis import strategies as st

from mm.accounting.ledger import Accounts, Ledger, tick_mark
from mm.core.types import Match, Side

fills = st.lists(
    st.tuples(st.sampled_from([Side.BUY, Side.SELL]), st.integers(1, 500), st.integers(1, 50), st.integers(-200, 500)),
    max_size=60,
)


@given(fills, st.integers(1, 500))
def test_equity_is_realized_plus_unrealized_minus_fees(stream, mark_px):
    led = Ledger()
    for side, price, qty, fee in stream:
        led.apply(side, price, qty, fee)
        mark = tick_mark(mark_px)
        assert led.equity(mark) == led.realized + led.unrealized(mark) - led.fees
    assert led.position == sum(int(s) * q for s, _, q, _ in stream)


@given(
    st.lists(
        st.tuples(
            st.integers(1, 4),
            st.integers(1, 4),
            st.sampled_from([Side.BUY, Side.SELL]),
            st.integers(1, 500),
            st.integers(1, 20),
        ),
        max_size=60,
    ),
    st.integers(-300, 300),
    st.integers(0, 500),
)
def test_cash_and_position_are_conserved(trades, maker_rate, taker_rate):
    acc = Accounts()
    for owner in range(1, 5):
        acc.open(owner)
    for i, (maker, taker, aggressor, price, qty) in enumerate(trades):
        if maker == taker:
            continue
        acc.settle(Match(price, qty, i, i + 1000, maker, taker, aggressor), maker_rate, taker_rate)
        acc.check()
