import pytest
from hypothesis import given
from hypothesis import strategies as st

from mm.config import ConfigError
from mm.core.types import SEC, BookTop, Fill, Side, Trade
from mm.strategy.factory import build_strategy
from mm.strategy.toxicity import GlftTox, Toxicity
from tests.helpers import strategy


def fill(side, t=0):
    return Fill(t, 1, side, 100, 1, True, 0)


def picked_off(tox, side=Side.BUY, n=5):
    tox.on_mid(100.0, 0)
    for i in range(n):
        tox.on_fill(fill(side, i), 100.0, i * SEC)
    tox.on_mid(100.0 - 3 * int(side), (n + 5) * SEC)


def sellers(tox, n=6):
    for i in range(n):
        tox.on_trade(Trade(i, 100, 1, Side.SELL))


def test_quiet_market_leaves_offsets_alone():
    tox = Toxicity()
    assert tox.adjust(1.0, 1.5, 1.0, 0) == (1.0, 1.5)
    assert tox.score == 0.0


def test_picked_off_side_pays_a_premium():
    tox = Toxicity(burst_n=100)
    picked_off(tox, Side.BUY)
    assert tox.markouts.adverse[Side.BUY] > 1.0
    bid, ask = tox.adjust(1.0, 1.0, 1.0, 10 * SEC)
    assert bid - 1.0 > ask - 1.0 > 0


def test_premium_fades_without_new_evidence():
    tox = Toxicity(burst_n=100, decay_s=30.0)
    picked_off(tox, Side.SELL)
    before = tox.markouts.adverse[Side.SELL]
    tox.on_mid(103.0, 130 * SEC)
    assert 0 < tox.markouts.adverse[Side.SELL] < before * 0.05


def test_burst_with_the_flow_pulls_that_side_for_a_while():
    tox = Toxicity(burst_n=3, burst_window_s=2.0, cooldown_s=5.0)
    sellers(tox)
    assert tox.imbalance.z <= -2
    for t in (0, SEC // 2, SEC):
        tox.on_fill(fill(Side.BUY, t), 100.0, t)
    assert tox.pulls == 1
    assert not tox.allows(Side.BUY, 2 * SEC) and tox.allows(Side.SELL, 2 * SEC)
    assert tox.allows(Side.BUY, 6 * SEC)


def test_burst_against_the_flow_or_too_slow_does_not_pull():
    tox = Toxicity(burst_n=3, burst_window_s=2.0)
    for i in range(6):
        tox.on_trade(Trade(i, 100, 1, Side.BUY))
    for t in (0, SEC // 2, SEC):
        tox.on_fill(fill(Side.BUY, t), 100.0, t)
    assert tox.pulls == 0

    tox = Toxicity(burst_n=3, burst_window_s=2.0)
    sellers(tox)
    for t in (0, 2 * SEC, 4 * SEC):
        tox.on_fill(fill(Side.BUY, t), 100.0, t)
    assert tox.pulls == 0


@given(st.floats(-5, 5), st.floats(-5, 5), st.floats(0.01, 10), st.booleans(), st.booleans())
def test_offsets_only_ever_widen(bid, ask, sigma, hit, flow):
    tox = Toxicity()
    if flow:
        sellers(tox)
    if hit:
        picked_off(tox, Side.BUY)
    b, a = tox.adjust(bid, ask, sigma, 10 * SEC)
    assert b >= bid and a >= ask
    assert 0 <= tox.score <= 1


def test_glft_tox_drops_a_pulled_side():
    s = GlftTox(gamma=0.1, size=1)
    s.on_book(BookTop(0, 99, 5, 103, 5), 0)
    assert s.desired_quotes(0, 0).bid is not None
    s.tox.pulled_until[Side.BUY] = 10 * SEC
    q = s.desired_quotes(SEC, 0)
    assert q.bid is None and q.ask is not None
    assert s.desired_quotes(10 * SEC, 0).bid is not None


def test_built_from_config():
    setup = build_strategy(strategy("glft_tox"))
    assert isinstance(setup.strategy, GlftTox)
    assert setup.strategy.tox.cooldown_us == 5 * SEC
    cfg = strategy("glft_tox")
    cfg["toxicity"]["beta"] = -1
    with pytest.raises(ConfigError, match="beta"):
        build_strategy(cfg)
    with pytest.raises(ValueError):
        Toxicity(burst_n=0)
