import pytest

from mm.core.types import SEC
from mm.risk.killswitch import KillSwitch


def test_drawdown_trips_from_the_high_water_mark():
    ks = KillSwitch(max_drawdown=10.0)
    assert not ks.on_equity(0.0, 0)
    assert not ks.on_equity(25.0, 1)
    assert not ks.on_equity(15.0, 2)
    assert ks.on_equity(14.9, 3)
    assert ks.tripped and not ks.allows(4)
    # stays tripped even if equity recovers
    assert ks.on_equity(100.0, 5) and not ks.allows(6)


def warm(ks, seconds, step=0.5):
    mid = 100.0
    for i in range(seconds):
        mid += step if i % 2 else -step
        ks.on_mid(mid, i * SEC)
    return mid, seconds * SEC


def test_big_move_pauses_after_warmup():
    ks = KillSwitch(max_drawdown=1e9, vol_z=6.0, pause_s=2.0, min_move=1.0, warmup=20)
    mid, t = warm(ks, 40)
    assert ks.allows(t)
    assert ks.on_mid(mid + 20.0, t + SEC // 10)
    assert not ks.allows(t + SEC) and ks.allows(t + SEC // 10 + 2 * SEC)
    assert ks.pauses == 1


def test_no_pause_before_warmup_or_under_the_floor():
    ks = KillSwitch(max_drawdown=1e9, warmup=50, min_move=5.0)
    mid, t = warm(ks, 10)
    assert not ks.on_mid(mid + 30.0, t)
    ks = KillSwitch(max_drawdown=1e9, warmup=5, min_move=5.0)
    mid, t = warm(ks, 10, step=0.0)
    assert not ks.on_mid(mid + 4.0, t)


def test_bad_settings():
    with pytest.raises(ValueError):
        KillSwitch(max_drawdown=0)
