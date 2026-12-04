import pytest

from mm.core.invariants import InvariantError
from mm.core.types import Side
from mm.risk.oms import OmsError
from mm.sim.runner import Episode
from tests.helpers import scenario, strategy


@pytest.mark.parametrize("family", ["drought", "trend"])
def test_checked_run_pinned_against_tight_limits(family):
    st = strategy("fixed", half_spread=1.5)
    st["limits"] = dict(st["limits"], max_position=6, soft_position=4, max_order_qty=2)
    ep = Episode(scenario(family, duration_s=120), st, 1000, check=True)
    res = ep.run()
    assert ep.checker.calls == res.events
    assert res.blocks["soft_limit"] > 0 and res.blocks["position"] > 0
    assert res.max_abs_position <= 6


def finished():
    ep = Episode(scenario("calm", duration_s=10), strategy("fixed"), 1, check=True)
    ep.run()
    ep.checker()
    return ep


def ours(ep, side):
    ex = ep.market.ex
    return next(o for oid in ex.members[ep.owner].oid_of.values() if (o := ex.book.orders[oid]).side is side)


def thicken_level(ep):
    next(iter(ep.market.ex.book.levels(Side.BUY).values())).qty += 1


def leak_cash(ep):
    ep.market.ex.accounts[ep.owner].cash += 1


def lose_exposure(ep):
    ep.mm.oms.exposure[Side.BUY] += 1


def move_position(ep):
    # moved from someone else so positions still net to zero
    accts = ep.market.ex.accounts
    led = accts[ep.owner]
    other = next(k for k in accts.ledgers if k != ep.owner)
    n = ep.limits.max_position + 1 - led.position
    led.position += n
    accts[other].position -= n


def oms_at_the_limit(ep):
    # the venue position is fine, but a fill on our resting bid would now go over
    ep.mm.oms.position = ep.limits.max_position


def oversize_order(ep):
    o = ours(ep, Side.BUY)
    n = ep.limits.max_order_qty
    o.qty += n
    o.remaining += n
    ep.market.ex.book.levels(Side.BUY)[o.price].qty += n


def float_price(ep):
    ours(ep, Side.SELL).price += 0.0


BREAKS = {
    "book level qty": (thicken_level, InvariantError, "level"),
    "cash": (leak_cash, InvariantError, "cash"),
    "oms exposure": (lose_exposure, OmsError, "exposure"),
    "position": (move_position, InvariantError, "^position"),
    "worst case": (oms_at_the_limit, InvariantError, "worst case"),
    "order size": (oversize_order, InvariantError, "outside limits"),
    "price off grid": (float_price, InvariantError, "grid"),
}


@pytest.mark.parametrize("what", BREAKS)
def test_checker_catches(what):
    ep = finished()
    breaks, err, msg = BREAKS[what]
    breaks(ep)
    with pytest.raises(err, match=msg):
        ep.checker()
