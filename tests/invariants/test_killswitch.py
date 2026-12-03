"""I10: once the kill switch fires, nothing new goes out and everything live gets pulled."""

from mm.risk.oms import State
from mm.sim.runner import Episode
from tests.helpers import scenario, strategy


def test_kill_switch_stops_new_orders_and_cancels_everything():
    st = strategy("glft")
    st["killswitch"]["max_drawdown"] = 2.0
    ep = Episode(scenario("jump", duration_s=120), st, 1000, check=True)

    loop = ep.market.loop
    submits = []
    real_submit = ep.gateway.submit

    def spy(*args):
        submits.append(loop.now)
        real_submit(*args)

    ep.gateway.submit = spy
    tripped_at = []
    states_after_trip = []
    real_halt = ep.mm.halt

    def halt_spy(reason):
        if not tripped_at:
            tripped_at.append(loop.now)
        real_halt(reason)
        states_after_trip.extend(o.state for o in ep.mm.oms.orders.values())

    ep.mm.halt = halt_spy
    res = ep.run()

    assert res.halted and res.error.startswith("kill switch")
    assert tripped_at and tripped_at[0] < 120_000_000
    assert submits and max(submits) <= tripped_at[0]
    # every open order already has a cancel on the way at the moment we trip,
    # not just "eventually gone" (the market could have filled them for us)
    assert states_after_trip and all(s is State.PENDING_CANCEL for s in states_after_trip)
    assert ep.mm.oms.orders == {}
    assert ep.market.ex.members[ep.owner].oid_of == {}
