from __future__ import annotations

from dataclasses import dataclass, field

from mm.config import ConfigError, Section, rng_for
from mm.core.types import SEC
from mm.sim.agents.base import Agent
from mm.sim.agents.informed import InformedTrader
from mm.sim.agents.liquidity import LiquidityProvider
from mm.sim.agents.momentum import MomentumTrader
from mm.sim.agents.noise import NoiseTrader
from mm.sim.agents.sniper import Sniper
from mm.sim.agents.spoofer import Spoofer
from mm.sim.engine import EventLoop
from mm.sim.exchange import Exchange, Link
from mm.sim.fundamental import Fundamental

# agent kind -> (class, {param: (lo, hi, is_int)})
AGENTS: dict[str, tuple[type[Agent], dict[str, tuple[float, float, bool]]]] = {
    "noise": (NoiseTrader, {"mean_qty": (1, 100, False), "slippage": (0, 1000, True)}),
    "liquidity": (
        LiquidityProvider,
        {
            "half_spread": (0, 100, False),
            "depth": (0, 100, False),
            "mean_qty": (1, 100, False),
            "lifetime_s": (0.001, 3600, False),
            "noise": (0, 100, False),
        },
    ),
    "informed": (InformedTrader, {"horizon_s": (0, 600, False), "edge": (0, 100, False), "mean_qty": (1, 100, False)}),
    "momentum": (
        MomentumTrader,
        {
            "lookback_s": (0.001, 3600, False),
            "threshold": (0, 100, False),
            "mean_qty": (1, 100, False),
            "slippage": (0, 1000, True),
        },
    ),
    "sniper": (
        Sniper,
        {
            "trigger": (0.01, 1000, False),
            "reaction_us": (0, 10 * SEC, True),
            "shots": (1, 100, True),
            "edge": (0, 100, False),
            "max_qty": (1, 1000, True),
        },
    ),
    "spoofer": (Spoofer, {"size": (1, 10_000, True), "qty": (1, 1000, True), "hold_us": (0, 10 * SEC, True)}),
}
_COMMON = {"kind", "count", "rate", "latency_us", "md_latency_us", "jitter_us", "excite", "excite_decay_s"}
_FUNDAMENTAL = {"sigma", "drift", "jump_rate", "jump_size", "regime_mult", "regime_calm_s", "regime_fast_s"}


@dataclass
class Market:
    name: str
    loop: EventLoop
    ex: Exchange
    fv: Fundamental
    agents: list[Agent]
    duration_us: int
    mm_link: Link
    params: dict = field(default_factory=dict)


def _link(s: Section) -> Link:
    return Link(
        latency_us=s.int("latency_us", 0, 10 * SEC),
        md_latency_us=s.int("md_latency_us", 0, 10 * SEC, default=0),
        jitter_us=s.int("jitter_us", 0, 10 * SEC, default=0),
    )


def build_market(cfg: dict, seed: int) -> Market:
    """Everything except our market maker. Ranges in the config are sampled from the seed."""
    s = Section(cfg, "scenario", rng_for(seed, "scenario"))
    name = s.str("name")
    duration_us = int(s.num("duration_s", 1, 86_400) * SEC)
    params: dict = {}

    f = s.sub("fundamental")
    unknown = set(f.data) - _FUNDAMENTAL
    if unknown:
        raise ConfigError(f"{f.path}: unknown keys {sorted(unknown)}")
    fp = {
        "sigma": f.num("sigma", 0, 100),
        "drift": f.num("drift", -100, 100, default=0.0),
        "jump_rate": f.num("jump_rate", 0, 10, default=0.0),
        "jump_size": f.num("jump_size", 0, 1000, default=0.0),
    }
    if f.has("regime_mult"):
        fp["regime_mult"] = f.num("regime_mult", 1, 100)
        fp["regime_calm_s"] = f.num("regime_calm_s", 0.1, 86_400)
        fp["regime_fast_s"] = f.num("regime_fast_s", 0.1, 86_400)
    params.update(fp)
    # a little extra path so agents that look ahead never run off the end
    fv = Fundamental(rng_for(seed, "fundamental"), s.num("start_price", 10, 1e7), duration_us + 300 * SEC, **fp)
    if fv.fast is not None:
        params["fast_share"] = round(fv.fast_share(duration_us), 4)

    e = s.sub("exchange")
    loop = EventLoop()
    ex = Exchange(
        loop,
        maker_fee=e.int("maker_fee", -100_000, 100_000, default=0),
        taker_fee=e.int("taker_fee", -100_000, 100_000, default=0),
    )

    agents: list[Agent] = []
    seen: dict[str, int] = {}
    for a in s.items("agents"):
        kind = a.str("kind", tuple(AGENTS))
        cls, spec = AGENTS[kind]
        unknown = set(a.data) - set(spec) - _COMMON
        if unknown:
            raise ConfigError(f"{a.path}: unknown keys {sorted(unknown)}")
        count = a.int("count", 0, 1000, default=1)
        rate = a.num("rate", 1e-6, 10_000)
        link = _link(a)
        kwargs = {k: (a.int(k, lo, hi) if is_int else a.num(k, lo, hi)) for k, (lo, hi, is_int) in spec.items() if a.has(k)}
        excite = None
        if a.has("excite") or a.has("excite_decay_s"):
            # capped below 1: at 1 the clusters never die out
            excite = (a.num("excite", 0, 0.95), a.num("excite_decay_s", 0.001, 3600))
        for _ in range(count):
            n = seen.get(kind, 0)
            seen[kind] = n + 1
            try:
                agent = cls(ex, fv, rng_for(seed, f"{kind}{n}"), link, rate, **kwargs)
                if excite:
                    agent.self_excite(*excite)
            except ValueError as err:
                raise ConfigError(f"{a.path}: {err}") from None
            agents.append(agent)
        params[f"{kind}_rate"] = rate
        if excite:
            params[f"{kind}_excite"] = excite[0]
    params.update({f"n_{k}": v for k, v in seen.items()})

    return Market(name, loop, ex, fv, agents, duration_us, _link(s.sub("mm")), params)
