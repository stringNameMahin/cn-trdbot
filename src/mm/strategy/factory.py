from __future__ import annotations

from dataclasses import dataclass

from mm.config import ConfigError, Section
from mm.risk.gate import Limits
from mm.risk.killswitch import KillSwitch
from mm.strategy.baselines import FixedSpread
from mm.strategy.estimators import EwmaVol, FillIntensity
from mm.strategy.glft import Glft
from mm.strategy.interface import Strategy
from mm.strategy.toxicity import GlftTox, Toxicity

KINDS = ("fixed", "glft", "glft_tox")


@dataclass(frozen=True)
class MakerSetup:
    strategy: Strategy
    limits: Limits
    tolerance: int
    killswitch: KillSwitch | None = None
    name: str = ""


def build_limits(s: Section) -> Limits:
    values = {
        "max_position": s.int("max_position", 1, 1_000_000),
        "soft_position": s.int("soft_position", 1, 1_000_000),
        "max_order_qty": s.int("max_order_qty", 1, 1_000_000),
        "collar": s.int("collar", 1, 1_000_000),
        "max_open_orders": s.int("max_open_orders", 1, 10_000),
    }
    try:
        return Limits(**values)
    except ValueError as e:
        raise ConfigError(f"{s.path}: {e}") from None


def build_glft(s: Section, size: int, cls: type[Glft] = Glft, **extra) -> Glft:
    e = s.sub("estimators", default={})
    vol = EwmaVol(
        tau_s=e.num("vol_tau_s", 1, 3600, default=60.0),
        prior=e.num("vol_prior", 0.01, 100, default=1.0),
    )
    intensity = FillIntensity(
        window_s=e.num("intensity_window_s", 5, 3600, default=120.0),
        prior_a=e.num("prior_a", 0.01, 100, default=1.0),
        prior_k=e.num("prior_k", 0.1, 10, default=1.0),
    )
    return cls(
        gamma=s.num("gamma", 1e-6, 100),
        size=size,
        vol=vol,
        intensity=intensity,
        max_adj=e.num("max_adj", 0, 10, default=0.5),
        min_half_spread=s.num("min_half_spread", 0, 100, default=0.5),
        **extra,
    )


def build_toxicity(s: Section) -> Toxicity:
    t = s.sub("toxicity", default={})
    return Toxicity(
        beta=t.num("beta", 0, 20, default=1.0),
        z_on=t.num("z_on", 0.1, 20, default=2.0),
        burst_n=t.int("burst_n", 1, 100, default=3),
        burst_window_s=t.num("burst_window_s", 0.01, 600, default=2.0),
        cooldown_s=t.num("cooldown_s", 0, 3600, default=5.0),
        horizon_s=t.num("horizon_s", 0.1, 600, default=5.0),
    )


def build_strategy(cfg: dict) -> MakerSetup:
    s = Section(cfg, "strategy")
    kind = s.str("kind", KINDS)
    name = s.str("name", default=kind)
    limits = build_limits(s.sub("limits"))
    size = s.int("size", 1, limits.max_order_qty)
    tolerance = s.int("requote_tolerance", 0, 100, default=0)
    if kind == "fixed":
        strategy = FixedSpread(s.num("half_spread", 0, 1000), size)
    elif kind == "glft":
        strategy = build_glft(s, size)
    elif kind == "glft_tox":
        strategy = build_glft(s, size, GlftTox, toxicity=build_toxicity(s))
    else:
        raise ConfigError(f"strategy.kind: '{kind}' not handled")
    killswitch = None
    if s.has("killswitch"):
        ks = s.sub("killswitch")
        killswitch = KillSwitch(
            max_drawdown=ks.num("max_drawdown", 0.001, 1e9),
            vol_z=ks.num("vol_z", 0.1, 100, default=6.0),
            pause_s=ks.num("pause_s", 0, 3600, default=3.0),
            min_move=ks.num("min_move", 0, 1000, default=2.0),
        )
    s.reject_unknown()
    return MakerSetup(strategy, limits, tolerance, killswitch, name)
