from __future__ import annotations

from dataclasses import dataclass

from mm.config import ConfigError, Section
from mm.risk.gate import Limits
from mm.strategy.baselines import FixedSpread
from mm.strategy.estimators import EwmaVol, FillIntensity
from mm.strategy.glft import Glft
from mm.strategy.interface import Strategy

KINDS = ("fixed", "glft")


@dataclass(frozen=True)
class MakerSetup:
    strategy: Strategy
    limits: Limits
    tolerance: int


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


def build_glft(s: Section, size: int) -> Glft:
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
    return Glft(
        gamma=s.num("gamma", 1e-6, 100),
        size=size,
        vol=vol,
        intensity=intensity,
        max_adj=e.num("max_adj", 0, 10, default=0.5),
        min_half_spread=s.num("min_half_spread", 0, 100, default=0.5),
    )


def build_strategy(cfg: dict) -> MakerSetup:
    s = Section(cfg, "strategy")
    kind = s.str("kind", KINDS)
    limits = build_limits(s.sub("limits"))
    size = s.int("size", 1, limits.max_order_qty)
    tolerance = s.int("requote_tolerance", 0, 100, default=0)
    if kind == "fixed":
        strategy = FixedSpread(s.num("half_spread", 0, 1000), size)
    elif kind == "glft":
        strategy = build_glft(s, size)
    else:
        raise ConfigError(f"strategy.kind: '{kind}' not handled")
    return MakerSetup(strategy, limits, tolerance)
