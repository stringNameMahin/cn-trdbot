from __future__ import annotations

import numpy as np

from mm.core.types import MS, SEC


class Fundamental:
    """Latent fair value in ticks: drifting Brownian motion plus Poisson jumps.

    The whole path is drawn up front on a fixed grid. That keeps it out of
    the event queue and lets informed agents peek a fixed horizon ahead.

    With regime_mult > 1 the volatility switches between a normal and a fast
    regime (sigma * regime_mult). Stays in each are exponential with means
    regime_calm_s and regime_fast_s, starting in the normal one.
    """

    def __init__(
        self,
        rng: np.random.Generator,
        start: float,
        duration_us: int,
        sigma: float,
        drift: float = 0.0,
        jump_rate: float = 0.0,
        jump_size: float = 0.0,
        step_us: int = 100 * MS,
        floor: float = 1.0,
        regime_mult: float = 1.0,
        regime_calm_s: float = 60.0,
        regime_fast_s: float = 20.0,
    ) -> None:
        if sigma < 0 or jump_rate < 0 or jump_size < 0 or step_us <= 0:
            raise ValueError("bad fundamental parameters")
        if regime_mult < 1 or regime_calm_s <= 0 or regime_fast_s <= 0:
            raise ValueError("bad regime parameters")
        self.step_us = step_us
        n = duration_us // step_us + 1
        dt = step_us / SEC
        z = rng.standard_normal(n)
        jumps = rng.random(n) < jump_rate * dt
        jump_moves = jumps * rng.normal(0.0, jump_size, n)
        vol = sigma * np.sqrt(dt)
        self.fast: np.ndarray | None = None
        if regime_mult > 1:
            # drawn last, so a path without regimes is the same as before they existed
            self.fast = _regimes(rng, n, dt, regime_calm_s, regime_fast_s)
            vol = vol * np.where(self.fast, regime_mult, 1.0)
        moves = drift * dt + vol * z
        moves += jump_moves
        moves[0] = 0.0
        self.path = np.maximum(start + np.cumsum(moves), floor)
        self.jump_count = int(jumps[1:].sum())

    def value_at(self, t_us: int) -> float:
        i = t_us // self.step_us
        if i >= len(self.path):
            i = len(self.path) - 1
        return float(self.path[i])

    def fast_share(self, until_us: int) -> float:
        """Fraction of [0, until_us) spent in the fast regime."""
        if self.fast is None:
            return 0.0
        n = max(1, min(len(self.fast), until_us // self.step_us))
        return float(self.fast[:n].mean())


def _regimes(rng: np.random.Generator, n: int, dt: float, calm_s: float, fast_s: float) -> np.ndarray:
    """True on grid steps that fall in the fast regime."""
    total = n * dt
    switches = []
    t, fast = 0.0, False
    while t < total:
        t += rng.exponential(fast_s if fast else calm_s)
        switches.append(t)
        fast = not fast
    # an odd number of switches before a step means we're in the fast regime
    return np.searchsorted(switches, np.arange(n) * dt, side="right") % 2 == 1
