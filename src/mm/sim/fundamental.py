from __future__ import annotations

import numpy as np

from mm.core.types import MS, SEC


class Fundamental:
    """Latent fair value in ticks: drifting Brownian motion plus Poisson jumps.

    The whole path is drawn up front on a fixed grid. That keeps it out of
    the event queue and lets informed agents peek a fixed horizon ahead.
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
    ) -> None:
        if sigma < 0 or jump_rate < 0 or jump_size < 0 or step_us <= 0:
            raise ValueError("bad fundamental parameters")
        self.step_us = step_us
        n = duration_us // step_us + 1
        dt = step_us / SEC
        moves = drift * dt + sigma * np.sqrt(dt) * rng.standard_normal(n)
        jumps = rng.random(n) < jump_rate * dt
        moves += jumps * rng.normal(0.0, jump_size, n)
        moves[0] = 0.0
        self.path = np.maximum(start + np.cumsum(moves), floor)
        self.jump_count = int(jumps[1:].sum())

    def value_at(self, t_us: int) -> float:
        i = t_us // self.step_us
        if i >= len(self.path):
            i = len(self.path) - 1
        return float(self.path[i])
