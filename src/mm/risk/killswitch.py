from __future__ import annotations

import math

from mm.core.types import SEC


class KillSwitch:
    """Two circuit breakers.

    Drawdown: equity falls more than max_drawdown below its high-water mark
    -> trip for good. Vol breaker: the mid moves more than vol_z one-second
    sigmas inside a one-second window -> pause quoting for pause_s.
    Sigma here is our own EWMA of one-second moves, so risk doesn't depend
    on whatever the strategy estimates.
    """

    def __init__(
        self,
        max_drawdown: float,
        vol_z: float = 6.0,
        pause_s: float = 3.0,
        min_move: float = 2.0,
        tau_s: float = 120.0,
        warmup: int = 30,
    ) -> None:
        if max_drawdown <= 0 or vol_z <= 0 or pause_s < 0:
            raise ValueError("bad kill switch settings")
        self.max_drawdown = max_drawdown
        self.vol_z = vol_z
        self.pause_us = int(pause_s * SEC)
        self.min_move = min_move
        self.tau_s = tau_s
        self.warmup = warmup
        self.hwm: float | None = None
        self.tripped = False
        self.reason: str | None = None
        self.paused_until = 0
        self.pauses = 0
        self._var = 0.0
        self._n = 0
        self._ref: tuple[int, float] | None = None

    def on_equity(self, equity: float, now_us: int) -> bool:
        if self.hwm is None or equity > self.hwm:
            self.hwm = equity
        if not self.tripped and self.hwm - equity > self.max_drawdown:
            self.tripped = True
            self.reason = f"drawdown {self.hwm - equity:.1f} > {self.max_drawdown}"
        return self.tripped

    def on_mid(self, mid: float, now_us: int) -> bool:
        """Returns True when this update starts a new pause."""
        if self._ref is None:
            self._ref = (now_us, mid)
            return False
        t0, m0 = self._ref
        started = False
        if self._n >= self.warmup and now_us >= self.paused_until:
            limit = max(self.vol_z * math.sqrt(self._var), self.min_move)
            if abs(mid - m0) > limit:
                self.paused_until = now_us + self.pause_us
                self.pauses += 1
                started = True
        dt = (now_us - t0) / SEC
        if dt >= 1.0:
            a = 1.0 - math.exp(-dt / self.tau_s)
            self._var = (1 - a) * self._var + a * (mid - m0) ** 2 / dt
            self._n += 1
            self._ref = (now_us, mid)
        return started

    def allows(self, now_us: int) -> bool:
        return not self.tripped and now_us >= self.paused_until
