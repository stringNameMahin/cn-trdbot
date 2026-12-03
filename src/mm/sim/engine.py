from __future__ import annotations

import heapq
from collections.abc import Callable
from typing import Any


class EventLoop:
    """Discrete event loop. Ties at the same timestamp run in scheduling order."""

    def __init__(self) -> None:
        self.now = 0
        self.events = 0
        self.hooks: list[Callable[[], None]] = []
        self._q: list[tuple[int, int, Callable[..., Any], tuple]] = []
        self._seq = 0

    def __len__(self) -> int:
        return len(self._q)

    def at(self, t: int, fn: Callable[..., Any], *args: Any) -> None:
        if t < self.now:
            raise ValueError(f"cannot schedule in the past: {t} < {self.now}")
        heapq.heappush(self._q, (t, self._seq, fn, args))
        self._seq += 1

    def after(self, dt: int, fn: Callable[..., Any], *args: Any) -> None:
        self.at(self.now + dt, fn, *args)

    def run(self, until: int) -> None:
        q = self._q
        hooks = self.hooks
        while q and q[0][0] <= until:
            t, _, fn, args = heapq.heappop(q)
            self.now = t
            fn(*args)
            self.events += 1
            for hook in hooks:
                hook()
        self.now = max(self.now, until)
