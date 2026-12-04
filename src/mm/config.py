from __future__ import annotations

import os
import tomllib
import zlib
from pathlib import Path
from typing import Any

import numpy as np

_MISSING = object()


class ConfigError(ValueError):
    pass


def load_toml(path: str | Path) -> dict:
    path = Path(path)
    try:
        with path.open("rb") as f:
            return tomllib.load(f)
    except FileNotFoundError:
        raise ConfigError(f"config not found: {path}") from None
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from None


def config_dir() -> Path:
    env = os.environ.get("MM_CONFIGS")
    return Path(env) if env else Path(__file__).resolve().parents[2] / "configs"


def find_config(kind: str, name: str) -> Path:
    """A bare name like "calm" means configs/<kind>/calm.toml. A .toml path is used as is."""
    p = Path(name)
    if p.suffix == ".toml":
        return p
    return config_dir() / kind / f"{name}.toml"


def rng_for(seed: int, name: str) -> np.random.Generator:
    # Named streams, so adding a component never shifts another one's draws.
    ss = np.random.SeedSequence(entropy=seed, spawn_key=(zlib.crc32(name.encode()),))
    return np.random.Generator(np.random.PCG64(ss))


class Section:
    """Typed, range-checked view over a config dict.

    If an rng is given, a value written as [lo, hi] is sampled uniformly,
    which is how scenarios get randomized per seed.

    Every key that gets read is remembered, so once a config is built
    reject_unknown() can flag the rest. A typo like [kilswitch] would
    otherwise just switch the kill switch off.
    """

    def __init__(self, data: dict, path: str = "", rng: np.random.Generator | None = None):
        if not isinstance(data, dict):
            raise ConfigError(f"{path or 'config'}: expected a table")
        self.data = data
        self.path = path
        self.rng = rng
        self._read: set[str] = set()
        self._kids: dict[str, Section | list[Section]] = {}

    def _where(self, key: str) -> str:
        return f"{self.path}.{key}" if self.path else key

    def has(self, key: str) -> bool:
        return key in self.data

    def _raw(self, key: str, default: Any) -> Any:
        self._read.add(key)
        if key in self.data:
            return self.data[key]
        if default is _MISSING:
            raise ConfigError(f"missing required key '{self._where(key)}'")
        return default

    def _check(self, key: str, v: float, lo: float | None, hi: float | None) -> None:
        if (lo is not None and v < lo) or (hi is not None and v > hi):
            raise ConfigError(f"{self._where(key)}: {v} not in [{lo}, {hi}]")

    def _sample(self, key: str, raw: Any, integer: bool, lo, hi) -> float | int:
        if isinstance(raw, list):
            if self.rng is None:
                raise ConfigError(f"{self._where(key)}: ranges are only allowed in scenarios")
            if len(raw) != 2 or not all(_is_num(x) for x in raw) or raw[0] > raw[1]:
                raise ConfigError(f"{self._where(key)}: range must be [lo, hi]")
            a, b = raw
            self._check(key, a, lo, hi)
            self._check(key, b, lo, hi)
            if integer:
                return int(self.rng.integers(int(a), int(b) + 1))
            return float(self.rng.uniform(a, b))
        if not _is_num(raw):
            raise ConfigError(f"{self._where(key)}: expected a number, got {raw!r}")
        if integer and float(raw) != int(raw):
            raise ConfigError(f"{self._where(key)}: expected an integer, got {raw}")
        self._check(key, raw, lo, hi)
        return int(raw) if integer else float(raw)

    def num(self, key: str, lo: float | None = None, hi: float | None = None, default: Any = _MISSING) -> float:
        raw = self._raw(key, default)
        return self._sample(key, raw, False, lo, hi)

    def int(self, key: str, lo: int | None = None, hi: int | None = None, default: Any = _MISSING) -> int:
        raw = self._raw(key, default)
        return self._sample(key, raw, True, lo, hi)

    def str(self, key: str, choices: tuple[str, ...] | None = None, default: Any = _MISSING) -> str:
        v = self._raw(key, default)
        if not isinstance(v, str):
            raise ConfigError(f"{self._where(key)}: expected a string")
        if choices and v not in choices:
            raise ConfigError(f"{self._where(key)}: '{v}' not one of {choices}")
        return v

    def bool(self, key: str, default: Any = _MISSING) -> bool:
        v = self._raw(key, default)
        if not isinstance(v, bool):
            raise ConfigError(f"{self._where(key)}: expected true/false")
        return v

    def names(self, key: str) -> list[str]:
        v = self._raw(key, _MISSING)
        if not isinstance(v, list) or not v or not all(isinstance(x, str) and x for x in v):
            raise ConfigError(f"{self._where(key)}: expected a non-empty list of names")
        if len(set(v)) != len(v):
            raise ConfigError(f"{self._where(key)}: duplicate names")
        return list(v)

    def value(self, key: str, default: Any = _MISSING) -> Any:
        """The raw value, for shapes the typed getters don't cover."""
        return self._raw(key, default)

    def sub(self, key: str, default: Any = _MISSING) -> Section:
        if key not in self._kids:
            self._kids[key] = Section(self._raw(key, default), self._where(key), self.rng)
        return self._kids[key]

    def items(self, key: str) -> list[Section]:
        if key not in self._kids:
            v = self._raw(key, [])
            if not isinstance(v, list):
                raise ConfigError(f"{self._where(key)}: expected an array of tables")
            self._kids[key] = [Section(x, f"{self._where(key)}[{i}]", self.rng) for i, x in enumerate(v)]
        return self._kids[key]

    def unread(self) -> list[str]:
        """Paths of keys nothing asked for, in this table and every table read below it."""
        out = [self._where(k) for k in self.data if k not in self._read]
        for kid in self._kids.values():
            for s in kid if isinstance(kid, list) else [kid]:
                out += s.unread()
        return out

    def reject_unknown(self) -> None:
        bad = self.unread()
        if bad:
            raise ConfigError(f"unknown keys {bad}")


def _is_num(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)
