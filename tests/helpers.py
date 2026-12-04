from pathlib import Path

from mm.config import load_toml

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def scenario(name: str, **overrides) -> dict:
    cfg = load_toml(CONFIGS / "scenarios" / f"{name}.toml")
    cfg.update(overrides)
    return cfg


def strategy(name: str, **overrides) -> dict:
    cfg = load_toml(CONFIGS / "strategies" / f"{name}.toml")
    cfg.update(overrides)
    return cfg
