from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from mm.config import ConfigError, load_toml
from mm.sim.runner import EpisodeResult, run_episode


def config_dir() -> Path:
    env = os.environ.get("MM_CONFIGS")
    return Path(env) if env else Path(__file__).resolve().parents[2] / "configs"


def find_config(kind: str, name: str) -> Path:
    p = Path(name)
    if p.suffix == ".toml":
        return p
    return config_dir() / kind / f"{name}.toml"


def print_table(results: list[EpisodeResult]) -> None:
    head = f"{'scenario':<10} {'strategy':<10} {'seed':>6} {'pnl':>10} {'fills':>6} {'max|q|':>7} {'final q':>8} {'events':>8} {'wall s':>7}  digest"
    print(head)
    print("-" * len(head))
    for r in results:
        flag = "  HALTED" if r.halted else ""
        print(
            f"{r.scenario:<10} {r.strategy:<10} {r.seed:>6} {r.pnl:>10.1f} {r.fills:>6} "
            f"{r.max_abs_position:>7} {r.final_position:>8} {r.events:>8} {r.wall_s:>7.2f}  {r.digest[:12]}{flag}"
        )


def cmd_run(args: argparse.Namespace) -> int:
    scenario = load_toml(find_config("scenarios", args.scenario))
    strategy = load_toml(find_config("strategies", args.strategy))
    res = run_episode(scenario, strategy, args.seed, check=True if args.check else None)
    print_table([res])
    if res.error:
        print(f"strategy halted: {res.error}")
    if args.json:
        Path(args.json).write_text(json.dumps(res.to_dict(), indent=2))
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    scenario = load_toml(find_config("scenarios", "calm"))
    strategy = load_toml(find_config("strategies", "fixed"))
    results = [run_episode(scenario, strategy, seed) for seed in range(1000, 1003)]
    print_table(results)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mm", description="Market-making agent and LOB simulator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="run one episode")
    p.add_argument("--scenario", default="calm", help="scenario name or path to a .toml")
    p.add_argument("--strategy", default="fixed", help="strategy name or path to a .toml")
    p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--check", action="store_true", help="check every invariant after every event (slow)")
    p.add_argument("--json", help="write the result to this file")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("demo", help="short demo run")
    p.set_defaults(func=cmd_demo)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
