from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from mm.analytics.report import write_report
from mm.config import ConfigError, find_config, load_toml
from mm.evaluate import load_plan, results_doc
from mm.sim.runner import EpisodeResult, run_episode, run_many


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


def _f(v: float | None, width: int, digits: int = 2) -> str:
    return f"{'-':>{width}}" if v is None else f"{v:>{width}.{digits}f}"


def print_summary(rows: list[dict]) -> None:
    head = (
        f"{'scenario':<10} {'strategy':<10} {'n':>3} {'pnl mean':>9} {'pnl std':>8} {'sharpe1m':>8} "
        f"{'max dd':>7} {'inv std':>7} {'max|q|':>6} {'fills':>6} {'edge':>6} {'mo 1s':>6} {'mo 5s':>6} {'mo 30s':>6} {'t edge':>6} {'t mo5':>6} {'halt':>4}"
    )
    print(head)
    print("-" * len(head))
    last = None
    for r in rows:
        if last is not None and r["scenario"] != last:
            print()
        last = r["scenario"]
        print(
            f"{r['scenario']:<10} {r['strategy']:<10} {r['n']:>3} {r['pnl_mean']:>9.1f} {r['pnl_std']:>8.1f} "
            f"{_f(r['sharpe_1m'], 8)} {r['max_dd_mean']:>7.1f} {r['inv_std_mean']:>7.2f} {r['max_abs_q']:>6} "
            f"{r['fills_mean']:>6.1f} {_f(r['edge'], 6)} {_f(r['markout_1s'], 6)} {_f(r['markout_5s'], 6)} "
            f"{_f(r['markout_30s'], 6)} {_f(r.get('true_edge'), 6)} {_f(r.get('true_markout_5s'), 6)} {r['halted']:>4}"
        )


def print_comparisons(rows: list[dict]) -> None:
    pairs = list(dict.fromkeys((r["a"], r["b"]) for r in rows))
    for a, b in pairs:
        print(f"{a} minus {b}, paired by seed (95% bootstrap CI, exact sign test):")
        head = f"{'scenario':<10} {'metric':<15} {'n':>3} {'mean diff':>10} {'95% CI':>21} {'a > b':>7} {'p':>7}"
        print(head)
        print("-" * len(head))
        for r in rows:
            if (r["a"], r["b"]) != (a, b):
                continue
            ci = f"[{r['ci_lo']:.2f}, {r['ci_hi']:.2f}]"
            mark = " *" if r["ci_lo"] > 0 or r["ci_hi"] < 0 else ""
            print(
                f"{r['scenario']:<10} {r['metric']:<15} {r['n']:>3} {r['mean_diff']:>10.2f} {ci:>21} "
                f"{r['a_higher']:>4}/{r['n']:<2} {r['p_sign']:>7.3f}{mark}"
            )
        print("* CI excludes 0")
        print()


def output_dir(path: str) -> Path:
    """Make the output folder and check it's writable before spending minutes on a run."""
    out = Path(path)
    probe = out / ".write_test"
    try:
        out.mkdir(parents=True, exist_ok=True)
        probe.write_text("")
        probe.unlink()
    except OSError as e:
        raise ConfigError(f"can't write to {out}: {e.strerror or e}") from None
    return out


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


def cmd_eval(args: argparse.Namespace) -> int:
    plan = load_plan(load_toml(find_config("eval", args.profile)))
    out = output_dir(args.out)
    jobs = plan.jobs()
    workers = min(args.workers or os.cpu_count() or 1, len(jobs))
    print(
        f"eval '{plan.name}' ({plan.split} seeds {plan.seeds[0]}-{plan.seeds[-1]}): "
        f"{len(plan.strategies)} strategies x {len(plan.scenarios)} scenarios x {len(plan.seeds)} seeds "
        f"= {len(jobs)} episodes on {workers} workers"
    )
    t0 = time.perf_counter()
    results = run_many(jobs, workers)
    wall = time.perf_counter() - t0
    doc = results_doc(plan, results, workers, wall)

    print()
    print_summary(doc["summary"])
    print()
    print("pnl in ticks per episode. edge and markouts (mo) in ticks per lot, negative mo = picked off.")
    print("t edge, t mo5 = the same against the sim's hidden fair value. mid markouts are biased low when we are the touch.")
    print("sharpe1m = mean / std of 1 minute pnl, not annualized.")
    print()
    if doc["comparisons"]:
        print_comparisons(doc["comparisons"])

    (out / "results.json").write_text(json.dumps(doc, indent=1))
    files = write_report(doc, out)
    crashed = [r for r in results if r.error and not r.error.startswith("kill switch")]
    for r in crashed:
        print(f"warning: {r.strategy} on {r.scenario} seed {r.seed} stopped: {r.error}")
    print(f"\n{len(results)} episodes in {wall:.1f} s. wrote results.json, " + ", ".join(f.name for f in files) + f" to {out}")
    return 1 if crashed else 0


def cmd_sweep(args: argparse.Namespace) -> int:
    from mm.analytics.metrics import summarize
    from mm.analytics.report import frontier_chart
    from mm.sweep import sweep_jobs

    plan = load_plan(load_toml(find_config("eval", args.profile)))
    try:
        values = [float(x) for x in args.values.split(",") if x.strip()]
    except ValueError:
        raise ConfigError(f"sweep: bad --values '{args.values}'") from None
    if not values:
        raise ConfigError("sweep: no values given")
    strategy = load_toml(find_config("strategies", args.strategy))
    jobs, labels = sweep_jobs(plan, strategy, args.param, values)
    out = output_dir(args.out)
    workers = min(args.workers or os.cpu_count() or 1, len(jobs))
    print(
        f"sweep {args.param} in {values} for {args.strategy}, '{plan.name}' seeds "
        f"{plan.seeds[0]}-{plan.seeds[-1]}: {len(jobs)} episodes on {workers} workers"
    )
    t0 = time.perf_counter()
    rows = summarize(run_many(jobs, workers))
    wall = time.perf_counter() - t0

    print()
    head = f"{'scenario':<10} {args.param:>14} {'pnl mean':>9} {'pnl std':>8} {'inv std':>7} {'max dd':>7} {'fills':>6} {'mo 5s':>6}"
    print(head)
    print("-" * len(head))
    last = None
    for r in rows:
        if last is not None and r["scenario"] != last:
            print()
        last = r["scenario"]
        print(
            f"{r['scenario']:<10} {labels[r['strategy']]:>14g} {r['pnl_mean']:>9.1f} {r['pnl_std']:>8.1f} "
            f"{r['inv_std_mean']:>7.2f} {r['max_dd_mean']:>7.1f} {r['fills_mean']:>6.1f} {_f(r['markout_5s'], 6)}"
        )
    doc = {
        "strategy": args.strategy, "param": args.param, "values": values, "profile": plan.name,
        "seeds": [plan.seeds[0], plan.seeds[-1]], "wall_s": round(wall, 2), "rows": rows,
    }
    name = args.param.replace(".", "_")
    (out / f"sweep_{name}.json").write_text(json.dumps(doc, indent=1))
    chart = frontier_chart(rows, labels, args.param, out / f"frontier_{name}.png")
    print(f"\n{len(jobs)} episodes in {wall:.1f} s. wrote sweep_{name}.json, {chart.name} to {out}")
    return 0


def cmd_bench(args: argparse.Namespace) -> int:
    from mm.bench import run_all
    from mm.evaluate import environment

    out = output_dir(args.out)
    print(f"benchmarking ({args.repeats} repeats after a warmup, single process)...")
    res = run_all(repeats=args.repeats)
    res["environment"] = environment()
    m, s, d, t = res["matching_ops_s"], res["sim_events_s"], res["decision_us"], res["targets"]
    print(f"matching   {m['median']:>10,.0f} ops/s     IQR {m['iqr']:>8,.0f}   target >= {t['matching_ops_s']:,}")
    print(f"simulator  {s['median']:>10,.0f} events/s  IQR {s['iqr']:>8,.0f}   target >= {t['sim_events_s']:,}")
    print(
        f"decision   p50 {d['p50']:.1f} us, p95 {d['p95']:.1f} us, p99 {d['p99']:.1f} us, max {d['max']:.1f} us "
        f"over {d['calls']} calls   target p99 < {t['decision_p99_us']} us"
    )
    (out / "bench.json").write_text(json.dumps(res, indent=1))
    print(f"wrote {out / 'bench.json'}")
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    src = Path(args.results)
    try:
        doc = json.loads(src.read_text())
    except FileNotFoundError:
        raise ConfigError(f"no results at {src}") from None
    files = write_report(doc, src.parent)
    print("wrote " + ", ".join(str(f) for f in files))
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

    for name, profile, text in (("eval", "full", "evaluate strategies over many seeds"), ("demo", "quick", "the quick eval")):
        p = sub.add_parser(name, help=text)
        p.add_argument("--profile", default=profile, help="eval profile name or path to a .toml")
        p.add_argument("--workers", type=int, help="processes to use (default: all cores)")
        p.add_argument("--out", default="out", help="output folder")
        p.set_defaults(func=cmd_eval)

    p = sub.add_parser("sweep", help="one strategy across values of one parameter, on tuning seeds")
    p.add_argument("--strategy", default="glft", help="strategy name or path to a .toml")
    p.add_argument("--param", default="gamma", help="config key, dotted for tables (toxicity.beta)")
    p.add_argument("--values", default="0.02,0.05,0.1,0.2,0.5,1", help="comma separated")
    p.add_argument("--profile", default="tune", help="eval profile; must use tuning seeds")
    p.add_argument("--workers", type=int, help="processes to use (default: all cores)")
    p.add_argument("--out", default="out", help="output folder")
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("bench", help="matching, simulator and decision latency benchmarks")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--out", default="out", help="output folder")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("report", help="rebuild report.md and charts from a results.json")
    p.add_argument("results", nargs="?", default="out/results.json")
    p.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2
