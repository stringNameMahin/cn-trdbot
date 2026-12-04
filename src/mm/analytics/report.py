from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# reference palette slots 1-3 in fixed order, run through the dataviz validator
# (all pairs pass on white). orange and aqua are under 3:1 contrast, so every
# chart names its series in text and the report carries the full table.
SERIES = ("#257de0", "#f47230", "#00b894")
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
DPI = 110


def _fmt(v: float | None, digits: int = 2) -> str:
    return "-" if v is None else f"{v:.{digits}f}"


def _style(ax, title: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=10)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_2, labelsize=8, length=0)
    ax.axhline(0, color=AXIS, linewidth=1, zorder=1)


def _grid(n: int, title: str):
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 2.9 * rows + 0.6), squeeze=False)
    fig.patch.set_facecolor("white")
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=11)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes.flat


def _legend(fig, colors: dict[str, str]) -> None:
    handles = [plt.Line2D([], [], color=c, linewidth=2, marker="o", markersize=5) for c in colors.values()]
    leg = fig.legend(handles, list(colors), loc="upper right", ncol=len(colors), frameon=False, fontsize=8)
    for text in leg.get_texts():
        text.set_color(INK_2)


def _end_labels(ax, ends: list[tuple[str, float, float]]) -> None:
    """Name each line at its right end, nudged apart so they don't overlap."""
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.07
    ends = sorted(ends, key=lambda e: e[2])
    ys: list[float] = []
    for _, _, y in ends:
        ys.append(max(y, ys[-1] + gap) if ys else y)
    # if the stack ran off the top, slide all of it back down
    over = ys[-1] - (hi - gap / 2) if ys else 0
    if over > 0:
        ys = [y - over for y in ys]
    for (name, x, _), y in zip(ends, ys):
        ax.annotate(
            name, (x, y), xytext=(4, 0), textcoords="offset points",
            va="center", fontsize=7, color=INK_2, annotation_clip=False,
        )


def _save(fig, path: Path) -> Path:
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    return path


def pnl_chart(doc: dict, colors: dict[str, str], path: Path) -> Path:
    scenarios = doc["scenarios"]
    fig, axes = _grid(len(scenarios), "PnL per episode in ticks, one dot per seed, line = median")
    rng = np.random.default_rng(0)
    for ax, sc in zip(axes, scenarios):
        _style(ax, sc)
        for i, st in enumerate(colors):
            ys = np.array([e["pnl"] for e in doc["episodes"] if e["scenario"] == sc and e["strategy"] == st])
            if not len(ys):
                continue
            xs = i + rng.uniform(-0.18, 0.18, len(ys))
            ax.scatter(xs, ys, s=22, color=colors[st], alpha=0.75, linewidths=0, zorder=2)
            ax.hlines(np.median(ys), i - 0.3, i + 0.3, color=INK, linewidth=2, zorder=3)
        ax.set_xticks(range(len(colors)), list(colors))
        ax.tick_params(axis="x", labelsize=8, labelcolor=INK)
        ax.set_xlim(-0.6, len(colors) - 0.4)
    return _save(fig, path)


def markout_chart(doc: dict, colors: dict[str, str], horizons: list[str], path: Path) -> Path:
    scenarios = doc["scenarios"]
    fig, axes = _grid(len(scenarios), "Markout per lot in ticks after our fills (below 0 = picked off)")
    rows = {(r["scenario"], r["strategy"]): r for r in doc["summary"]}
    xs = list(range(len(horizons)))
    for k, (ax, sc) in enumerate(zip(axes, scenarios)):
        _style(ax, sc)
        ends = []
        for st, c in colors.items():
            r = rows.get((sc, st))
            if r is None:
                continue
            ys = [r[f"markout_{h}s"] for h in horizons]
            if any(y is None for y in ys):
                continue
            ax.plot(xs, ys, color=c, linewidth=2, marker="o", markersize=5, zorder=2)
            ends.append((st, xs[-1], ys[-1]))
        ax.set_xticks(xs, [f"{h}s" for h in horizons])
        ax.set_xlim(-0.2, len(xs) - 0.4)
        if k == 0:
            _end_labels(ax, ends)
    _legend(fig, colors)
    return _save(fig, path)


def equity_chart(doc: dict, colors: dict[str, str], path: Path) -> Path:
    scenarios = doc["scenarios"]
    fig, axes = _grid(len(scenarios), "Median equity across seeds, ticks vs minutes")
    for k, (ax, sc) in enumerate(zip(axes, scenarios)):
        _style(ax, sc)
        ends = []
        for st, c in colors.items():
            paths = [e["equity"] for e in doc["episodes"] if e["scenario"] == sc and e["strategy"] == st and e["equity"]]
            if not paths:
                continue
            n = min(len(p) for p in paths)
            med = np.median(np.array([p[:n] for p in paths]), axis=0)
            t = (np.arange(n) + 1) / 60
            ax.plot(t, med, color=c, linewidth=2, zorder=2)
            ends.append((st, t[-1], med[-1]))
        if k == 0:
            _end_labels(ax, ends)
    _legend(fig, colors)
    return _save(fig, path)


def frontier_chart(rows: list[dict], labels: dict[str, float], param: str, path: Path) -> Path:
    """Mean pnl against inventory std, one panel per scenario, one point per parameter value."""
    scenarios = list(dict.fromkeys(r["scenario"] for r in rows))
    fig, axes = _grid(len(scenarios), f"Mean pnl vs inventory std as {param} changes (ticks / lots)")
    for ax, sc in zip(axes, scenarios):
        _style(ax, sc)
        pts = sorted((labels[r["strategy"]], r["inv_std_mean"], r["pnl_mean"]) for r in rows if r["scenario"] == sc)
        xs, ys = [p[1] for p in pts], [p[2] for p in pts]
        ax.plot(xs, ys, color=SERIES[0], linewidth=2, marker="o", markersize=5, zorder=2)
        for v, x, y in pts:
            ax.annotate(f"{v:g}", (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7, color=INK_2)
        ax.set_xlabel("inventory std (lots)", fontsize=8, color=INK_2)
    return _save(fig, path)


def _summary_table(rows: list[dict]) -> list[str]:
    out = [
        "| scenario | strategy | n | pnl mean | pnl std | sharpe 1m | max dd | inv std | max abs q | fills | edge | mo 1s | mo 5s | mo 30s | halted |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        out.append(
            f"| {r['scenario']} | {r['strategy']} | {r['n']} | {r['pnl_mean']:.1f} | {r['pnl_std']:.1f} | "
            f"{_fmt(r['sharpe_1m'])} | {r['max_dd_mean']:.1f} | {r['inv_std_mean']:.2f} | {r['max_abs_q']} | "
            f"{r['fills_mean']:.1f} | {_fmt(r['edge'])} | {_fmt(r['markout_1s'])} | {_fmt(r['markout_5s'])} | "
            f"{_fmt(r['markout_30s'])} | {r['halted']} |"
        )
    return out


def _truth_table(rows: list[dict]) -> list[str]:
    out = [
        "| scenario | strategy | edge mid | edge true | mo 5s mid | mo 5s true | mo 30s mid | mo 30s true |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        out.append(
            f"| {r['scenario']} | {r['strategy']} | {_fmt(r['edge'])} | {_fmt(r['true_edge'])} | "
            f"{_fmt(r['markout_5s'])} | {_fmt(r['true_markout_5s'])} | {_fmt(r['markout_30s'])} | {_fmt(r['true_markout_30s'])} |"
        )
    return out


def _comparison_tables(rows: list[dict]) -> list[str]:
    out: list[str] = []
    for a, b in dict.fromkeys((r["a"], r["b"]) for r in rows):
        out += [
            f"### {a} minus {b}",
            "",
            "| scenario | metric | n | mean diff | 95% CI | a > b | sign test p | CI excludes 0 |",
            "|---|---|---:|---:|---|---:|---:|---|",
        ]
        for r in rows:
            if (r["a"], r["b"]) != (a, b):
                continue
            sig = "yes" if r["ci_lo"] > 0 or r["ci_hi"] < 0 else ""
            out.append(
                f"| {r['scenario']} | {r['metric']} | {r['n']} | {r['mean_diff']:.2f} | "
                f"[{r['ci_lo']:.2f}, {r['ci_hi']:.2f}] | {r['a_higher']}/{r['n']} | {r['p_sign']:.3f} | {sig} |"
            )
        out.append("")
    return out


def write_report(doc: dict, out: Path) -> list[Path]:
    """report.md plus charts, all built from a results doc (see evaluate.results_doc)."""
    out.mkdir(parents=True, exist_ok=True)
    colors = dict(zip(doc["strategies"], SERIES))
    horizons = sorted({k.removeprefix("markout_").removesuffix("s") for k in doc["summary"][0] if k.startswith("markout_")}, key=int)
    charts = [
        pnl_chart(doc, colors, out / "pnl_by_scenario.png"),
        markout_chart(doc, colors, horizons, out / "markouts.png"),
        equity_chart(doc, colors, out / "equity.png"),
    ]

    env = doc["environment"]
    n = len(doc["episodes"])
    lines = [
        "# Evaluation report",
        "",
        f"Profile `{doc['profile']}`, {doc['split']} seeds {doc['seeds'][0]}-{doc['seeds'][1]}. "
        f"{len(doc['strategies'])} strategies x {len(doc['scenarios'])} scenarios x "
        f"{doc['seeds'][1] - doc['seeds'][0] + 1} seeds = {n} episodes "
        f"in {doc['wall_s']} s on {doc['workers']} workers.",
        f"Python {env['python']}, numpy {env['numpy']}, {env['platform']}, {env['cpus']} cpus.",
        "",
        "Every number here comes from `results.json` in the same folder.",
        "",
        "## Summary",
        "",
        *_summary_table(doc["summary"]),
        "",
        "- pnl, max dd: ticks per episode. edge and markouts (mo): ticks per lot.",
        "- edge = how far inside the mid we traded. markout = how far the mid then moved our way (negative = picked off).",
        "- sharpe 1m = mean / std of 1 minute pnl, pooled across seeds. Not annualized.",
        "- halted = episodes where the kill switch stopped quoting.",
        "",
    ]
    if "true_edge" in doc["summary"][0]:
        lines += [
            "## Mid vs true value",
            "",
            "The mid above includes our own quotes, which is all a real desk can see. When we are the touch in a "
            "thin book, a fill takes our quote out and the mid jumps without anyone knowing anything, so mid "
            "markouts overstate how much we got picked off. The sim also knows the hidden fair value, so here are "
            "the same numbers against it. The strategies never see it.",
            "",
            "Against the true value, getting picked off after a jump shows up in edge rather than markout: the value "
            "has already moved when the stale quote gets hit. Edge plus markout is the part that does not depend on "
            "which reference you use.",
            "",
            *_truth_table(doc["summary"]),
            "",
        ]
    if doc.get("comparisons"):
        lines += [
            "## Paired comparisons",
            "",
            "Same seed, same market, so the difference is the strategy. 95% bootstrap CI (10k resamples) and an exact sign test.",
            "",
            *_comparison_tables(doc["comparisons"]),
        ]
    if len(doc["strategies"]) > len(SERIES):
        lines += [f"Charts show the first {len(SERIES)} strategies; the tables have all of them.", ""]
    lines += ["## Charts", ""]
    lines += [f"![{p.stem}]({p.name})" for p in charts]
    lines.append("")
    report = out / "report.md"
    report.write_text("\n".join(lines))
    return [report, *charts]
