from mm.bench import bench_decisions, bench_matching, bench_sim, order_stream
from mm.cli import main


def test_order_stream_is_seeded_and_mixed():
    a, b = order_stream(2000, seed=1), order_stream(2000, seed=1)
    assert a == b and a != order_stream(2000, seed=2)
    kinds = {op[0] for op in a}
    assert kinds == {"N", "C"}


def test_benchmarks_return_sane_numbers():
    m = bench_matching(n=3000, repeats=2)
    assert m["median"] > 0 and len(m["runs"]) == 2
    s = bench_sim(duration_s=10, repeats=1)
    assert s["median"] > 0
    d = bench_decisions(duration_s=10)
    assert d["calls"] > 0
    assert 0 < d["p50"] <= d["p95"] <= d["p99"] <= d["max"]


def test_bench_command_writes_json(tmp_path, monkeypatch, capsys):
    import mm.bench

    monkeypatch.setattr(mm.bench, "run_all", lambda repeats: {
        "matching_ops_s": {"median": 1.0, "iqr": 0.0}, "sim_events_s": {"median": 1.0, "iqr": 0.0},
        "decision_us": {"calls": 1, "p50": 1.0, "p95": 1.0, "p99": 1.0, "max": 1.0}, "targets": mm.bench.TARGETS,
    })
    assert main(["bench", "--repeats", "1", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "bench.json").exists()
    assert "matching" in capsys.readouterr().out
