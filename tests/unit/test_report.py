import json

from mm.analytics.report import write_report
from mm.cli import main
from mm.evaluate import load_plan, results_doc
from mm.sim.runner import run_many


def small_doc():
    plan = load_plan({
        "name": "t", "split": "test", "scenarios": ["calm", "toxic"], "strategies": ["fixed", "glft"],
        "seed_start": 1000, "seeds": 2, "duration_s": 70, "compare": [["glft", "fixed"]],
    })
    results = run_many(plan.jobs(), workers=1)
    return results_doc(plan, results, 1, 1.0)


def test_report_has_every_row_and_chart(tmp_path):
    doc = small_doc()
    files = write_report(doc, tmp_path)
    assert [f.name for f in files] == ["report.md", "pnl_by_scenario.png", "markouts.png", "equity.png"]
    for f in files[1:]:
        assert f.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    md = files[0].read_text()
    assert md.isascii()
    for sc in ("calm", "toxic"):
        for st in ("fixed", "glft"):
            assert f"| {sc} | {st} | 2 |" in md
    assert "### glft minus fixed" in md
    assert "## Mid vs true value" in md and "| true_markout_5s |" in md
    assert "x 2 seeds = 8 episodes" in md
    for f in files[1:]:
        assert f"]({f.name})" in md


def test_report_command_rebuilds_from_json(tmp_path, capsys):
    doc = small_doc()
    (tmp_path / "results.json").write_text(json.dumps(doc))
    assert main(["report", str(tmp_path / "results.json")]) == 0
    assert (tmp_path / "report.md").exists() and (tmp_path / "equity.png").exists()
    assert main(["report", str(tmp_path / "nope.json")]) == 2
    assert "no results" in capsys.readouterr().err
