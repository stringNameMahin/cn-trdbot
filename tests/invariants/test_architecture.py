"""I13: strategy and risk code can't import the simulator.

If they could, a strategy could read the fundamental value or the scenario
config and every result would be worthless.
"""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src" / "mm"


def imports(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(), str(path))
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module)
    return out


@pytest.mark.parametrize("package", ["strategy", "risk", "core", "accounting"])
def test_no_sim_imports(package):
    files = list((SRC / package).rglob("*.py"))
    assert files
    for f in files:
        bad = {m for m in imports(f) if m == "mm.sim" or m.startswith("mm.sim.")}
        assert not bad, f"{f.relative_to(SRC)} imports {bad}"
