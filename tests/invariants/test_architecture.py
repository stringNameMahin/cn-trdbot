"""I13: strategy and risk code can't reach the simulator, not even through another module.

If they could, a strategy could read the fundamental value or the scenario
config and every result would be worthless.
"""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
FORBIDDEN = ("mm.sim", "mm.evaluate", "mm.sweep", "mm.bench", "mm.cli")


def module_name(path: Path) -> str:
    parts = path.relative_to(SRC).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


MODULES = {module_name(p): p for p in (SRC / "mm").rglob("*.py")}


def names(source: str, package: str) -> set[str]:
    """Every dotted name an import in `source` could load, relative ones resolved against `package`."""
    out = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                up = package.split(".")[: len(package.split(".")) - node.level + 1]
                base = ".".join(up + [base] if base else up)
            out.add(base)
            # `from mm import sim` loads mm.sim
            out.update(f"{base}.{a.name}" for a in node.names)
    # importing a.b.c runs a and a.b first
    return {".".join(n.split(".")[:i]) for n in out for i in range(1, n.count(".") + 2)}


def deps(module: str) -> set[str]:
    path = MODULES[module]
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    return names(path.read_text(), package) & MODULES.keys()


def reach(module: str) -> set[str]:
    seen, todo = set(), [module]
    while todo:
        m = todo.pop()
        if m not in seen:
            seen.add(m)
            todo.extend(deps(m))
    return seen


def forbidden(m: str) -> bool:
    return any(m == f or m.startswith(f + ".") for f in FORBIDDEN)


def test_every_way_of_naming_the_simulator_is_seen():
    src = "from mm import sim\nfrom ..sim import fundamental\nimport mm.sim.runner as r\nfrom . import glft\n"
    got = names(src, "mm.strategy")
    assert {"mm.sim", "mm.sim.fundamental", "mm.sim.runner", "mm.strategy.glft"} <= got


@pytest.mark.parametrize("package", ["strategy", "risk", "core", "accounting", "analytics"])
def test_no_path_to_the_simulator(package):
    mods = [m for m in MODULES if m.startswith(f"mm.{package}")]
    assert len(mods) > 1
    for m in mods:
        bad = sorted(x for x in reach(m) if forbidden(x))
        assert not bad, f"{m} reaches {bad}"
