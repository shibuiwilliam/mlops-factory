"""K02 (ADR-0066): product modules do not depend on development modules, except for listed reasons.

(The harness `claude_adapter` is shared infrastructure, classified `shared` in the materials map.)

"Development" modules build and verify the factory itself (task verification, hooks, the development and
factory-improvement loops, test support). "Product" modules run the factory. The dependency may only go
from development to product. Every exception is an entry in `ALLOWED` with the reason it exists, and an
entry nobody uses any more fails the test, so the list cannot rot.
"""

from __future__ import annotations

import ast
import importlib
import re
from pathlib import Path

import pytest

from mlops_factory.testing import materials

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
PACKAGE = SRC / "mlops_factory"


# (importer prefix, imported prefix, reason)
ALLOWED: tuple[tuple[str, str, str], ...] = (
    (
        "mlops_factory.cli",
        "mlops_factory.harness",
        "the CLI is the single entry point and registers the development commands (task, verify, trace, "
        "failures, scenarios); they are imported lazily and shown in their own panel (K04)",
    ),
    (
        "mlops_factory.cli",
        "mlops_factory.loops",
        "the CLI registers the development loop (`factory loop`) and the factory-improvement loop",
    ),
    (
        "mlops_factory.cli",
        "mlops_factory.testing",
        "`factory fixtures` writes the seed-fixed fixtures, and `factory smoke` (a use command) runs "
        "testing/<case>.run_smoke; so a use command rests on test scaffolding (limitation, ADR-0066)",
    ),
    (
        "mlops_factory.console.e2echeck",
        "mlops_factory.testing",
        "`factory console-e2e` builds its fixture project (the G03 anomaly template, releases, canary and "
        "hostile strings) with the test kits, imported inside `build_fixture_project` only; a use command "
        "rests on test scaffolding (limitation, ADR-0066), as `factory fixtures` and `factory smoke` do",
    ),
    (
        "mlops_factory.control.executor",
        "mlops_factory.testing.procs",
        "`proc_operations()` registers the child behaviours of the test process helpers by module name; "
        "only tests and scenario drivers call it",
    ),
    (
        "mlops_factory.agents.guard",
        "mlops_factory.harness.parallel",
        "the agent-neutral guard applies the parallel-development rules (a subagent writes only inside its "
        "claim; verify and done are the orchestrator's) to every agent's tool calls, as the Claude Code hook "
        "did (G07)",
    ),
    (
        "mlops_factory.agents.worktree",
        "mlops_factory.loops.protected",
        "importing an agent's work tree refuses the dev loop's protected paths and forbidden files: one list "
        "of what an agent may not change, not a second copy (G10)",
    ),
    (
        "mlops_factory.agents.broker",
        "mlops_factory.harness",
        "the broker answers an agent's typed requests about tasks and claims, which the harness keeps "
        "(G15); it never offers the harness's verify or done",
    ),
    (
        "mlops_factory.agents.broker",
        "mlops_factory.loops.prompt",
        "an agent's note is made safe with the loops' one sanitizer (`plain`) before it reaches the "
        "ledger (G15)",
    ),
    (
        "mlops_factory.report.coverage",
        "mlops_factory.harness",
        "the verification report reads the task definitions and evidence records the harness writes",
    ),
)


_MAP = materials.load(ROOT)


def _is_dev(module: str) -> bool:
    """Development = classified `dev` in docs/dev/materials.yaml (the single definition, K03)."""
    path = materials.module_path(ROOT, module)
    return path is not None and _MAP.category_of(path) == "dev"


def _under(module: str, prefix: str) -> bool:
    return module == prefix or module.startswith(prefix + ".")


def _module_name(path: Path) -> str:
    parts = list(path.relative_to(SRC).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _exists(module: str) -> bool:
    base = SRC / module.replace(".", "/")
    return base.with_suffix(".py").exists() or base.is_dir()


def _package_of(path: Path) -> list[str]:
    """The dotted package a file's relative imports are resolved against."""
    parts = list(path.relative_to(SRC).with_suffix("").parts)
    return parts if parts[-1] == "__init__" and parts.pop() else parts[:-1]


_DOTTED = re.compile(r"^mlops_factory(\.[A-Za-z_]\w*)+$")


def _imports(path: Path) -> set[tuple[int, str]]:
    """(line, module) for every import in the file, including those inside functions, relative imports
    (resolved) and string literals that are exactly a module name (`importlib.import_module("...")`,
    `case_module(..., package="...")`). A name imported from a package counts as the submodule when it is
    one."""
    found: set[tuple[int, str]] = set()
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update((node.lineno, a.name) for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = _package_of(path)
                base = base[: len(base) - (node.level - 1)] if node.level > 1 else base
                module = ".".join([*base, *([node.module] if node.module else [])])
            else:
                module = node.module or ""
            if not module:
                continue
            subs = [f"{module}.{a.name}" for a in node.names if _exists(f"{module}.{a.name}")]
            if subs:
                found.update((node.lineno, s) for s in subs)
            else:
                found.add((node.lineno, module))
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and _DOTTED.match(node.value)
            and _exists(node.value)
        ):
            found.add((node.lineno, node.value))
    return {(n, m) for n, m in found if m.startswith("mlops_factory")}


def _product_files() -> list[Path]:
    return [p for p in sorted(PACKAGE.rglob("*.py")) if not _is_dev(_module_name(p))]


def _edges() -> list[tuple[str, int, str]]:
    out = []
    for path in _product_files():
        me = _module_name(path)
        for line, mod in sorted(_imports(path)):
            if _is_dev(mod):
                out.append((me, line, mod))
    return out


def _allowed(importer: str, imported: str) -> bool:
    return any(_under(importer, a) and _under(imported, b) for a, b, _ in ALLOWED)


def test_product_modules_do_not_import_dev_modules() -> None:
    bad = [f"{me}:{line} -> {mod}" for me, line, mod in _edges() if not _allowed(me, mod)]
    assert not bad, (
        "product modules must not import development modules (ADR-0066); move the shared part out or add "
        "an allowance with a reason:\n" + "\n".join(bad)
    )


def test_every_allowance_has_a_reason_and_is_used() -> None:
    edges = _edges()
    for importer, imported, reason in ALLOWED:
        assert len(reason.split()) >= 5, f"allowance {importer} -> {imported} needs a real reason"
        assert any(_under(me, importer) and _under(mod, imported) for me, _, mod in edges), (
            f"allowance {importer} -> {imported} is not used any more; remove it"
        )
    # an allowance never names a development module as the importer
    assert not [a for a, _, _ in ALLOWED if _is_dev(a)]


def test_no_testkit_in_product_packages() -> None:
    leftovers = sorted(p.relative_to(ROOT).as_posix() for p in PACKAGE.rglob("testkit.py"))
    assert not leftovers, f"test kits belong in mlops_factory/testing/kits/: {leftovers}"
    kits = {p.stem for p in (PACKAGE / "testing" / "kits").glob("*.py")} - {"__init__"}
    assert kits >= {"approval", "feedback", "release", "labeling", "loops", "bench", "tracking"}


@pytest.mark.parametrize("kit", ["approval", "feedback", "release", "labeling", "loops", "bench", "tracking"])
def test_moved_helpers_are_importable(kit: str) -> None:
    module = importlib.import_module(f"mlops_factory.testing.kits.{kit}")
    assert module.__file__ is not None
    # a kit never reaches for a development loop's private state through the product package paths
    assert "testkit" not in module.__name__


def test_shared_refusals_are_one_definition() -> None:
    from mlops_factory.loops import dev
    from mlops_factory.loops.refusals import ENV_REFUSALS

    assert ("CLAUDECODE", "1") in ENV_REFUSALS and ("FACTORY_CLAUDE_CHILD", "1") in ENV_REFUSALS
    assert dev.ENV_REFUSALS is ENV_REFUSALS
    # the product loop reads the shared definition, not the development loop
    ops = (PACKAGE / "loops/operations/loop.py").read_text(encoding="utf-8")
    assert "loops.refusals import ENV_REFUSALS" in ops and "loops.dev import" not in ops
