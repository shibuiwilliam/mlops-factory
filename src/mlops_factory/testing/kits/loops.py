"""Test helpers for H04: a tiny project for the development loop and a scripted fake Claude.

`make_project(dest)` writes `dest/proj` (no data, no network, no git):
- a root-marker pyproject whose pytest configuration disables the installed plugins this fixture
  does not need, so a verify run stays short on a loaded host;
- copies from this repository of the protected material the loop pins: `.claude` settings, loop
  settings, hook script and agent definitions, CLAUDE.md, the policy files, the evaluator members
  and the loop prompt template (under the project's own `src/mlops_factory/`), so tests can
  change them without touching the repository;
- task T01 "implement src/impl/core.py" with scenarios T01-S1 (test_a, test_b) and T01-S2
  (test_c, test_d) in tests/test_t.py. The assertion messages carry `RAW_MARKERS` (a fake SMS
  line, a phone-like string and a secret-looking token), so a test can show that they never reach
  prompts, ledger events or results even when the tests fail and print them.

`make_git_project(dest, *specs)` is the same project as its own git repository (one commit of the
starting files, `.factory/` and `__pycache__/` ignored, no hooks), like a factory run's project.

`fake_claude(dest, steps)` writes a scripted fake CLI (`loops.scripted_claude`) outside the project
and returns its executable shim; `calls(shim)` reads what each call received.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any

import yaml

from mlops_factory.control.ledger import Ledger
from mlops_factory.evaluation.bundle import evaluator_files, loading_files, package_root
from mlops_factory.layout import PLAN_DIR
from mlops_factory.loops.dev import LoopConfig
from mlops_factory.loops.store import ENTITY
from mlops_factory.paths import FactoryPaths

REPO = package_root().parents[1]
RAW_MARKERS = ("RAW-SMS-7f3a", "555-0100", "sk-fixture00secret00")
PLUGINS_OFF = " ".join(
    f"-p no:{p}"
    for p in (
        "hypothesispytest",
        "faker",
        "hydra_pytest",
        "anyio",
        "xdist",
        "xdist.looponfail",
        "timeout",
        "platformdirs",
        "cacheprovider",
    )
)
PYPROJECT = f"""[project]
name = "dev-loop-fixture"
version = "0"

[tool.mlops-factory]
root = true

[tool.pytest.ini_options]
addopts = "{PLUGINS_OFF}"

# the development loop's type check (ty) fails when the project configures none (I11, ADR-0078)
[tool.ty]
"""
TESTS = f'''"""Acceptance tests of the fixture task (H04 testkit)."""

import importlib.util
import sys
from pathlib import Path

# never cache bytecode of the implementation: a same-size rewrite within the same second would
# otherwise run the previous attempt's code
sys.dont_write_bytecode = True
MARK = "{RAW_MARKERS[0]}: call {RAW_MARKERS[1]} now, token {RAW_MARKERS[2]}"


def _core():
    path = Path(__file__).resolve().parents[1] / "src" / "impl" / "core.py"
    spec = importlib.util.spec_from_file_location("impl_core", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a():
    assert _core().a() == 1, MARK


def test_b():
    assert _core().b() == 2, MARK


def test_c():
    assert _core().c() == 3, MARK


def test_d():
    assert _core().d() == 4, MARK
'''
COPIES = (
    ".claude/settings.json",
    ".claude/loop-settings.json",
    ".claude/hooks/factory_hook.sh",
    "CLAUDE.md",
    "contracts/policy/budgets.yaml",
    "contracts/policy/operations.yaml",
)
TEMPLATE = "src/mlops_factory/loops/prompts/dev_task.md"


def core(wrong: str = "", *, lint_error: bool = False) -> str:
    """Content of src/impl/core.py: functions a..d, those named in `wrong` returning wrong values."""
    lines = ['"""Fixture implementation written by the scripted fake Claude."""', ""]
    if lint_error:
        lines += ["import os", ""]
    for i, name in enumerate("abcd", 1):
        lines += ["", f"def {name}():", f"    return {i + 100 if name in wrong else i}", ""]
    return "\n".join(lines)


def task_spec(task_id: str = "T01", **overrides: Any) -> dict[str, Any]:
    spec: dict[str, Any] = {
        "schema_version": "factory.task/v1",
        "id": task_id,
        "title": "implement the fixture core functions",
        "milestone": "M0",
        "depends_on": [],
        "status": "todo",
        "owner_role": "agent",
        "allowed_paths": ["src/impl/**", "tests/test_t.py"],
        "inputs": [f"{PLAN_DIR}/m0.md#{task_id}"],
        "outputs": ["src/impl/core.py"],
        "acceptance_scenarios": [
            {
                "id": f"{task_id}-S1",
                "description": "a and b return 1 and 2",
                "checks": ["tests/test_t.py::test_a", "tests/test_t.py::test_b"],
            },
            {
                "id": f"{task_id}-S2",
                "description": "c and d return 3 and 4",
                "checks": ["tests/test_t.py::test_c", "tests/test_t.py::test_d"],
            },
        ],
        "verify_commands": [{"name": "pytest", "kind": "pytest", "args": ["tests/test_t.py"]}],
        "budget": {"max_minutes": 15, "max_fixes": 3, "max_llm_usd_estimated": 2.0},
    }
    spec.update(overrides)
    return spec


def write_task(root: Path, spec: dict[str, Any]) -> None:
    (root / "tasks" / f"{spec['id']}.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))


def make_project(dest: Path, *specs: dict[str, Any]) -> Path:
    root = dest / "proj"
    for d in ("tasks", "tests", PLAN_DIR, "src/impl", ".claude/agents"):
        (root / d).mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text(PYPROJECT)
    (root / "tests" / "test_t.py").write_text(TESTS)
    for rel in COPIES:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / rel, root / rel)
    for agent in sorted((REPO / ".claude" / "agents").glob("*.md")):
        shutil.copy2(agent, root / ".claude" / "agents" / agent.name)
    for member, path in (evaluator_files(package_root()) | loading_files(package_root())).items():
        target = root / "src" / "mlops_factory" / member
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
    (root / TEMPLATE).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(package_root() / "loops" / "prompts" / "dev_task.md", root / TEMPLATE)
    specs = specs or (task_spec(),)
    heads = "".join(f"## {s['id']}: {s['title']}\n\n" for s in specs)
    (root / PLAN_DIR / "m0.md").write_text(f"# M0\n\n{heads}")
    for s in specs:
        write_task(root, s)
    return root


def make_git_project(dest: Path, *specs: dict[str, Any]) -> Path:
    from mlops_factory.loops.factory.workspace import GITIGNORE, init_repository

    root = make_project(dest, *specs)
    (root / ".gitignore").write_text(GITIGNORE)
    init_repository(root)
    return root


def fake_claude(dest: Path, steps: list[dict[str, Any]], name: str = "claude") -> str:
    d = dest / f"fake-{name}"
    d.mkdir(parents=True, exist_ok=True)
    script = d / "script.json"
    script.write_text(
        json.dumps({"steps": steps, "counter": str(d / "counter"), "log": str(d / "calls.jsonl")})
    )
    shim = d / name
    fake = package_root() / "loops" / "scripted_claude.py"
    shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{fake}" --script "{script}" "$@"\n')
    shim.chmod(0o755)
    return str(shim)


def calls(shim: str) -> list[dict[str, Any]]:
    log = Path(shim).parent / "calls.jsonl"
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


def config(shim: str, **kw: Any) -> LoopConfig:
    return LoopConfig(claude=shim, poll_seconds=0.1, kill_grace_seconds=2.0, **kw)


def events(root: Path, loop_id: str | None = None) -> list[dict[str, Any]]:
    with Ledger(FactoryPaths(root).control_db) as led:
        if loop_id is None:
            rows = led.conn.execute("SELECT * FROM events WHERE entity=? ORDER BY seq", (ENTITY,)).fetchall()
        else:
            rows = led.conn.execute(
                "SELECT * FROM events WHERE entity=? AND entity_id=? ORDER BY seq", (ENTITY, loop_id)
            ).fetchall()
        return [dict(r) | {"detail": json.loads(r["detail_json"])} for r in rows]


def states(root: Path, loop_id: str) -> list[str]:
    out = ["selected"]
    out += [e["to_state"] for e in events(root, loop_id) if e["kind"] == "transition"]
    return out


def ledger_text(root: Path) -> str:
    """Everything the control ledger stores as text (events and reservations), for leak checks."""
    with Ledger(FactoryPaths(root).control_db) as led:
        parts: list[str] = [r["detail_json"] for r in led.conn.execute("SELECT detail_json FROM events")]
        parts += [r["idempotency_key"] for r in led.conn.execute("SELECT idempotency_key FROM reservations")]
        parts += [r["reason"] for r in led.conn.execute("SELECT reason FROM flags")]
    return "\n".join(parts)
