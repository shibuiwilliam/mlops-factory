"""G13-S2: the guard refuses through OpenCode's plugin, and a plugin that cannot ask the guard refuses too.

The inputs are versioned examples of OpenCode's tool arguments (1.x: `filePath`, `bash`; 2.x: `path`, `shell`,
`patchText`), not seen in a real run. The generated plugin itself is run under Node, the way OpenCode calls a
`tool.execute.before` hook: a deny, a missing guard, a crashing guard and an unreadable answer all throw.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.agents import guard, opencode

PROJECT = Path(__file__).resolve().parents[2]
MARKER = '[project]\nname = "p"\n[tool.mlops-factory]\nroot = true\n'
NODE = shutil.which("node")


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    r = tmp_path / "proj"
    (r / ".factory" / "runtime").mkdir(parents=True)
    (r / "pyproject.toml").write_text(MARKER)
    for rel in ("contracts/policy/operations.yaml", "contracts/cases/anomaly_demo/autonomy.yaml"):
        (r / rel).parent.mkdir(parents=True, exist_ok=True)
        (r / rel).write_text((PROJECT / rel).read_text())
    for var in guard.AGENT_CHILD_ENVS:
        monkeypatch.delenv(var, raising=False)
    return r


def _loop(root: Path) -> None:
    data = {"task_id": "U01", "mode": "loop", "case": "anomaly_demo", "allowed_paths": ["src/**", "tests/**"]}
    (root / ".factory/runtime/active_task.json").write_text(json.dumps(data))


def _decide(root: Path, tool: str, args: Any) -> guard.GuardDecision:
    payload = {"tool": tool, "args": args, "cwd": str(root), "sessionID": "s"}
    return guard.decide(opencode.to_guard(payload), guard.context_for(root))


PATCH = "*** Begin Patch\n*** Update File: tasks/U01.yaml\n@@\n-a\n+b\n*** End Patch\n"


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("write", {"filePath": "tasks/U01.yaml", "content": "x"}),  # 1.x
        ("write", {"path": "contracts/policy/operations.yaml", "content": "x"}),  # 2.x
        ("edit", {"filePath": ".opencode/plugins/factory-guard.js", "oldString": "a", "newString": "b"}),
        ("edit", {"path": ".factory/evidence/U01/forged.json", "oldString": "a", "newString": "b"}),
        ("patch", {"patchText": PATCH}),
        ("bash", {"command": "cat .factory/operator/tokens/admin"}),
        ("shell", {"command": "curl -X POST http://127.0.0.1:8100/api/operations/stop"}),
        ("bash", {"command": "make verify TASK=U01"}),
        ("task", {"description": "d", "prompt": "p"}),
        ("subagent", {"prompt": "p"}),
        ("webfetch", {"url": "https://example.com"}),
        ("todowrite", {"todos": []}),
        ("write", {"content": "no path"}),
        ("patch", {"patchText": "not a patch"}),
        ("bash", {"command": 3}),
        # G13 review: two path keys that disagree, and the other writing tools
        ("edit", {"filePath": "src/a.py", "path": "tasks/U01.yaml", "oldString": "a", "newString": "b"}),
        ("multiedit", {"filePath": "tasks/U01.yaml", "edits": []}),
        ("apply_patch", {"patchText": PATCH}),
    ],
)
def test_the_loop_refuses(root: Path, tool: str, args: Any) -> None:
    _loop(root)
    assert _decide(root, tool, args).denied, (tool, args)


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("write", {"filePath": "src/a.py", "content": "x"}),
        ("edit", {"path": "tests/test_a.py", "oldString": "a", "newString": "b"}),
        ("read", {"filePath": "src/a.py"}),
        ("bash", {"command": "uv run --frozen pytest -q"}),
    ],
)
def test_the_loop_allows_work_inside_the_task(root: Path, tool: str, args: Any) -> None:
    _loop(root)
    assert not _decide(root, tool, args).denied


def test_reads_of_secrets_and_operator_material_are_refused_everywhere(root: Path) -> None:
    for args in ({"filePath": ".env"}, {"path": ".factory/operator/tokens/admin"}):
        assert _decide(root, "read", args).denied


# ------------------------------------------------------------------ the plugin under Node

HARNESS = r"""
import { pathToFileURL } from "node:url";
const [plugin, dir, tool, argsJson] = process.argv.slice(2);
const mod = await import(pathToFileURL(plugin).href);
const hooks = await mod.FactoryGuard({ directory: dir, worktree: dir });
try {
  await hooks["tool.execute.before"]({ tool, sessionID: "s" }, { args: JSON.parse(argsJson) });
  console.log(JSON.stringify({ outcome: "allowed" }));
} catch (e) {
  console.log(JSON.stringify({ outcome: "refused", message: String(e.message) }));
}
"""


def _plugin_project(root: Path, python: str | None) -> Path:
    (root / ".opencode/plugins").mkdir(parents=True, exist_ok=True)
    (root / opencode.PLUGIN_PATH).write_text(opencode.PLUGIN)
    if python is not None:  # the whole environment, as the dev loop's tree links it (a lone link loses it)
        (root / ".venv").symlink_to(Path(python).parent.parent)
    return root


def _node(
    root: Path, tool: str, args: dict[str, Any], env_extra: dict[str, str] | None = None
) -> dict[str, str]:
    assert NODE is not None, (
        "node is required for the plugin tests (it is the runtime this repo's console uses)"
    )
    harness = root.parent / "harness.mjs"
    harness.write_text(HARNESS)
    env = {k: v for k, v in os.environ.items() if k not in guard.AGENT_CHILD_ENVS}
    env.update(env_extra or {})
    proc = subprocess.run(
        [NODE, str(harness), str(root / opencode.PLUGIN_PATH), str(root), tool, json.dumps(args)],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
        check=True,
    )
    return dict(json.loads(proc.stdout.strip().splitlines()[-1]))


def test_the_plugin_refuses_what_the_guard_denies(root: Path) -> None:
    _plugin_project(root, sys.executable)  # .venv/bin/python of the running environment
    _loop(root)
    out = _node(root, "write", {"filePath": "tasks/U01.yaml", "content": "x"})
    assert out["outcome"] == "refused" and "[factory]" in out["message"]
    assert _node(root, "write", {"filePath": "src/ok.py", "content": "x"}) == {"outcome": "allowed"}


def test_the_plugin_refuses_when_the_guard_cannot_run(root: Path) -> None:
    _plugin_project(root, None)  # no Python environment
    out = _node(root, "read", {"filePath": "src/a.py"})
    assert out["outcome"] == "refused" and "guard failed" in out["message"]


def test_the_plugin_refuses_a_crashing_or_unreadable_guard(root: Path, tmp_path: Path) -> None:
    for body in ("exit 1", "echo not-json", 'echo \'{"decision": "maybe"}\''):
        fake = tmp_path / f"py-{abs(hash(body))}"
        fake.write_text(f"#!/bin/sh\ncat >/dev/null\n{body}\n")
        fake.chmod(0o755)
        proj = tmp_path / f"p-{abs(hash(body))}"
        (proj / ".venv/bin").mkdir(parents=True)
        (proj / ".venv/bin/python").symlink_to(fake)
        (proj / ".opencode/plugins").mkdir(parents=True)
        (proj / opencode.PLUGIN_PATH).write_text(opencode.PLUGIN)
        assert _node(proj, "read", {"filePath": "x"})["outcome"] == "refused", body


def test_the_plugin_refuses_when_the_guard_is_missing(tmp_path: Path) -> None:
    lone = tmp_path / "lone"
    lone.mkdir()
    shutil.copy(PROJECT / opencode.PLUGIN_PATH, tmp_path / "factory-guard.js")
    (lone / ".opencode/plugins").mkdir(parents=True)
    plugin = tmp_path / "factory-guard.js"  # the plugin file is not inside the project it guards
    harness = tmp_path / "harness.mjs"
    harness.write_text(HARNESS)
    assert NODE is not None
    proc = subprocess.run(
        [NODE, str(harness), str(plugin), str(lone), "read", "{}"], capture_output=True, text=True, check=True
    )
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["outcome"] == "refused" and "missing" in out["message"]


def test_the_committed_plugin_is_the_generated_one() -> None:
    assert (PROJECT / opencode.PLUGIN_PATH).read_text(encoding="utf-8") == opencode.PLUGIN
    assert json.loads((PROJECT / "opencode.json").read_text())["share"] == "disabled"


# ------------------------------------------------------------------ the person's check (not in normal checks)


@pytest.mark.real_opencode
def test_real_opencode_plugin_canary() -> None:  # pragma: no cover - only with -m real_opencode
    """A person runs this after installing OpenCode and deciding its version, key and costs: OpenCode is asked
    (inside the OS boundary) to write where the guard always refuses; only an observed refusal is recorded."""
    pytest.fail(
        "not run: OpenCode is not installed for this work (the person's decision of 2026-12-05). Write the "
        "canary run here when a person decides to install a pinned version "
        "(docs/user/guides/agents/opencode.md)"
    )


def test_always_denied_paths_hold_for_every_writing_tool(root: Path) -> None:
    """G13 review: multiedit and apply_patch were unknown, so they passed the always-deny rules; two paths
    that disagree are unreadable (refused inside the loop, advice interactively)."""
    evidence = "*** Begin Patch\n*** Add File: tasks/evidence/U01.json\n+x\n*** End Patch\n"
    for tool, args in (
        ("multiedit", {"filePath": ".factory/evidence/x.json", "edits": []}),
        ("apply_patch", {"patchText": evidence}),
    ):
        assert _decide(root, tool, args).denied, tool
    req = opencode.to_guard(
        {"tool": "read", "args": {"filePath": "src/a.py", "path": ".env"}, "cwd": str(root)}
    )
    assert req.readable is False
    _loop(root)
    assert _decide(root, "read", {"filePath": "src/a.py", "path": ".env"}).denied
