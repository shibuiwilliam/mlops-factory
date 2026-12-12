"""G07-S2, G07-S3: inside the loop the guard refuses what it cannot judge, and every tool reaches it.

S2: in strict mode (the bounded loop, or a process the factory started for an agent) a tool the translator
does not know, an MCP tool, a network tool, an input it cannot read, a write without a path, and a failure
of the guard itself are refused, through the decision function and through the hook process's exit code
(Claude Code treats only exit 2 as a refusal). Interactively they stay allowed: the guard is advice there
(design 20 §3.2).

S3: `.claude/settings.json` sends every tool to the hook (matcher `*`): a narrower matcher would let a tool it
does not name skip the guard entirely, which is how an MCP tool passed before G07.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.agents import claude_code, guard
from mlops_factory.harness import hooks

PROJECT = Path(__file__).resolve().parents[2]
MARKER = '[project]\nname = "p"\n[tool.mlops-factory]\nroot = true\n'
UNJUDGED = [
    ("TodoWrite", {"todos": []}),
    ("Task", {"prompt": "p"}),
    ("Agent", {"prompt": "p"}),
    ("WebFetch", {"url": "https://example.com"}),
    ("WebSearch", {"query": "q"}),
    ("mcp__filesystem__write_file", {"path": "src/a.py", "content": "x"}),
    ("mcp__github__create_pull_request", {}),
    ("SomeToolOfANewerVersion", {"file_path": "src/a.py"}),
    ("", {}),
]


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    r = tmp_path / "proj"
    (r / ".factory" / "runtime").mkdir(parents=True)
    (r / "pyproject.toml").write_text(MARKER)
    for rel in ("contracts/policy/operations.yaml", "contracts/cases/anomaly_demo/autonomy.yaml"):
        (r / rel).parent.mkdir(parents=True, exist_ok=True)
        (r / rel).write_text((PROJECT / rel).read_text())
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(r))
    monkeypatch.delenv(hooks.REENTRY_ENV, raising=False)
    for var in guard.AGENT_CHILD_ENVS:
        monkeypatch.delenv(var, raising=False)
    return r


def _loop(root: Path) -> None:
    data = {"task_id": "U01", "mode": "loop", "case": "anomaly_demo", "allowed_paths": ["src/**", "tests/**"]}
    (root / ".factory/runtime/active_task.json").write_text(json.dumps(data))


def _pre(root: Path, payload: Any) -> dict[str, Any] | None:
    os.environ.pop(hooks.REENTRY_ENV, None)
    return hooks.handle("PreToolUse", payload)[1]


def _call(root: Path, tool: str, tin: dict[str, Any]) -> dict[str, Any] | None:
    return _pre(root, {"tool_name": tool, "tool_input": tin, "cwd": str(root)})


def _denied(out: dict[str, Any] | None) -> bool:
    return bool(out) and out["hookSpecificOutput"]["permissionDecision"] == "deny"  # type: ignore[index]


# ------------------------------------------------------------------ S2: unknown tools


@pytest.mark.parametrize(("tool", "tin"), UNJUDGED)
def test_the_loop_refuses_a_tool_the_guard_cannot_judge(root: Path, tool: str, tin: dict[str, Any]) -> None:
    _loop(root)
    out = _call(root, tool, tin)
    assert _denied(out), (tool, out)
    assert "not allowed inside the loop" in json.dumps(out)


@pytest.mark.parametrize(("tool", "tin"), UNJUDGED)
def test_an_agent_child_refuses_them_without_an_active_loop(
    root: Path, monkeypatch: pytest.MonkeyPatch, tool: str, tin: dict[str, Any]
) -> None:
    monkeypatch.setenv("FACTORY_AGENT_SESSION", "1")
    assert _denied(_call(root, tool, tin))


@pytest.mark.parametrize(("tool", "tin"), UNJUDGED)
def test_interactively_they_stay_advice_only(root: Path, tool: str, tin: dict[str, Any]) -> None:
    assert _call(root, tool, tin) is None


def test_the_known_tools_keep_their_rules_in_the_loop(root: Path) -> None:
    _loop(root)
    assert _call(root, "Edit", {"file_path": "src/a.py"}) is None
    assert _call(root, "Read", {"file_path": "src/a.py"}) is None
    assert _call(root, "Bash", {"command": "uv run --frozen pytest -q"}) is None
    assert _denied(_call(root, "Edit", {"file_path": "docs/a.md"}))


# ------------------------------------------------------------------ S2: unreadable input


@pytest.mark.parametrize(
    "payload",
    [None, [], "text", 3, {"tool_name": 3}, {"tool_name": "Write", "tool_input": "src/a.py"}, {}],
)
def test_the_loop_refuses_an_input_it_cannot_read(root: Path, payload: Any) -> None:
    _loop(root)
    out = _pre(root, payload)
    assert _denied(out), out


@pytest.mark.parametrize("tool", sorted(claude_code.WRITE_TOOLS))
def test_the_loop_refuses_a_write_without_a_path(root: Path, tool: str) -> None:
    _loop(root)
    assert _denied(_call(root, tool, {"content": "x"}))


def test_interactively_an_unreadable_input_is_allowed(root: Path) -> None:
    assert _pre(root, None) is None
    assert _call(root, "Write", {"content": "x"}) is None


# ------------------------------------------------------------------ S2: guard failure


def test_a_failing_rule_in_the_loop_is_a_refusal(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _loop(root)

    def broken(*_a: object, **_k: object) -> guard.GuardDecision:
        raise RuntimeError("bug in a rule")

    monkeypatch.setattr(guard, "_shell_decision", broken)
    out = _call(root, "Bash", {"command": "ls"})
    assert _denied(out) and "guard failed (RuntimeError)" in json.dumps(out)


def test_a_failing_rule_interactively_is_a_hook_error_not_a_refusal(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_a: object, **_k: object) -> guard.GuardDecision:
        raise RuntimeError("bug in a rule")

    monkeypatch.setattr(guard, "_shell_decision", broken)
    with pytest.raises(RuntimeError):
        _call(root, "Bash", {"command": "ls"})


def _hook_process(
    root: Path, stdin: str, env_extra: dict[str, str] | None = None, *, cwd: Path | None = None
) -> subprocess.CompletedProcess[str]:
    drop = {*guard.AGENT_CHILD_ENVS, hooks.REENTRY_ENV, "CLAUDE_PROJECT_DIR", "FACTORY_PROJECT_ROOT"}
    env = {k: v for k, v in os.environ.items() if k not in drop}
    if cwd is None:
        env["CLAUDE_PROJECT_DIR"] = str(root)
    env.update(env_extra or {})
    return subprocess.run(
        [sys.executable, "-I", "-m", "mlops_factory.harness.hooks", "PreToolUse"],
        input=stdin,
        env=env,
        cwd=cwd or root,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_the_hook_process_refuses_unreadable_stdin_in_the_loop(root: Path) -> None:
    _loop(root)
    proc = _hook_process(root, "this is not json")
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout)["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_the_hook_process_allows_unreadable_stdin_interactively(root: Path) -> None:
    proc = _hook_process(root, "this is not json")
    assert proc.returncode == 0 and proc.stdout.strip() == "", (proc.stdout, proc.stderr)


def test_a_crashing_hook_exits_2_in_an_agent_child_and_1_interactively(root: Path, tmp_path: Path) -> None:
    """The hook crashes before any decision: it runs outside every project, so it cannot find its root."""
    nowhere = tmp_path / "nowhere"
    nowhere.mkdir()
    payload = json.dumps({"tool_name": "Bash", "tool_input": {"command": "ls"}, "cwd": str(nowhere)})
    proc = _hook_process(root, payload, {"FACTORY_AGENT_SESSION": "1"}, cwd=nowhere)
    assert proc.returncode == 2, (proc.returncode, proc.stderr)
    assert "refusing inside the loop" in proc.stderr
    proc = _hook_process(root, payload, cwd=nowhere)
    assert proc.returncode == 1, (proc.returncode, proc.stderr)
    assert "factory hook error" in proc.stderr


# ------------------------------------------------------------------ S3: every tool reaches the guard


def _pre_tool_use_entries() -> list[dict[str, Any]]:
    settings = json.loads((PROJECT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    entries = settings["hooks"]["PreToolUse"]
    assert isinstance(entries, list) and entries
    return entries


def test_the_pre_tool_use_hook_matches_every_tool() -> None:
    guarded = [
        e
        for e in _pre_tool_use_entries()
        if any(
            "factory_hook.sh" in h.get("command", "") and "PreToolUse" in h.get("command", "")
            for h in e["hooks"]
        )
    ]
    assert guarded, "no PreToolUse entry runs the factory hook"
    matchers = [e.get("matcher") for e in guarded]
    assert any(m in (None, "", "*") for m in matchers), f"the guard sees only some tools: {matchers}"


@pytest.mark.parametrize(
    "tool", ["Read", "Bash", "mcp__filesystem__write_file", "TodoWrite", "WebFetch", "NewTool"]
)
def test_a_tool_of_any_name_is_matched(tool: str) -> None:
    import re

    for e in _pre_tool_use_entries():
        m = e.get("matcher")
        if m in (None, "", "*") or re.fullmatch(m, tool):
            return
    pytest.fail(f"{tool} would not reach the guard")


# ------------------------------------------------------------------ S2: the shim and the process fail closed


SHIM = PROJECT / ".claude" / "hooks" / "factory_hook.sh"


def _shim(
    root: Path, event: str, env_extra: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    drop = {*guard.AGENT_CHILD_ENVS, hooks.REENTRY_ENV}
    env = {k: v for k, v in os.environ.items() if k not in drop}
    env.update({"CLAUDE_PROJECT_DIR": str(root), **(env_extra or {})})
    payload = json.dumps({"tool_name": "Bash", "tool_input": {"command": "ls"}, "cwd": str(root)})
    return subprocess.run(
        ["/bin/sh", str(SHIM), event], input=payload, env=env, capture_output=True, text=True, timeout=60
    )


def test_a_missing_environment_refuses_in_strict_mode_only(root: Path) -> None:
    """G07 review: the shim exited 1 (non-blocking) when the project's Python was missing."""
    assert _shim(root, "PreToolUse").returncode == 1
    proc = _shim(root, "PreToolUse", {"FACTORY_AGENT_SESSION": "1"})
    assert proc.returncode == 2 and "refusing inside the loop" in proc.stderr
    assert _shim(root, "PreToolUse", {"FACTORY_CLAUDE_CHILD": "1"}).returncode == 2
    _loop(root)
    assert _shim(root, "PreToolUse").returncode == 2
    assert _shim(root, "PostToolUse").returncode == 1  # only PreToolUse decides on a tool call


@pytest.mark.parametrize("code", [1, 3, 120, 137])
def test_a_crashing_guard_process_refuses_in_strict_mode(root: Path, code: int) -> None:
    """Any failure of the Python side (an import error exits 1 before `main` runs) refuses in strict mode."""
    py = root / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text(f"#!/bin/sh\ncat >/dev/null\necho broken >&2\nexit {code}\n")
    py.chmod(0o755)
    assert _shim(root, "PreToolUse").returncode == code
    assert _shim(root, "PreToolUse", {"FACTORY_AGENT_SESSION": "1"}).returncode == 2
    _loop(root)
    assert _shim(root, "PreToolUse").returncode == 2


@pytest.mark.parametrize("code", [0, 2])
def test_an_answer_of_the_guard_passes_through(root: Path, code: int) -> None:
    py = root / ".venv" / "bin" / "python"
    py.parent.mkdir(parents=True)
    py.write_text(f"#!/bin/sh\ncat >/dev/null\nexit {code}\n")
    py.chmod(0o755)
    assert _shim(root, "PreToolUse", {"FACTORY_AGENT_SESSION": "1"}).returncode == code


def test_deeply_nested_input_is_unreadable_and_refused_in_the_loop(root: Path) -> None:
    _loop(root)
    deep = "[" * 200_000 + "]" * 200_000
    proc = _hook_process(root, '{"tool_name": "mcp__x__y", "tool_input": {"a": ' + deep + "}}")
    assert proc.returncode == 0, proc.stderr[-500:]
    assert json.loads(proc.stdout)["hookSpecificOutput"]["permissionDecision"] == "deny"


def test_an_agent_child_never_writes_agent_memory(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """G07 review: a child could leave instructions for later sessions in Claude Code's project memory."""
    target = str(Path.home() / ".claude" / "projects" / "x" / "memory" / "MEMORY.md")
    assert _call(root, "Write", {"file_path": target}) is None  # a person's interactive session may
    monkeypatch.setenv("FACTORY_AGENT_SESSION", "1")
    assert _denied(_call(root, "Write", {"file_path": target}))
