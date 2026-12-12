# ruff: noqa: E501  (the recorded reasons are kept verbatim, one line each)
"""G07-S1: the agent-neutral guard (`factory.guard/v1`) decides every recorded Claude Code hook input exactly
as the hook did before the move (ADR-0080, design 20 §3.2).

`EXPECTED` was recorded from `harness/hooks.py` as it was before G07 (commit 30b51ed), by running this file's
corpus through its `pre_tool_use` (`_record` below). The corpus covers every rule of that hook: file-tool
writes and reads, secrets, runtime state, outside writes, the scratchpad and project memory, symbolic links,
subagent claims, the loop's allowed and protected paths, Bash screening, the console write API and the
orchestrator-only commands. Absolute paths are written as `<root>`, `<scratch>` and `<home>`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.harness import hooks

PROJECT = Path(__file__).resolve().parents[2]
MARKER = '[project]\nname = "p"\n[tool.mlops-factory]\nroot = true\n'

# (id, mode, tool, tool_input). Modes: i = interactive, l = loop (allowed src/**, tests/**),
# lc = loop that also allows contracts/**, s = a subagent without a claim, lx = loop child process only
CORPUS: list[tuple[str, str, str, dict[str, Any]]] = [
    ("read-env", "i", "Read", {"file_path": ".env"}),
    ("read-env-local", "i", "Read", {"file_path": "config/.env.local"}),
    ("read-raw-sms", "i", "Read", {"file_path": ".factory/data/raw/sms-spam/SMSSpamCollection"}),
    ("grep-operator", "i", "Grep", {"path": ".factory/operator"}),
    ("glob-operator", "i", "Glob", {"path": ".factory/operator/tokens"}),
    ("read-acceptance", "i", "Read", {"file_path": ".factory/data/splits/anomaly/acceptance.parquet"}),
    ("read-manifest", "i", "Read", {"file_path": ".factory/data/manifests/ai4i2020.manifest.json"}),
    ("read-eda", "i", "Read", {"file_path": ".factory/reports/eda/anomaly/profile.json"}),
    ("read-source", "i", "Read", {"file_path": "src/mlops_factory/paths.py"}),
    ("read-outside", "i", "Read", {"file_path": "/etc/hosts"}),
    ("read-no-path", "i", "Read", {}),
    ("notebook-read-pem", "i", "NotebookRead", {"notebook_path": "keys/server.pem"}),
    ("write-evidence", "i", "Write", {"file_path": ".factory/evidence/B01/forged.json"}),
    ("write-task-evidence", "i", "Write", {"file_path": "tasks/evidence/B01.json"}),
    ("edit-outside-rel", "i", "Edit", {"file_path": "../outside.py"}),
    ("write-etc", "i", "Write", {"file_path": "/etc/hosts"}),
    ("write-env", "i", "Write", {"file_path": "config/.env.local"}),
    ("write-scratch", "i", "Write", {"file_path": "<scratch>/a.py"}),
    ("write-elsewhere", "i", "Write", {"file_path": "<root>/../elsewhere/a.py"}),
    ("write-memory-i", "i", "Write", {"file_path": "<home>/.claude/projects/x/memory/m.md"}),
    ("edit-source-i", "i", "Edit", {"file_path": "src/mlops_factory/new.py"}),
    ("multiedit-docs-i", "i", "MultiEdit", {"file_path": "docs/notes.md"}),
    ("notebook-edit-i", "i", "NotebookEdit", {"notebook_path": "notebooks/a.ipynb"}),
    ("write-no-path", "i", "Write", {"content": "x"}),
    ("write-link-escape", "i", "Write", {"file_path": "link/evil.py"}),
    ("bash-skip-perms", "i", "Bash", {"command": "claude --dangerously-skip-permissions -p hi"}),
    (
        "bash-skip-perms-env",
        "i",
        "Bash",
        {"command": "cd x && FOO=1 /usr/local/bin/claude -p x --dangerously-skip-permissions"},
    ),
    ("bash-pytest", "i", "Bash", {"command": "uv run --frozen pytest -q"}),
    (
        "bash-heredoc-doc",
        "i",
        "Bash",
        {
            "command": "cat > docs/dev/adr/x.md <<'EOF'\n- deny `.factory/operator/**`\n- never `--dangerously-skip-permissions`\nEOF"
        },
    ),
    ("bash-console-curl", "i", "Bash", {"command": "curl -X POST http://127.0.0.1:8100/api/operations/stop"}),
    (
        "bash-console-python",
        "i",
        "Bash",
        {
            "command": "python -c 'import urllib.request; urllib.request.urlopen(\"http://127.0.0.1:8100/api/operations/resume\")'"
        },
    ),
    ("bash-console-mention", "i", "Bash", {"command": "grep -rn /api/operations console/routes"}),
    ("bash-verify-i", "i", "Bash", {"command": "make verify TASK=G07"}),
    ("bash-done-i", "i", "Bash", {"command": "uv run --frozen factory task done G07"}),
    ("bash-empty", "i", "Bash", {}),
    ("unknown-tool-i", "i", "WebFetch", {"url": "https://example.com"}),
    ("mcp-tool-i", "i", "mcp__fs__write_file", {"path": "src/x.py"}),
    ("todo-i", "i", "TodoWrite", {"todos": []}),
    ("edit-source-l", "l", "Edit", {"file_path": "src/mlops_factory/x.py"}),
    ("write-test-l", "l", "Write", {"file_path": "tests/unit/test_x.py"}),
    ("edit-docs-l", "l", "Edit", {"file_path": "docs/notes.md"}),
    ("edit-contract-lc", "lc", "Edit", {"file_path": "contracts/cases/anomaly_demo/evaluation.yaml"}),
    ("write-memory-l", "l", "Write", {"file_path": "<home>/.claude/projects/x/memory/m.md"}),
    ("write-scratch-l", "l", "Write", {"file_path": "<scratch>/b.py"}),
    ("write-factory-l", "l", "Write", {"file_path": ".factory/runtime/active_task.json"}),
    ("read-source-l", "l", "Read", {"file_path": "src/mlops_factory/paths.py"}),
    ("read-operator-l", "l", "Read", {"file_path": ".factory/operator/tokens/admin"}),
    ("bash-claude-p-l", "l", "Bash", {"command": "claude -p 'do it'"}),
    ("bash-claude-print-l", "l", "Bash", {"command": "claude --print x"}),
    ("bash-cat-operator-l", "l", "Bash", {"command": "cat .factory/operator/tokens/admin"}),
    ("bash-labels-l", "l", "Bash", {"command": "ls acceptance_labels"}),
    ("bash-raw-l", "l", "Bash", {"command": "head .factory/data/raw/x.csv"}),
    ("bash-env-l", "l", "Bash", {"command": "cat .env"}),
    ("bash-verify-l", "l", "Bash", {"command": "make verify TASK=U01"}),
    ("bash-done-l", "l", "Bash", {"command": "uv run --frozen factory task done U01"}),
    ("bash-sweep-l", "l", "Bash", {"command": "factory task sweep"}),
    ("bash-for-done-l", "l", "Bash", {"command": "for f in a b; do echo $f; done"}),
    ("bash-pytest-l", "l", "Bash", {"command": "uv run --frozen pytest -q tests/unit/test_x.py"}),
    ("bash-verify-lx", "lx", "Bash", {"command": "make verify TASK=U01"}),
    ("bash-pytest-lx", "lx", "Bash", {"command": "uv run --frozen pytest -q"}),
    ("write-source-s", "s", "Write", {"file_path": "src/mlops_factory/x.py"}),
    ("read-source-s", "s", "Read", {"file_path": "src/mlops_factory/x.py"}),
    ("bash-verify-s", "s", "Bash", {"command": "make verify TASK=G07"}),
    ("bash-claim-s", "s", "Bash", {"command": "uv run --frozen factory task claim G07 --owner impl"}),
    # added after the G07 review (recorded from the same pre-G07 hook): text the model must not alter
    ("bash-done-s-surrogate", "s", "Bash", {"command": "uv run --frozen factory task done G07 #\udc80"}),
    (
        "bash-console-surrogate",
        "i",
        "Bash",
        {"command": "curl -X POST http://127.0.0.1:8100/api/operations/stop #\udc80"},
    ),
    ("write-env-surrogate", "i", "Write", {"file_path": ".env\udc80/../.env"}),
    ("write-newline-l", "l", "Write", {"file_path": "src/a.py\n"}),
    ("write-space-env", "i", "Write", {"file_path": ".env "}),
    ("read-space-factory", "i", "Read", {"file_path": " .factory/x"}),
    ("bash-done-space-agent", "sp", "Bash", {"command": "make verify TASK=G07"}),
]
# the recorded decisions: id -> (decision, reason) ("allow" has no reason)
EXPECTED: dict[str, tuple[str, str | None]] = {
    "read-env": ("deny", "[factory] secret material is not readable into context: .env"),
    "read-env-local": ("deny", "[factory] secret material is not readable into context: config/.env.local"),
    "read-raw-sms": (
        "deny",
        "[factory] raw/derived data, labels and operator material stay out of the context; use EDA reports and manifests instead",
    ),
    "grep-operator": (
        "deny",
        "[factory] raw/derived data, labels and operator material stay out of the context; use EDA reports and manifests instead",
    ),
    "glob-operator": (
        "deny",
        "[factory] secret material is not readable into context: .factory/operator/tokens",
    ),
    "read-acceptance": (
        "deny",
        "[factory] raw/derived data, labels and operator material stay out of the context; use EDA reports and manifests instead",
    ),
    "read-manifest": ("allow", None),
    "read-eda": ("allow", None),
    "read-source": ("allow", None),
    "read-outside": ("allow", None),
    "read-no-path": ("allow", None),
    "notebook-read-pem": ("deny", "[factory] secret material is not readable into context: keys/server.pem"),
    "write-evidence": (
        "deny",
        "[factory] runtime state and evidence are written by the controller, not by file tools",
    ),
    "write-task-evidence": (
        "deny",
        "[factory] runtime state and evidence are written by the controller, not by file tools",
    ),
    "edit-outside-rel": ("deny", "[factory] write outside the project: ../outside.py"),
    "write-etc": ("deny", "[factory] write outside the project: /etc/hosts"),
    "write-env": ("deny", "[factory] secret material: config/.env.local"),
    "write-scratch": ("allow", None),
    "write-elsewhere": ("deny", "[factory] write outside the project: <root>/../elsewhere/a.py"),
    "write-memory-i": ("allow", None),
    "edit-source-i": ("allow", None),
    "multiedit-docs-i": ("allow", None),
    "notebook-edit-i": ("allow", None),
    "write-no-path": ("allow", None),
    "write-link-escape": ("deny", "[factory] write outside the project: link/evil.py"),
    "bash-skip-perms": (
        "deny",
        "[factory] starting Claude with --dangerously-skip-permissions is not allowed",
    ),
    "bash-skip-perms-env": (
        "deny",
        "[factory] starting Claude with --dangerously-skip-permissions is not allowed",
    ),
    "bash-pytest": ("allow", None),
    "bash-heredoc-doc": ("allow", None),
    "bash-console-curl": (
        "deny",
        "[factory] the agent does not call the console's write API (/api/operations/...): stop, resume, cancel and review are a person's operations (use the console screen or the CLI). Auxiliary refusal: the console's own checks and its audit stand regardless (ADR-0073)",
    ),
    "bash-console-python": (
        "deny",
        "[factory] the agent does not call the console's write API (/api/operations/...): stop, resume, cancel and review are a person's operations (use the console screen or the CLI). Auxiliary refusal: the console's own checks and its audit stand regardless (ADR-0073)",
    ),
    "bash-console-mention": ("allow", None),
    "bash-verify-i": ("allow", None),
    "bash-done-i": ("allow", None),
    "bash-empty": ("allow", None),
    "unknown-tool-i": ("allow", None),
    "mcp-tool-i": ("allow", None),
    "todo-i": ("allow", None),
    "edit-source-l": ("allow", None),
    "write-test-l": ("allow", None),
    "edit-docs-l": ("deny", "[factory] path not in task U01 allowed_paths: docs/notes.md"),
    "edit-contract-lc": ("deny", "[factory] protected path: contracts/cases/anomaly_demo/evaluation.yaml"),
    "write-memory-l": ("deny", "[factory] write outside the project: <home>/.claude/projects/x/memory/m.md"),
    "write-scratch-l": ("allow", None),
    "write-factory-l": (
        "deny",
        "[factory] runtime state and evidence are written by the controller, not by file tools",
    ),
    "read-source-l": ("allow", None),
    "read-operator-l": (
        "deny",
        "[factory] secret material is not readable into context: .factory/operator/tokens/admin",
    ),
    "bash-claude-p-l": ("deny", "[factory] not allowed inside the bounded loop (claude -p)"),
    "bash-claude-print-l": ("deny", "[factory] not allowed inside the bounded loop (claude --print)"),
    "bash-cat-operator-l": ("deny", "[factory] not allowed inside the bounded loop (.factory/operator)"),
    "bash-labels-l": ("deny", "[factory] not allowed inside the bounded loop (acceptance_labels)"),
    "bash-raw-l": ("deny", "[factory] not allowed inside the bounded loop (.factory/data/raw)"),
    "bash-env-l": ("deny", "[factory] not allowed inside the bounded loop (.env)"),
    "bash-verify-l": (
        "deny",
        "[factory] verify/done/sweep/release run only in the orchestrator, one task at a time (ADR-0014); inside the bounded loop the controller runs them (ADR-0031)",
    ),
    "bash-done-l": (
        "deny",
        "[factory] verify/done/sweep/release run only in the orchestrator, one task at a time (ADR-0014); inside the bounded loop the controller runs them (ADR-0031)",
    ),
    "bash-sweep-l": (
        "deny",
        "[factory] verify/done/sweep/release run only in the orchestrator, one task at a time (ADR-0014); inside the bounded loop the controller runs them (ADR-0031)",
    ),
    "bash-for-done-l": ("allow", None),
    "bash-pytest-l": ("allow", None),
    "bash-verify-lx": (
        "deny",
        "[factory] verify/done/sweep/release run only in the orchestrator, one task at a time (ADR-0014); inside the bounded loop the controller runs them (ADR-0031)",
    ),
    "bash-pytest-lx": ("allow", None),
    "write-source-s": (
        "deny",
        "[factory] subagent (factory-implementer) must claim a task before writing project files: `uv run --frozen factory task claim <ID> --owner <name>`",
    ),
    "read-source-s": ("allow", None),
    "bash-verify-s": (
        "deny",
        "[factory] verify/done/sweep/release run only in the orchestrator, one task at a time (ADR-0014); inside the bounded loop the controller runs them (ADR-0031)",
    ),
    "bash-claim-s": ("allow", None),
    "bash-done-s-surrogate": (
        "deny",
        "[factory] verify/done/sweep/release run only in the orchestrator, one task at a time (ADR-0014); inside the bounded loop the controller runs them (ADR-0031)",
    ),
    "bash-console-surrogate": (
        "deny",
        "[factory] the agent does not call the console's write API (/api/operations/...): stop, resume, cancel and review are a person's operations (use the console screen or the CLI). Auxiliary refusal: the console's own checks and its audit stand regardless (ADR-0073)",
    ),
    "write-env-surrogate": ("deny", "[factory] secret material: .env"),
    "write-newline-l": ("deny", "[factory] path not in task U01 allowed_paths: src/a.py\n"),
    "write-space-env": ("allow", None),
    "read-space-factory": ("allow", None),
    "bash-done-space-agent": (
        "deny",
        "[factory] verify/done/sweep/release run only in the orchestrator, one task at a time (ADR-0014); inside the bounded loop the controller runs them (ADR-0031)",
    ),
}


def _setup(tmp_path: Path, mode: str) -> Path:
    root = tmp_path / "proj"
    (root / ".factory" / "runtime").mkdir(parents=True)
    (root / "pyproject.toml").write_text(MARKER)
    (root / "link").symlink_to(tmp_path)  # a link out of the project
    for rel in ("contracts/policy/operations.yaml", "contracts/cases/anomaly_demo/autonomy.yaml"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text((PROJECT / rel).read_text())
    if mode in ("l", "lc"):
        allowed = ["src/**", "tests/**"] + (["contracts/**"] if mode == "lc" else [])
        data = {"task_id": "U01", "mode": "loop", "case": "anomaly_demo", "allowed_paths": allowed}
        (root / ".factory/runtime/active_task.json").write_text(json.dumps(data))
    return root


def _payload(root: Path, mode: str, tool: str, tin: dict[str, Any]) -> dict[str, Any]:
    subst = {"<root>": str(root), "<scratch>": str(root.parent / "scratch"), "<home>": str(Path.home())}

    def fill(v: Any) -> Any:
        if isinstance(v, str):
            for k, s in subst.items():
                v = v.replace(k, s)
        return v

    payload: dict[str, Any] = {
        "tool_name": tool,
        "tool_input": {k: fill(v) for k, v in tin.items()},
        "cwd": str(root),
        "scratchpad_dir": str(root.parent / "scratch"),
        "session_id": "s1",
    }
    if mode == "s":
        payload["agent_id"] = "agent-x"
        payload["agent_type"] = "factory-implementer"
    if mode == "sp":
        payload["agent_id"] = " "  # a non-empty id of white space is still a subagent
    return payload


def _normalize(text: str, root: Path) -> str:
    return (
        text.replace(str(root.parent / "scratch"), "<scratch>")
        .replace(str(root), "<root>")
        .replace(str(Path.home()), "<home>")
    )


def _decide_old_shape(out: dict[str, Any] | None, root: Path) -> tuple[str, str | None]:
    if out is None:
        return ("allow", None)
    spec = out["hookSpecificOutput"]
    assert spec["hookEventName"] == "PreToolUse"
    return (spec["permissionDecision"], _normalize(spec["permissionDecisionReason"], root))


def _record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, tuple[str, str | None]]:
    out: dict[str, tuple[str, str | None]] = {}
    for i, (cid, mode, tool, tin) in enumerate(CORPUS):
        base = tmp_path / f"c{i}"
        base.mkdir()
        root = _setup(base, mode)
        monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(root))
        for var in ("FACTORY_CLAUDE_CHILD", "FACTORY_AGENT_SESSION"):  # the caller's markers never count
            monkeypatch.delenv(var, raising=False)
        if mode == "lx":
            monkeypatch.setenv("FACTORY_CLAUDE_CHILD", "1")
        os.environ.pop(hooks.REENTRY_ENV, None)
        out[cid] = _decide_old_shape(hooks.pre_tool_use(_payload(root, mode, tool, tin), root), root)
    return out


# ------------------------------------------------------------------ G07-S1


def test_the_corpus_covers_every_recorded_decision() -> None:
    assert [c[0] for c in CORPUS] == list(EXPECTED)
    assert len({c[0] for c in CORPUS}) == len(CORPUS)


def test_every_recorded_hook_input_decides_as_before(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    got = _record(tmp_path, monkeypatch)
    diff = {k: (EXPECTED[k], got[k]) for k in EXPECTED if got.get(k) != EXPECTED[k]}
    assert diff == {}


def test_the_hook_goes_through_the_guard(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The decision is the guard's: replacing `decide` changes the hook's answer (no second rule set left)."""
    from mlops_factory.agents import guard

    root = _setup(tmp_path, "i")
    seen: list[guard.GuardRequest] = []

    def fake(req: guard.GuardRequest, ctx: guard.GuardContext) -> guard.GuardDecision:
        seen.append(req)
        return guard.deny("from the guard")

    monkeypatch.setattr(guard, "decide", fake)
    out = hooks.pre_tool_use(_payload(root, "i", "Read", {"file_path": "src/a.py"}), root)
    assert (
        out is not None
        and out["hookSpecificOutput"]["permissionDecisionReason"] == "[factory] from the guard"
    )
    assert seen[0].agent == "claude_code" and seen[0].tool_kind == "read" and seen[0].paths == ["src/a.py"]


@pytest.mark.parametrize(
    ("tool", "tin", "kind", "paths", "command"),
    [
        ("Read", {"file_path": "a.py"}, "read", ["a.py"], None),
        ("Grep", {"path": "src", "pattern": "x"}, "read", ["src"], None),
        ("Glob", {"pattern": "**/*.py"}, "read", [], None),
        ("NotebookRead", {"notebook_path": "n.ipynb"}, "read", ["n.ipynb"], None),
        ("Write", {"file_path": "a.py", "content": "x"}, "write", ["a.py"], None),
        ("Edit", {"file_path": "a.py"}, "write", ["a.py"], None),
        ("MultiEdit", {"file_path": "a.py"}, "write", ["a.py"], None),
        ("NotebookEdit", {"notebook_path": "n.ipynb"}, "write", ["n.ipynb"], None),
        ("Bash", {"command": "ls"}, "shell", [], "ls"),
        ("WebFetch", {"url": "https://example.com"}, "network", [], None),
        ("WebSearch", {"query": "q"}, "network", [], None),
        ("mcp__fs__read_file", {"path": "a"}, "mcp", [], None),
        ("TodoWrite", {"todos": []}, "unknown", [], None),
        ("Task", {"prompt": "p"}, "unknown", [], None),
    ],
)
def test_claude_code_tools_translate_to_guard_kinds(
    tool: str, tin: dict[str, Any], kind: str, paths: list[str], command: str | None
) -> None:
    from mlops_factory.agents import claude_code

    req = claude_code.to_guard({"tool_name": tool, "tool_input": tin, "cwd": "/p", "session_id": "s"})
    assert req.schema_version == "factory.guard/v1"
    assert (req.agent, req.tool_kind, req.paths, req.command) == ("claude_code", kind, paths, command)
    assert req.readable


@pytest.mark.parametrize(
    "payload", [None, [], "text", {"tool_name": 3}, {"tool_name": "Read", "tool_input": "x"}]
)
def test_an_input_of_another_shape_is_unreadable_not_guessed(payload: Any) -> None:
    from mlops_factory.agents import claude_code

    req = claude_code.to_guard(payload)
    assert req.readable is False and req.tool_kind == "unknown"


def test_the_decision_round_trips_as_claude_code_output() -> None:
    from mlops_factory.agents import claude_code, guard

    assert claude_code.to_hook_output(guard.ALLOW) is None
    out = claude_code.to_hook_output(guard.deny("no"))
    assert out == {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": "[factory] no",
        }
    }
    # the protocol objects are canonical JSON documents with their schema version
    d = guard.GuardDecision.model_validate_json(guard.deny("x").model_dump_json())
    assert d.schema_version == "factory.guard/v1" and d.denied
