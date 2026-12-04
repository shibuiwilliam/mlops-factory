"""G14-S1: a loop with another agent runs to the end with a fake CLI, and its record names the agent and the
version; the existing `claude` setting and records written before G14 still read (ADR-0080, ADR-0082).

The fake Codex replays the event shapes of the one real run, writes the task's file into the throwaway tree it
is started in (`-C`), and runs inside the real OS boundary (G10). Its hook canary record is planted for the
fixture project: the adapter claims `hook_guard` only with it (G12).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from mlops_factory.agents import codex
from mlops_factory.harness.tasks import load_task
from mlops_factory.loops.dev import AGENT_NAMES, LoopConfig, run_loop
from mlops_factory.testing.kits import loops as tk

REPO = Path(__file__).resolve().parents[2]
FAKE = r"""
import json, os, sys
args = sys.argv[2:]
if args[:1] == ["--version"]:
    print("codex-cli 0.172.0"); sys.exit(0)
if args[:2] == ["exec", "--help"]:
    print("--json --output-schema --sandbox --ephemeral -C -m"); sys.exit(0)
sys.stdin.read()
cwd = args[args.index("-C") + 1] if "-C" in args else os.getcwd()
os.makedirs(os.path.join(cwd, "src/impl"), exist_ok=True)
open(os.path.join(cwd, "src/impl/core.py"), "w").write(open(sys.argv[1]).read())
with open(os.path.join(os.path.dirname(sys.argv[1]), "calls.jsonl"), "a") as fh:
    fh.write(json.dumps({"argv": args, "cwd": cwd}) + "\n")
answer = {"status": "done", "summary": "implemented", "changed_paths": ["src/impl/core.py"]}
for ev in (
    {"type": "thread.started", "thread_id": "t-1"},
    {"type": "turn.started"},
    {"type": "item.completed", "item": {"id": "i1", "type": "file_change",
     "changes": [{"path": cwd + "/src/impl/core.py", "kind": "add"}], "status": "completed"}},
    {"type": "item.completed", "item": {"id": "i2", "type": "agent_message", "text": json.dumps(answer)}},
    {"type": "turn.completed", "usage": {"input_tokens": 900, "cached_input_tokens": 100,
     "cache_write_input_tokens": 0, "output_tokens": 50, "reasoning_output_tokens": 0}},
):
    print(json.dumps(ev))
"""


def _fake_codex(tmp: Path) -> str:
    d = tmp / "fake-codex"
    d.mkdir()
    (d / "core.txt").write_text(tk.core())
    (d / "fake.py").write_text(FAKE)
    shim = d / "codex"
    shim.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{d / "fake.py"}" "{d / "core.txt"}" "$@"\n')
    shim.chmod(0o755)
    return str(shim)


def _project(tmp: Path, *, canary: bool = True) -> Path:
    root = tk.make_project(tmp, tk.task_spec())
    for rel in codex.HOOK_FILES:
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text((REPO / rel).read_text())
    if canary:
        rec = {"version": "codex-cli 0.172.0", "refused": True, "hook_digest": codex.hook_digest(root)}
        (root / codex.HOOK_RECORD).parent.mkdir(parents=True, exist_ok=True)
        (root / codex.HOOK_RECORD).write_text(json.dumps(rec))
    return root


def _events(root: Path, loop_id: str | None, kind: str) -> list[dict[str, object]]:
    return [e for e in tk.events(root, loop_id) if e["kind"] == kind]


def _cfg(shim: str, **kw: object) -> LoopConfig:
    base: dict[str, object] = {
        "agent": "codex",
        "agent_cli": shim,
        "isolation": "worktree",
        "agent_state": (Path(shim).parent,),
        "poll_seconds": 0.1,
        "kill_grace_seconds": 2.0,
    }
    return LoopConfig(**{**base, **kw})  # type: ignore[arg-type]


def test_a_codex_loop_runs_to_done_and_records_the_agent(tmp_path: Path) -> None:
    root = _project(tmp_path)
    shim = _fake_codex(tmp_path)
    res = run_loop(root, "T01", _cfg(shim))
    assert (res.state, res.reason) == ("done", None), res
    assert load_task(root, "T01").status == "done"
    assert (root / "src/impl/core.py").read_text() == tk.core()
    started = _events(root, res.loop_id, "claude_started")
    results = _events(root, res.loop_id, "claude_result")
    assert started[0]["detail"]["agent"] == "codex"  # type: ignore[index]
    detail = results[0]["detail"]
    assert (detail["agent"], detail["agent_version"]) == ("codex", "codex-cli 0.172.0")  # type: ignore[index]
    # Codex reports no cost: the call is charged its hold and marked unknown (W03, G09)
    assert detail["cost_unknown"] is True  # type: ignore[index]
    # it ran in the throwaway tree, through the boundary, with the factory's markers for its shells
    call = json.loads((Path(shim).parent / "calls.jsonl").read_text().splitlines()[0])
    assert root.resolve() not in Path(call["cwd"]).resolve().parents
    assert any("FACTORY_AGENT_SESSION" in a for a in call["argv"])


def test_without_isolation_another_agent_is_refused(tmp_path: Path) -> None:
    root = _project(tmp_path)
    shim = _fake_codex(tmp_path)
    res = run_loop(root, "T01", _cfg(shim, isolation="none"))
    assert (res.state, res.reason) == ("refused", "agent_needs_isolation"), res


def test_without_a_hook_canary_codex_is_refused_with_the_reason(tmp_path: Path) -> None:
    root = _project(tmp_path, canary=False)
    shim = _fake_codex(tmp_path)
    res = run_loop(root, "T01", _cfg(shim))
    assert (res.state, res.reason) == ("refused", "agent_refused"), res
    assert "hook_guard" in json.dumps(res.model_dump(mode="json"))
    assert not (Path(shim).parent / "calls.jsonl").exists()  # nothing started


def test_the_claude_setting_is_unchanged_and_records_name_claude_code(tmp_path: Path) -> None:
    root = tk.make_project(tmp_path, tk.task_spec())
    shim = tk.fake_claude(tmp_path, [{"write": {"src/impl/core.py": tk.core()}, "cost": 0.02}])
    res = run_loop(root, "T01", tk.config(shim))
    assert res.state == "done"
    detail = _events(root, res.loop_id, "claude_result")[0]["detail"]
    assert detail["agent"] == AGENT_NAMES["claude"] == "claude_code"  # type: ignore[index]
    assert detail["agent_version"]  # type: ignore[index]


def test_a_record_written_before_g14_still_reads(tmp_path: Path) -> None:
    """Old events have no agent: the loop's status and its report still read them (as Claude Code)."""
    from mlops_factory.loops import store
    from mlops_factory.loops.dev import status

    root = tk.make_project(tmp_path, tk.task_spec())
    shim = tk.fake_claude(tmp_path, [{"write": {"src/impl/core.py": tk.core()}, "cost": 0.02}])
    res = run_loop(root, "T01", tk.config(shim))
    import sqlite3

    db = root / ".factory" / "control.sqlite"
    con = sqlite3.connect(db)
    # the ledger is append-only; this test's own copy drops the guard to write the old shape back
    for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='events'"):
        con.execute(f'DROP TRIGGER "{name}"')
    rows = con.execute(
        "SELECT rowid, detail_json FROM events WHERE kind IN ('claude_result','claude_started')"
    ).fetchall()
    for rowid, detail in rows:
        d = json.loads(detail)
        d.pop("agent", None)
        d.pop("agent_version", None)
        con.execute("UPDATE events SET detail_json=? WHERE rowid=?", (json.dumps(d), rowid))
    con.commit()
    con.close()
    again = status(root, "T01")
    assert again is not None and again.state == res.state == "done"
    assert store is not None


@pytest.mark.parametrize("agent", ["codex", "opencode"])
def test_another_agent_cannot_be_the_proposer(agent: str) -> None:
    import typer

    from mlops_factory.loops.experiment.cli import proposer_refusal

    why = proposer_refusal(agent)
    assert "tier T1" in why and "cost_cap" in why and "no_tools" in why
    assert isinstance(typer.BadParameter(why), Exception)
