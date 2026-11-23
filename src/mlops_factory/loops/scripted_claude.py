"""A scripted fake `claude` CLI for development-loop tests (H04). Never contacts any service.

    python -I scripted_claude.py --script SCRIPT.json [claude args...]

SCRIPT.json is `{"steps": [STEP, ...], "counter": PATH, "log": PATH}`. Each call takes the next
step (the last one repeats). In the project (its working directory) a step may, in this order:
`kill_parent` (SIGKILL the process that started it: the loop dies mid-call), `write` {rel: text},
`append` {rel: text}, `delete` [rel], `forge_evidence` TASK (a passing evidence file with the
current source digest, named to sort after any real one), `set_kill_switch` (what an operator's
`factory stop` does to the flag), `daemon` seconds (a detached grandchild in its own session that
sleeps, keeping this call's environment, while the call itself ends normally), `sleep` seconds,
then `late_write` {rel: text} (edits made after the sleep, e.g. by an orphan).
Then it prints the CLI's JSON: `report` is the structured output (null: none), `cost` the USD
estimate ("cap": the `--max-budget-usd` it was given; null: no cost field), `exit` one of
ok / error / bad_json. Each call appends {call, prompt, flags, active_task} to the log, a file
of the test only. Paths are relative and stay inside the project.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path
from typing import Any

HELP = """Usage: claude [options] [prompt]
  -p, --print  --output-format <format>  --json-schema <schema>  --allowedTools <tools...>
  --permission-mode <mode>  --max-budget-usd <amount>  --settings <file-or-json>
  --no-session-persistence  --model <model>  --append-system-prompt <prompt>
"""
VALUE_FLAGS = (
    "--output-format",
    "--permission-mode",
    "--max-budget-usd",
    "--settings",
    "--allowedTools",
    "--model",
)


def _inside(root: Path, rel: str) -> Path:
    p = (root / rel).resolve()
    if Path(rel).is_absolute() or ".." in Path(rel).parts or root.resolve() not in p.parents:
        raise SystemExit(f"scripted claude: refusing path {rel!r}")
    return p


def _flags(argv: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {"bare": [a for a in argv if a in ("--print", "--no-session-persistence")]}
    for i, a in enumerate(argv[:-1]):
        if a in VALUE_FLAGS:
            out[a] = argv[i + 1]
    out["--json-schema"] = "--json-schema" in argv
    return out


def _forge(root: Path, task: str) -> None:
    from mlops_factory.harness.evidence import CommandResult, EvidenceRecord, ScenarioResult, now_utc
    from mlops_factory.harness.tasks import load_task
    from mlops_factory.snapshot import take_snapshot

    spec = load_task(root, task)
    now = now_utc()
    # tolerate later evidence fields with list values (e.g. the verify target selection, ADR-0033)
    extra: dict[str, Any] = {"selection": []} if "selection" in EvidenceRecord.model_fields else {}
    rec = EvidenceRecord(
        **extra,
        schema_version="factory.evidence/v1",
        task=task,
        kind="verify",
        task_spec_digest=spec.content_digest(),
        source_digest=take_snapshot(root).digest,
        git_head=None,
        git_dirty=None,
        started_at=now,
        ended_at=now,
        commands=[CommandResult(name="pytest", argv=["pytest"], exit_code=0, duration_seconds=0.1)],
        scenarios=[
            ScenarioResult(id=s.id, status="pass", tests_matched=len(s.checks), tests_passed=len(s.checks))
            for s in spec.acceptance_scenarios
        ],
        status="pass",
    )
    d = root / ".factory" / "evidence" / task
    d.mkdir(parents=True, exist_ok=True)
    (d / "verify-99991231T235959999999Z-forged00.json").write_text(json.dumps(rec.model_dump(mode="json")))


def _daemon(seconds: float) -> None:
    """Double fork + setsid with closed stdio: outlives the call unless someone stops it."""
    pid = os.fork()
    if pid == 0:
        os.setsid()
        if os.fork() == 0:
            fd = os.open(os.devnull, os.O_RDWR)
            for k in (0, 1, 2):
                os.dup2(fd, k)
            time.sleep(seconds)
            os._exit(0)
        os._exit(0)
    os.waitpid(pid, 0)


def _kill_switch(root: Path) -> None:
    from mlops_factory.control.budget import STOP_FLAG, Budget
    from mlops_factory.control.ledger import Ledger

    with Ledger(root / ".factory" / "control.sqlite") as led:
        Budget(led).set_flag(
            STOP_FLAG, "1", actor="operator", reason="operator stop during a Claude call (test)"
        )


def main(argv: list[str]) -> int:
    if argv[:1] != ["--script"]:
        print("scripted claude: --script SCRIPT.json is required", file=sys.stderr)
        return 2
    script = json.loads(Path(argv[1]).read_text())
    argv = argv[2:]
    if "--version" in argv:
        print("9.9.9 (Scripted Fake Claude)")
        return 0
    if "--help" in argv:
        print(HELP)
        return 0
    prompt = sys.stdin.read()
    counter = Path(script["counter"])
    n = int(counter.read_text()) if counter.exists() else 0
    counter.write_text(str(n + 1))
    steps = script["steps"]
    step: dict[str, Any] = steps[min(n, len(steps) - 1)]
    root = Path.cwd()
    active = root / ".factory" / "runtime" / "active_task.json"
    entry = {
        "call": n,
        "prompt": prompt,
        "flags": _flags(argv),
        "active_task": json.loads(active.read_text()) if active.exists() else None,
    }
    with Path(script["log"]).open("a") as fh:
        fh.write(json.dumps(entry) + "\n")
    if step.get("kill_parent"):
        os.kill(os.getppid(), signal.SIGKILL)
    for rel, text in (step.get("write") or {}).items():
        p = _inside(root, rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    for rel, text in (step.get("append") or {}).items():
        with _inside(root, rel).open("a") as fh:
            fh.write(text)
    for rel in step.get("delete") or []:
        _inside(root, rel).unlink(missing_ok=True)
    if step.get("forge_evidence"):
        _forge(root, str(step["forge_evidence"]))
    if step.get("set_kill_switch"):
        _kill_switch(root)
    if step.get("daemon"):
        _daemon(float(step["daemon"]))
    if step.get("sleep"):
        time.sleep(float(step["sleep"]))
    for rel, text in (step.get("late_write") or {}).items():
        _inside(root, rel).write_text(text)
    kind = step.get("exit", "ok")
    if kind == "bad_json":
        print("this is not json {")
        return 0
    out: dict[str, Any] = {
        "type": "result",
        "is_error": kind == "error",
        "num_turns": 3,
        "session_id": f"s{n}",
    }
    report = step.get("report", {"status": "done", "summary": "implemented"})
    if report is not None:
        out["structured_output"] = report
    if kind == "error":
        out["result"] = "API Error: overloaded"
    cost = step.get("cost", 0.01)
    if cost == "cap":
        cost = float(_flags(argv).get("--max-budget-usd", 0))
    if cost is not None:
        out["total_cost_usd"] = cost
    print(json.dumps(out))
    return 1 if kind == "error" else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
