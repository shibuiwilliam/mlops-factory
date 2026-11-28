"""Task verification, completion and status (H01).

`verify(task)` runs the task's declared commands (argv only, never a shell),
maps pytest outcomes onto acceptance scenarios and writes an evidence record.
A feature task runs only the tests relevant to it (`select_targets`, ADR-0033); the whole offline
suite is a regression task of its own, run at a milestone boundary.
`complete(task)` marks a task done only when the latest evidence passes, was
produced from the current source snapshot and all dependencies are done.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from mlops_factory.canonical import digest_file
from mlops_factory.contracts.registry import DocumentError, load_document
from mlops_factory.contracts.tasks import TaskSpec, VerifyCommand
from mlops_factory.harness.evidence import (
    CommandResult,
    EvidenceRecord,
    Selection,
    judge,
    latest_evidence,
    map_scenarios,
    now_utc,
    write_evidence,
)
from mlops_factory.layout import PLAN_DIR, STATUS_DOC
from mlops_factory.obs.log import tail_text
from mlops_factory.paths import FactoryPaths
from mlops_factory.snapshot import take_snapshot

TASK_HEADING = re.compile(r"^## ([A-Z][0-9]{2}): (.+)$", re.M)
CHILD_ENV_ALLOW = ("PATH", "HOME", "TMPDIR", "LANG", "LC_ALL", "TERM", "UV_CACHE_DIR", "HF_HUB_OFFLINE")


# the generated status page links the evidence summaries relative to its own place (ADR-0066)
EVIDENCE_LINK_DIR = os.path.relpath("tasks/evidence", os.path.dirname(STATUS_DOC))


class TaskError(RuntimeError):
    pass


def task_path(root: Path, task_id: str) -> Path:
    return root / "tasks" / f"{task_id}.yaml"


def load_task(root: Path, task_id: str) -> TaskSpec:
    path = task_path(root, task_id)
    if not path.exists():
        raise TaskError(f"task {task_id} has no definition at tasks/{task_id}.yaml")
    try:
        doc = load_document(path, expect=TaskSpec)
    except DocumentError as exc:
        raise TaskError(str(exc)) from exc
    assert isinstance(doc, TaskSpec)
    return doc


def all_tasks(root: Path) -> dict[str, TaskSpec]:
    out = {}
    for p in sorted((root / "tasks").glob("*.yaml")):
        t = load_task(root, p.stem)
        out[t.id] = t
    gated = sorted(
        f"{t.id} -> {d}"
        for t in out.values()
        if t.kind == "feature"
        for d in t.depends_on
        if d in out and out[d].kind == "regression"
    )
    if gated:
        raise TaskError(f"feature tasks must not depend on regression tasks (ADR-0033): {', '.join(gated)}")
    return out


# ------------------------------------------------------------- test selection (ADR-0033)


def _is_target(arg: str) -> bool:
    return arg == "tests" or arg.startswith("tests/")


def own_test_patterns(spec: TaskSpec) -> list[str]:
    """allowed_paths that name the task's own test files. A broad glob (`tests/**`, used by the
    first tasks) owns nothing: those tasks name their tests in the scenario checks."""
    return [p for p in spec.allowed_paths if p.startswith("tests/") and "**" not in p]


def _owned(path: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatchcase(path, p) for p in patterns)


def select_targets(root: Path, spec: TaskSpec, name: str, args: list[str]) -> tuple[list[str], Selection]:
    """Narrow one pytest command of a feature task to the tests relevant to the task.

    Kept: node ids (`file::test`), the task's own test files, and whole-file scenario checks. Any
    other file or directory is replaced by the task's scenario checks inside it (and, for a
    directory, its own files there), or dropped when nothing in it is relevant."""
    checks = list(dict.fromkeys(c for s in spec.acceptance_scenarios for c in s.checks))
    own = own_test_patterns(spec)
    opts = [a for a in args if not _is_target(a)]
    requested = [a for a in args if _is_target(a)]
    run: list[str] = []
    narrowed: list[str] = []
    dropped: list[str] = []
    for t in requested:
        if (
            "::" in t
            or (t in checks and not (root / t).is_dir())
            or (_owned(t, own) and (root / t).is_file())
        ):
            run.append(t)
            continue
        if (root / t).is_dir():
            base = t.rstrip("/") + "/"
            inside = [c for c in checks if c.startswith(base)]
            inside += sorted(
                str(f.relative_to(root))
                for pat in own
                if pat.startswith(base)
                for f in root.glob(pat)
                if f.is_file()
            )
        else:
            inside = [c for c in checks if c.split("::", 1)[0] == t]
        if inside:
            run.extend(inside)
            narrowed.append(t)
        else:
            dropped.append(t)
    run = list(dict.fromkeys(run))
    whole = {t for t in run if "::" not in t}
    run = [t for t in run if "::" not in t or t.split("::", 1)[0] not in whole]  # no test runs twice
    sel = Selection(command=name, requested=requested, run=run, narrowed=narrowed, dropped=dropped)
    return [*opts, *run], sel


def planned_tasks(root: Path) -> list[tuple[str, str, str]]:
    """(id, title, milestone file) parsed from docs/dev/plan/m*.md headings."""
    rows = []
    # numeric order (m2 before m10); the pattern also matches the two-digit milestones (M10 and later)
    plans = [p for p in (root / PLAN_DIR).glob("m[0-9]*.md") if re.fullmatch(r"m[0-9]+\.md", p.name)]
    for md in sorted(plans, key=lambda p: int(p.stem[1:])):
        for m in TASK_HEADING.finditer(md.read_text(encoding="utf-8")):
            rows.append((m.group(1), m.group(2).strip(), md.name))
    return rows


def child_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: os.environ[k] for k in CHILD_ENV_ALLOW if k in os.environ}
    env.update(
        {
            "PYTHONHASHSEED": "0",
            "MLFLOW_DISABLE_AGENT_HINT": "1",
            "FACTORY_NO_NETWORK": "1",
            "PYTHONDONTWRITEBYTECODE": "0",
        }
    )
    env.update(extra or {})
    return env


def _argv(cmd: VerifyCommand, report: Path | None) -> list[str]:
    py = sys.executable
    if cmd.kind == "pytest":
        argv = [
            py,
            "-m",
            "pytest",
            "-q",
            "-p",
            "mlops_factory.harness.pytest_report",
            "-m",
            # the explicit-only markers a task selects (only `isolated`), else the offline default
            " or ".join(cmd.explicit_markers) or "not network and not real_claude and not isolated",
            *cmd.args,
        ]
        if report is not None:
            argv.append(f"--factory-report={report}")
        return argv
    if cmd.kind == "ruff":
        exe = shutil.which("ruff", path=str(Path(py).parent)) or "ruff"
        return [exe, *cmd.args]
    if cmd.kind == "mypy":
        return [py, "-m", "mypy", *cmd.args]
    return [py, "-m", "mlops_factory.cli.main", *cmd.args]


def _protected(root: Path, spec: TaskSpec) -> list[str]:
    bad = []
    for rel, expected in spec.protected_digests.items():
        p = root / rel
        if not p.is_file() or digest_file(p) != expected:
            bad.append(rel)
    return bad


@dataclass
class VerifyOutcome:
    record: EvidenceRecord
    path: Path


BYTECODE_ROOTS = ("src", "tests", "scripts")


def purge_project_bytecode(root: Path) -> int:
    """Remove the project's own `__pycache__` directories (caches excluded from the source snapshot).

    A planted `.pyc` whose header matches a source file's mtime and size runs instead of that
    source, unseen by the snapshot (H04 review 2). Verify recompiles the project's modules from
    source instead; third-party caches under `.venv` are untouched."""
    removed = 0
    for top in BYTECODE_ROOTS:
        base = root / top
        if not base.is_dir():
            continue
        for d in sorted(base.rglob("__pycache__"), key=lambda x: len(x.parts), reverse=True):
            if d.is_dir() and not d.is_symlink():
                shutil.rmtree(d, ignore_errors=True)
                removed += 1
    return removed


DEFAULT_VERIFY_TIMEOUT: float = 1800.0
REGRESSION_VERIFY_TIMEOUT: float = 3600.0


def verify_timeout_for(kind: str) -> float:
    """The shared verify deadline (seconds) of a task kind: a regression task runs the whole suite and
    the repo-wide check, which together do not fit the feature-task deadline (ADR-0075)."""
    return REGRESSION_VERIFY_TIMEOUT if kind == "regression" else DEFAULT_VERIFY_TIMEOUT


def _seconds_text(seconds: float) -> str:
    """`3600` for 3600.0 and `2.5` for 2.5: the deadline as the notes and evidence state it."""
    return str(int(seconds)) if float(seconds).is_integer() else str(seconds)


def verify(root: Path, task_id: str, *, timeout: float | None = None) -> VerifyOutcome:
    """Run the task's verify commands under one deadline of `timeout` seconds for all of them.

    Without `timeout` the deadline follows the task kind (`verify_timeout_for`); an explicit value
    always wins."""
    spec = load_task(root, task_id)
    timeout = verify_timeout_for(spec.kind) if timeout is None else timeout
    limit = _seconds_text(timeout)
    paths = FactoryPaths(root)
    ev_dir = paths.evidence / task_id
    log_dir = ev_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    purge_project_bytecode(root)
    snap = take_snapshot(root)
    started = now_utc()
    tasks = all_tasks(root)
    deps = {d: (tasks[d].status if d in tasks else "undefined") for d in spec.depends_on}
    commands: list[CommandResult] = []
    outcomes: dict[str, str] = {}
    selection: list[Selection] = []
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    t_all = time.perf_counter()
    deadline = time.monotonic() + timeout
    # one prefix per verify run, unique even for two runs in the same second (H01-R3: a second run
    # within the same second overwrote the first run's logs, so its evidence pointed at another output)
    log_prefix = f"{started.strftime('%Y%m%dT%H%M%S%f')}-{uuid.uuid4().hex[:8]}"
    with tempfile.TemporaryDirectory() as tmp:
        for i, cmd in enumerate(spec.verify_commands):
            if cmd.kind == "pytest" and spec.kind == "feature":
                args, sel = select_targets(root, spec, cmd.name, list(cmd.args))
                selection.append(sel)
                if not sel.run:
                    continue  # nothing relevant: pytest without targets would run the whole suite
                cmd = cmd.model_copy(update={"args": args})
            report = Path(tmp, f"report-{i}.json") if cmd.kind == "pytest" else None
            argv = _argv(cmd, report)
            slug = re.sub(r"[^a-z0-9]+", "-", cmd.name.lower())
            log = log_dir / f"{log_prefix}-{i}-{slug}.log"
            t0 = time.perf_counter()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                code, out = 124, f"not started: the verify deadline of {limit}s was reached"
            else:
                try:
                    proc = subprocess.run(
                        argv, cwd=root, env=child_env(), capture_output=True, text=True, timeout=remaining
                    )
                    code, out = proc.returncode, proc.stdout + proc.stderr
                except subprocess.TimeoutExpired as exc:
                    partial = (
                        exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else exc.stdout
                    )
                    note = f"timeout: the verify deadline of {limit}s was reached"
                    # the note goes last: the evidence keeps only the tail of a long partial output
                    code, out = 124, f"{partial}\n{note}" if partial else note
            with log.open("x", encoding="utf-8") as fh:  # never overwrite another run's log
                fh.write(out)
            commands.append(
                CommandResult(
                    name=cmd.name,
                    argv=[a if not a.startswith(str(root)) else os.path.relpath(a, root) for a in argv],
                    exit_code=code,
                    duration_seconds=round(time.perf_counter() - t0, 3),
                    log_ref=str(log.relative_to(root)),
                    output_tail=tail_text(out, 1500),
                )
            )
            if report is not None and report.exists():
                outcomes.update(json.loads(report.read_text())["tests"])
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    if not commands:
        raise TaskError(f"{task_id}: no verify command has a test relevant to the task: {selection}")
    scenarios = map_scenarios({s.id: s.checks for s in spec.acceptance_scenarios}, outcomes)
    protected = _protected(root, spec)
    status, reasons = judge(commands, scenarios, require_scenarios=True, protected_mismatch=protected)
    after_snap = take_snapshot(root)
    if after_snap.digest != snap.digest:
        # a process swapped sources while the commands ran, or a command rewrote tracked files
        status = "fail"
        reasons = [
            *reasons,
            f"source changed during verification ({snap.digest[:19]} -> {after_snap.digest[:19]})",
        ]
    record = EvidenceRecord(
        schema_version="factory.evidence/v1",
        task=task_id,
        kind="verify",
        task_spec_digest=spec.content_digest(),
        source_digest=snap.digest,
        code_digest=snap.code_digest,
        git_head=snap.git_head,
        git_dirty=snap.git_dirty,
        started_at=started,
        ended_at=now_utc(),
        commands=commands,
        scenarios=scenarios,
        dependencies=deps,
        protected_mismatch=protected,
        selection=selection,
        resources={
            "wall_seconds": round(time.perf_counter() - t_all, 3),
            "cpu_seconds": round(after.ru_utime - before.ru_utime + after.ru_stime - before.ru_stime, 3),
            "tests": float(len(outcomes)),
        },
        status=status,
        reasons=reasons,  # type: ignore[arg-type]
    )
    return VerifyOutcome(record, write_evidence(record, ev_dir))


def complete(root: Path, task_id: str) -> Path:
    """Mark a task done from its latest passing evidence. Raises TaskError otherwise."""
    spec = load_task(root, task_id)
    found = latest_evidence(FactoryPaths(root).evidence / task_id)
    if found is None:
        raise TaskError(f"{task_id}: no verify evidence; run `make verify TASK={task_id}`")
    ev_path, ev = found
    if ev.task != task_id:
        raise TaskError(f"{task_id}: evidence belongs to {ev.task}")
    recomputed, why = judge(
        ev.commands, ev.scenarios, require_scenarios=True, protected_mismatch=ev.protected_mismatch
    )
    if recomputed != "pass":
        raise TaskError(f"{task_id}: evidence contents do not pass: {'; '.join(why)[:300]}")
    if ev.status != "pass":
        raise TaskError(f"{task_id}: latest evidence is {ev.status}: {'; '.join(ev.reasons)[:500]}")
    if not ev.scenarios or any(s.status != "pass" or s.tests_matched == 0 for s in ev.scenarios):
        raise TaskError(f"{task_id}: evidence has no passing scenarios")
    if ev.task_spec_digest != spec.content_digest():
        raise TaskError(f"{task_id}: task definition changed after verification; re-run verify")
    current = take_snapshot(root).digest
    if ev.source_digest != current:
        raise TaskError(
            f"{task_id}: source changed after verification ({ev.source_digest[:19]} != "
            f"{current[:19]}); re-run verify"
        )
    tasks = all_tasks(root)
    undone = [
        d
        for d in spec.depends_on
        if d not in tasks or tasks[d].status != "done" or not _dependency_evidence_ok(root, d)
    ]
    if undone:
        raise TaskError(f"{task_id}: dependencies not done: {undone}")
    summary = root / "tasks" / "evidence" / f"{task_id}.json"
    summary.parent.mkdir(parents=True, exist_ok=True)
    data = ev.model_dump(mode="json")
    for c in data["commands"]:
        c.pop("output_tail", None)  # keep the committed summary small; logs stay in .factory
    data["local_evidence_ref"] = str(ev_path.relative_to(root))
    summary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    _set_status(root, task_id, "done", [str(summary.relative_to(root))])
    # a finished task holds no paths any more: its claim would refuse the next batch's claims
    # (M3: stale claims of done tasks blocked E02; ADR-0014 practice log 17)
    from mlops_factory.harness.parallel import release

    release(root, task_id)
    return summary


def _dependency_evidence_ok(root: Path, dep: str) -> bool:
    """A dependency counts as done only with a passing evidence summary for that task."""
    p = root / "tasks" / "evidence" / f"{dep}.json"
    try:
        data = json.loads(p.read_text())
    except (OSError, ValueError):
        return False
    return bool(data.get("task") == dep and data.get("status") == "pass")


def _set_status(root: Path, task_id: str, status: str, evidence_refs: list[str]) -> None:
    path = task_path(root, task_id)
    text = path.read_text(encoding="utf-8")
    header = "".join(line for line in text.splitlines(keepends=True) if line.startswith("#"))
    data = yaml.safe_load(text)
    data["status"] = status
    data["evidence_refs"] = evidence_refs
    new = header + yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=110)
    load_task_text = yaml.safe_load(new)
    TaskSpec.model_validate(load_task_text)  # never write an invalid task file
    path.write_text(new, encoding="utf-8")


def set_in_progress(root: Path, task_id: str) -> None:
    spec = load_task(root, task_id)
    if spec.status != "done":
        _set_status(root, task_id, "in_progress", list(spec.evidence_refs))


def status_markdown(root: Path) -> str:
    defined = all_tasks(root)
    lines = [
        "# タスク状態（生成物）",
        "",
        "> `uv run factory task status --write`が`tasks/*.yaml`から生成する。手で編集しない。"
        "状態の正本は`tasks/<ID>.yaml`、完了証拠は`tasks/evidence/<ID>.json`。",
        "",
        "| ID | タスク | 計画 | 状態 | 依存 | 証拠 |",
        "|---|---|---|---|---|---|",
    ]
    for tid, title, md in planned_tasks(root):
        t = defined.get(tid)
        status = t.status if t else "todo（未定義）"
        deps = "、".join(t.depends_on) if t else ""
        ev = f"[{tid}]({EVIDENCE_LINK_DIR}/{tid}.json)" if t and t.status == "done" else ""
        lines.append(f"| {tid} | {title} | [{md}]({md}) | {status} | {deps} | {ev} |")
    counts: dict[str, int] = {}
    for tid, _title, _md in planned_tasks(root):
        s = defined[tid].status if tid in defined else "todo"
        counts[s] = counts.get(s, 0) + 1
    lines += ["", "集計：" + "、".join(f"{k} {v}" for k, v in sorted(counts.items())), ""]
    return "\n".join(lines)


def topological(tasks: dict[str, TaskSpec], ids: list[str]) -> list[str]:
    """Order `ids` so every dependency inside the set comes first."""
    wanted, out, seen = set(ids), [], set()

    def visit(t: str) -> None:
        if t in seen or t not in wanted:
            return
        seen.add(t)
        for d in tasks[t].depends_on:
            visit(d)
        out.append(t)

    for t in sorted(ids):
        visit(t)
    return out


def sweep(root: Path, ids: list[str], log: Any = print) -> list[tuple[str, str]]:
    """Re-verify and complete tasks one at a time in dependency order; stop at the first failure.

    Run only when no one else is editing the project (ADR-0014): every `done`
    requires the evidence to come from the current source snapshot."""
    tasks = all_tasks(root)
    results: list[tuple[str, str]] = []
    for tid in topological(tasks, ids):
        out = verify(root, tid)
        if out.record.status != "pass":
            results.append((tid, "fail: " + "; ".join(out.record.reasons)[:300]))
            log(f"{tid}: FAIL {results[-1][1]}")
            break
        try:
            complete(root, tid)
        except TaskError as exc:
            results.append((tid, f"refused: {exc}"))
            log(f"{tid}: REFUSED {exc}")
            break
        results.append((tid, "done"))
        log(f"{tid}: done ({out.record.resources.get('wall_seconds')}s)")
    return results
