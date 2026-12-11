"""Task verification, completion and status (H01).

`verify(task)` runs the task's declared commands (argv only, never a shell),
maps pytest outcomes onto acceptance scenarios and writes an evidence record.
A feature task runs only the tests relevant to it (`select_targets`, ADR-0033); the whole offline
suite is a regression task of its own, run at a milestone boundary.
A few failed tests are run once more, serially, and both commands are recorded (`harness.rerun`, H20).
`complete(task)` marks a task done only when the latest evidence passes, was
produced from the current source snapshot and all dependencies are done.
`complete(task, at=rev)` (H19, ADR-0089 decision 2) takes instead the latest evidence a verification lane
(`harness.lanes`) brought back for that commit: the commit must be in HEAD's history, every dependency must
have been done at it, no lane may have failed on a later commit since, and, for a feature task, the paths
the task may change (shared files too) must still be as the commit has them.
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
from collections.abc import Generator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from mlops_factory.canonical import digest_file, digest_json
from mlops_factory.contracts.registry import DocumentError, load_document
from mlops_factory.contracts.tasks import OFFLINE_MARKER_EXPR, TaskSpec, VerifyCommand
from mlops_factory.harness import rerun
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
from mlops_factory.pathrules import fold, match_any, normalize_rel
from mlops_factory.paths import FactoryPaths
from mlops_factory.snapshot import (
    Snapshot,
    _worktree_differs,  # one definition of "this file is not what git recorded"
    git_lines,
    git_toplevel,
    take_snapshot,
    unsafe_git_config,
)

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
    rows: list[tuple[str, str, str]] = []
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


# Exit code recorded when a check's program cannot be started (not installed, not executable): a failure
# of that check, never an exception out of the loop or the gate (I11 review).
NOT_STARTED_EXIT = 127


@contextmanager
def ty_env(extra: dict[str, str] | None = None) -> Generator[dict[str, str]]:
    """The environment of every ty run: `child_env` without any user- or system-level configuration.

    ty 1.0.0 merges a user configuration (`$XDG_CONFIG_HOME/ty/ty.toml`, default `~/.config/ty/ty.toml`)
    into the project's, and in project mode it honours the global and system git ignore files
    (`~/.gitconfig` core.excludesFile, `~/.config/git/ignore`, `GIT_CONFIG_GLOBAL`, `GIT_CONFIG_SYSTEM`).
    A user's `[rules] all = "ignore"` or an ignored `*.py` there made `ty check` pass a real type error
    (I11 review, reproduced). So HOME and XDG_CONFIG_HOME are a fresh empty directory, the git
    configurations are empty, and no `TY_*` variable (TY_CONFIG_FILE selects another configuration) is
    passed. Probed on macOS: ty does not read `~/Library/Application Support/ty`."""
    with tempfile.TemporaryDirectory(prefix="factory-ty-home-") as empty:
        env = {k: v for k, v in child_env(extra).items() if not k.startswith("TY_")}
        env.update(
            {
                "HOME": empty,
                "XDG_CONFIG_HOME": empty,
                "GIT_CONFIG_GLOBAL": os.devnull,
                "GIT_CONFIG_SYSTEM": os.devnull,
            }
        )
        yield env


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
            " or ".join(cmd.explicit_markers) or OFFLINE_MARKER_EXPR,
            *cmd.args,
        ]
        if report is not None:
            argv.append(f"--factory-report={report}")
        return argv
    if cmd.kind == "ruff":
        exe = shutil.which("ruff", path=str(Path(py).parent)) or "ruff"
        return [exe, *cmd.args]
    if cmd.kind == "mypy":
        # `mypy` is contract v1's word for the type-check kind; since I11 (ADR-0078) the type checker is ty
        # (mypy is no longer a dependency). The args are ty's (`check` is implied).
        exe = shutil.which("ty", path=str(Path(py).parent)) or "ty"
        return [exe, "check", *cmd.args]
    return [py, "-m", "mlops_factory.cli.main", *cmd.args]


def _protected(root: Path, spec: TaskSpec) -> list[str]:
    bad = []
    for rel, expected in spec.protected_digests.items():
        p = root / rel
        if not p.is_file() or digest_file(p) != expected:
            bad.append(rel)
    return bad


# ------------------------------------------------- files verification tolerates (I07, ADR-0078 decision 4)

# What a verify run, `done` and the Stop hook let change without calling the source "changed": files that
# are only ever WRITTEN as records, never read as an input of a test or of the code. An explicit list on
# purpose (not derived from `layout.BOOKKEEPING`, which is wider: all of `tasks/**` and all of the report
# directory): a test asserts on `report/**/*.jsonl` and reads report text, scripts live under `report/`,
# and a task definition (`tasks/<ID>.yaml`) carries the acceptance criteria.
#   docs/dev/handoff/**       hand-off notes
#   docs/dev/plan/status.md   the generated status page
#   tasks/evidence/*.json     the evidence summaries `done` writes
#   docs/dev/report/**/*.md   report text (not .jsonl, .py, .sh or anything else under report/)
# Every pattern must lie inside `layout.BOOKKEEPING` (tests/unit/test_i07_verify_bookkeeping.py).
VERIFY_TOLERATED: tuple[str, ...] = (
    "docs/dev/handoff/**",
    "docs/dev/plan/status.md",
    "tasks/evidence/*.json",
    "docs/dev/report/**/*.md",
)
STRICT_SCHEMA = "factory.source-verify-snapshot/v1"
MAX_CHANGED_NAMED = 5
SIDECAR_SUFFIX = ".tolerated"  # next to an evidence file; not matched by `latest_evidence` (`verify-*.json`)


def is_tolerated(rel: str) -> bool:
    """Whether the project-relative path `rel` is a tolerated record. The path must already be normal
    (POSIX, no `..`, no backslash, no `./`, ASCII): anything else is not tolerated, so `a/../b`, a file
    named with backslashes and a path that only case-folds into a tolerated one (`taſks/...`) never are."""
    norm = normalize_rel(rel)
    if norm is None or norm != rel or not rel.isascii():
        return False
    return match_any(rel, VERIFY_TOLERATED)


def _tolerated_entries(snap: Snapshot) -> dict[str, str]:
    return {str(f["path"]): str(f.get("sha256")) for f in snap.files if is_tolerated(str(f["path"]))}


def _linked_records(snap: Snapshot) -> dict[str, list[list[str]]]:
    """For each symlink that is not tolerated and resolves, inside the project, onto tolerated files (the
    file itself, or a directory holding some, however many links lead there): `[path, sha256]` of those
    files. The snapshot records only the link text of a symlink, so without this a link such as
    `src/x.py -> ../docs/dev/report/payload.md` would let tolerated content act as source unseen."""
    out: dict[str, list[list[str]]] = {}
    tolerated: dict[str, str] | None = None
    root = snap.root.resolve()
    for f in snap.files:
        rel = str(f["path"])
        if f.get("mode") != "120000" or is_tolerated(rel):
            continue
        try:
            target = (snap.root / rel).resolve()
            trel = target.relative_to(root).as_posix()
        except (OSError, RuntimeError, ValueError):
            continue  # dangling cycle or a target outside the project: not covered by the snapshot either
        if tolerated is None:
            tolerated = _tolerated_entries(snap)
        if trel == ".":
            trel = ""
        base = fold(trel)
        hits = sorted(
            [p, sha]
            for p, sha in tolerated.items()
            if (target.is_dir() and (not base or fold(p).startswith(base + "/"))) or fold(p) == base
        )
        if hits:
            out[rel] = hits
    return out


def strict_digest(snap: Snapshot) -> str:
    """Digest of the snapshot without the tolerated files: it moves when code, other documents,
    configuration or a task definition move, and not when only records are written. A link outside
    the tolerated set that leads to tolerated files counts those files (`_linked_records`)."""
    files = [f for f in snap.files if not is_tolerated(str(f["path"]))]
    linked = _linked_records(snap)
    doc: dict[str, Any] = {"schema_version": STRICT_SCHEMA, "files": files}
    if linked:  # absent when there is no such link: the digest of an ordinary tree is unchanged
        doc["linked"] = linked
    return digest_json(doc)


def _file_key(entry: dict[str, Any]) -> tuple[Any, ...]:
    return (entry.get("sha256"), entry.get("mode"), entry.get("symlink_target"))


def changed_files(before: Snapshot, after: Snapshot) -> list[str]:
    """Sorted paths added, removed or modified (content, mode or link target) between two snapshots."""
    a = {str(f["path"]): _file_key(f) for f in before.files}
    b = {str(f["path"]): _file_key(f) for f in after.files}
    return sorted(p for p in a.keys() | b.keys() if a.get(p) != b.get(p))


def strict_changes(before: Snapshot, after: Snapshot) -> list[str]:
    """Sorted paths whose change is not tolerated: changed files outside the tolerated set, and links
    whose tolerated target content changed."""
    out = {p for p in changed_files(before, after) if not is_tolerated(p)}
    lb, la = _linked_records(before), _linked_records(after)
    out |= {p for p in lb.keys() | la.keys() if lb.get(p) != la.get(p)}
    return sorted(out)


def source_current(ev: EvidenceRecord, snap: Snapshot) -> bool:
    """Whether `ev` was produced from the sources of `snap`: the full digest is equal, or the evidence
    records the verified digest (`verified_digest`) and only tolerated files differ. Evidence without
    the field (written before I07) is compared strictly, as before."""
    if ev.source_digest == snap.digest:
        return True
    return ev.verified_digest is not None and ev.verified_digest == strict_digest(snap)


def write_tolerated_sidecar(ev_path: Path, snap: Snapshot) -> Path:
    """The tolerated files as they were when the evidence was written (`path -> sha256`), so `done` can
    name what changed afterwards without rewriting the evidence."""
    side = ev_path.with_name(ev_path.name + SIDECAR_SUFFIX)
    side.write_text(json.dumps(_tolerated_entries(snap), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return side


# What a lane writes next to each record it brings back (`<evidence>.lane`, not matched by `verify-*.json`).
# `done --at` takes no other evidence: a run in the project's own work tree can pass on files git does not
# report (assume-unchanged, `info/exclude`), so "clean at this commit" is not "this commit was verified".
# A record, not a proof: whoever can write `.factory` can write one.
LANE_SUFFIX = ".lane"
LANE_SCHEMA = "factory.lane-evidence/v1"


def write_lane_marker(ev_path: Path, task_id: str, rev: str, evidence_sha256: str) -> Path:
    side = ev_path.with_name(ev_path.name + LANE_SUFFIX)
    doc = {"schema_version": LANE_SCHEMA, "task": task_id, "rev": rev, "evidence_sha256": evidence_sha256}
    aside = side.with_name(f".tmp-{uuid.uuid4().hex}")
    aside.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    aside.replace(side)
    return side


def _from_lane(ev_path: Path, ev: EvidenceRecord) -> bool:
    """Whether a lane brought this record back. A marker that does not fit its record refuses."""
    side = ev_path.with_name(ev_path.name + LANE_SUFFIX)
    if not os.path.lexists(side):
        return False
    try:
        doc = json.loads(side.read_text(encoding="utf-8"))
        expected = {
            "schema_version": LANE_SCHEMA,
            "task": ev.task,
            "rev": ev.git_head,
            "evidence_sha256": digest_file(ev_path),
        }
    except (OSError, ValueError) as exc:
        raise TaskError(f"unreadable lane marker {side.name}: {str(exc)[:200]}") from exc
    if doc != expected:
        raise TaskError(f"{ev_path.name} or its lane marker was changed after the lane brought it back")
    return True


def changed_since_evidence(ev_path: Path, snap: Snapshot) -> list[str] | None:
    """Tolerated paths added, removed or modified since the evidence was written; None when there is no
    record of that state (evidence written before I07)."""
    side = ev_path.with_name(ev_path.name + SIDECAR_SUFFIX)
    try:
        then = json.loads(side.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(then, dict):
        return None
    now = _tolerated_entries(snap)
    return sorted(p for p in then.keys() | now.keys() if then.get(p) != now.get(p))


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


def _read_outcomes(report: Path) -> dict[str, str]:
    """{node id: outcome} of one pytest run; empty when it wrote no report."""
    found: dict[str, str] = {}
    if report.exists():
        found.update(json.loads(report.read_text())["tests"])
    return found


def _run_command(
    root: Path, cmd: VerifyCommand, argv: list[str], logs: Path, deadline: float, limit: str
) -> CommandResult:
    """Run one command in what is left of the shared deadline; its output goes to `<logs>-<name>.log`."""
    slug = re.sub(r"[^a-z0-9]+", "-", cmd.name.lower())
    log = logs.with_name(f"{logs.name}-{slug}.log")
    t0 = time.perf_counter()
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        code, out = 124, f"not started: the verify deadline of {limit}s was reached"
    else:
        try:
            # the `mypy` kind runs ty, which must not read a user-level configuration
            with ty_env() if cmd.kind == "mypy" else nullcontext(child_env()) as env:
                proc = subprocess.run(
                    argv, cwd=root, env=env, capture_output=True, text=True, timeout=remaining
                )
            code, out = proc.returncode, proc.stdout + proc.stderr
        except OSError as exc:  # the program could not be started: a failed command, not a crash
            code, out = NOT_STARTED_EXIT, f"not started: {Path(argv[0]).name}: {exc.strerror or exc}"
        except subprocess.TimeoutExpired as exc:
            partial = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else exc.stdout
            note = f"timeout: the verify deadline of {limit}s was reached"
            # the note goes last: the evidence keeps only the tail of a long partial output
            code, out = 124, f"{partial}\n{note}" if partial else note
    with log.open("x", encoding="utf-8") as fh:  # never overwrite another run's log
        fh.write(out)
    return CommandResult(
        name=cmd.name,
        argv=[a if not a.startswith(str(root)) else os.path.relpath(a, root) for a in argv],
        exit_code=code,
        duration_seconds=round(time.perf_counter() - t0, 3),
        log_ref=str(log.relative_to(root)),
        output_tail=tail_text(out, 1500),
    )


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
            logs = log_dir / f"{log_prefix}-{i}"
            if cmd.kind != "pytest":
                commands.append(_run_command(root, cmd, _argv(cmd, None), logs, deadline, limit))
                continue
            report, seen = Path(tmp, f"report-{i}.json"), Path(tmp, f"collection-{i}.json")
            argv = [*_argv(cmd, report), *rerun.plugin_args(seen)]
            first = _run_command(root, cmd, argv, logs, deadline, limit)
            found = _read_outcomes(report)
            outcomes.update(found)
            first = first.model_copy(update={"error_count": rerun.error_count(found)})
            commands.append(first)
            failed = rerun.eligible_failures(first.exit_code, found, seen, root)
            if not failed or strict_digest(take_snapshot(root)) != strict_digest(snap):
                continue  # not allowed by the policy, or no longer the version that failed
            again = cmd.model_copy(
                update={"name": rerun.rerun_name(cmd.name), "args": rerun.rerun_options(list(cmd.args))}
            )
            report, seen = Path(tmp, f"rerun-{i}.json"), Path(tmp, f"rerun-collection-{i}.json")
            argv = [*_argv(again, report), *rerun.plugin_args(seen), "--", *failed]
            second = _run_command(root, again, argv, logs, deadline, limit)
            found = _read_outcomes(report) if rerun.ran_at_root(seen, root) else {}
            passed = [t for t in failed if found.get(t) == "passed"]
            commands[-1] = first.model_copy(update={"retried_by": again.name, "failed_tests": failed})
            ran = {"passed_tests": passed, "error_count": rerun.error_count(found)}
            commands.append(second.model_copy(update=ran))
            outcomes.update({t: found[t] for t in failed if t in found})
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    if not commands:
        raise TaskError(f"{task_id}: no verify command has a test relevant to the task: {selection}")
    scenarios = map_scenarios({s.id: s.checks for s in spec.acceptance_scenarios}, outcomes)
    protected = _protected(root, spec)
    status, reasons = judge(commands, scenarios, require_scenarios=True, protected_mismatch=protected)
    after_snap = take_snapshot(root)
    changed = changed_files(snap, after_snap)
    strict_changed = strict_changes(snap, after_snap)
    bookkeeping_changed = [p for p in changed if is_tolerated(p)]
    if strict_changed or (strict_digest(snap) != strict_digest(after_snap)):
        # a process swapped sources while the commands ran, or a command rewrote tracked files
        # (records such as a hand-off or a report may change: `bookkeeping_changed`)
        named = ", ".join(strict_changed[:MAX_CHANGED_NAMED])
        more = len(strict_changed) - MAX_CHANGED_NAMED
        status = "fail"
        reasons = [
            *reasons,
            f"source changed during verification ({snap.digest[:19]} -> {after_snap.digest[:19]}"
            + (f"; changed: {named}" if named else "")
            + (f" and {more} more" if more > 0 else "")
            + ")",
        ]
    record = EvidenceRecord(
        schema_version="factory.evidence/v1",
        task=task_id,
        kind="verify",
        task_spec_digest=spec.content_digest(),
        source_digest=snap.digest,
        verified_digest=strict_digest(snap),
        bookkeeping_changed=bookkeeping_changed,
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
        flaky_rerun=rerun.flaky_tests(commands),
        resources={
            "wall_seconds": round(time.perf_counter() - t_all, 3),
            "cpu_seconds": round(after.ru_utime - before.ru_utime + after.ru_stime - before.ru_stime, 3),
            "tests": float(len(outcomes)),
        },
        status=status,  # ty: ignore[invalid-argument-type]
        reasons=reasons,
    )
    path = write_evidence(record, ev_dir)
    write_tolerated_sidecar(path, after_snap)
    return VerifyOutcome(record, path)


# ------------------------------------------------------------- a committed version (H19, ADR-0089)


def resolve_commit(root: Path, rev: str) -> str:
    """The full commit id `rev` names. Only for a project that is the top of its own git work tree with a
    safe configuration (a checkout or a lane would otherwise run what the configuration names)."""
    top = git_toplevel(root)
    if top is None or not os.path.samefile(top, root):
        raise TaskError(f"{root} is not the top of its own git work tree: a revision cannot be used")
    unsafe = unsafe_git_config(root)
    if unsafe:
        raise TaskError(f"unsafe git configuration: {', '.join(unsafe)}")
    found = None
    if rev and not rev.startswith("-"):
        found = git_lines(root, "rev-parse", "--verify", "--quiet", "--end-of-options", rev + "^{commit}")
    if not found:
        raise TaskError(f"{rev!r} does not name a commit")
    return found[0].strip()


def changed_against(root: Path, commit: str, patterns: list[str]) -> list[str]:
    """The paths matching `patterns` whose working tree differs from `commit`: modified, deleted, or
    present (tracked or untracked and not ignored) although the commit does not have it. Files are hashed
    here; no `git diff` or `git status`, which can run content filters."""
    if not patterns:
        return []
    algo = git_lines(root, "rev-parse", "--show-object-format")
    listed = git_lines(root, "ls-tree", "-r", "-z", "--full-tree", commit)
    present = git_lines(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    if not algo or listed is None or present is None:
        raise TaskError(f"git cannot compare the working tree with {commit[:12]}")
    filemode = git_lines(root, "config", "--type=bool", "--get", "core.filemode")
    tree: dict[str, tuple[str, str]] = {}
    for line in listed:
        meta, _, path = line.partition("\t")
        mode, _kind, oid = meta.split(" ")
        tree[path] = (mode, oid)
    out = []
    for rel in sorted(set(tree) | set(present)):
        if not match_any(rel, patterns):
            continue
        entry = tree.get(rel)
        if entry is None:
            differs = os.path.lexists(root / rel)
        else:
            honour = not filemode or filemode[0].strip() != "false"
            differs = _worktree_differs(root / rel, entry[0], entry[1], algo[0].strip(), honour)
        if differs:
            out.append(rel)
    return out


def changed_in_task(root: Path, commit: str, spec: TaskSpec) -> list[str]:
    """What differs from `commit` among the paths the task may change: its own and the shared files it
    lists (a CLI command is the task's work too). Task records (`tasks/**`) are left out: `done` writes
    them, and the definition itself is compared by its digest."""
    return [p for p in changed_against(root, commit, spec.allowed_paths) if not match_any(p, ("tasks/**",))]


@dataclass(frozen=True)
class _Run:
    path: Path
    ev: EvidenceRecord
    from_lane: bool


def _runs(evidence_dir: Path, task_id: str) -> list[_Run]:
    """Every verify record of the task, newest first. One that cannot be read refuses: it might be the
    failure that an older pass must not stand in for."""
    out = []
    for path in sorted(evidence_dir.glob("verify-*.json"), reverse=True):
        try:
            ev = EvidenceRecord.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise TaskError(f"unreadable evidence {path.name}: {str(exc)[:200]}") from exc
        if ev.task != task_id:
            raise TaskError(f"{task_id}: evidence belongs to {ev.task}")
        out.append(_Run(path, ev, _from_lane(path, ev)))
    return out


def _lane_run_at(runs: list[_Run], commit: str) -> _Run | None:
    """The latest record a lane brought back from a clean tree at `commit`."""
    return next(
        (r for r in runs if r.from_lane and r.ev.git_head == commit and r.ev.git_dirty is False), None
    )


def _is_ancestor(root: Path, older: str, newer: str) -> bool:
    return git_lines(root, "merge-base", "--is-ancestor", older, newer) is not None


def _check_no_later_failure(root: Path, task_id: str, runs: list[_Run], chosen: _Run, commit: str) -> None:
    """Refuse when the task is known to fail on this version or after it.

    - A newer run of a clean tree at the same commit that did not pass, in place or not.
    - A lane that failed on a commit descending from this one, unless a lane run after it passed on that
      commit or on a descendant of it. Running the old commit again does not answer the later failure."""
    for r in runs[: runs.index(chosen)]:
        if r.ev.git_head == commit and r.ev.git_dirty is False and r.ev.status != "pass":
            raise TaskError(f"{task_id}: a newer verification at {commit[:12]} did not pass ({r.path.name})")
    passed: list[str] = []  # commits of the lane passes newer than the run looked at
    for r in runs:
        head = r.ev.git_head
        if not r.from_lane or head is None:
            continue
        if r.ev.status == "pass":
            if r.ev.git_dirty is False:
                passed.append(head)
        elif (
            head != commit
            and _is_ancestor(root, commit, head)
            and not any(_is_ancestor(root, head, later) for later in passed)
        ):
            raise TaskError(
                f"{task_id}: a lane failed at {head[:12]}, which descends from {commit[:12]} "
                f"({r.path.name}); fix it and verify the new commit"
            )


def _check_version(root: Path, spec: TaskSpec, commit: str, runs: list[_Run], chosen: _Run) -> None:
    """What replaces "the source did not change since verification" for `done --at`."""
    if not _is_ancestor(root, commit, "HEAD"):
        raise TaskError(f"{spec.id}: {commit[:12]} is not an ancestor of HEAD")
    # the statuses of the verified version, as the record has them: a dependency finished (and so perhaps
    # changed) afterwards was not what the task was verified against
    at_rev = chosen.ev.dependencies
    unfinished = sorted(d for d in {*spec.depends_on, *at_rev} if at_rev.get(d) != "done")
    if unfinished:
        raise TaskError(
            f"{spec.id}: dependencies were not done at {commit[:12]}: {unfinished}; "
            "commit them and verify the new commit"
        )
    if spec.kind == "feature":
        changed = changed_in_task(root, commit, spec)
        if changed:
            raise TaskError(
                f"{spec.id}: the task's paths changed after {commit[:12]}: "
                f"{', '.join(changed[:MAX_CHANGED_NAMED])}; commit and verify again"
            )
    protected = _protected(root, spec)
    if protected:
        raise TaskError(f"{spec.id}: protected digest changed: {', '.join(protected)}")
    _check_no_later_failure(root, spec.id, runs, chosen, commit)


def complete(root: Path, task_id: str, *, acknowledge_outside: bool = False, at: str | None = None) -> Path:
    """Mark a task done from its latest passing evidence. Raises TaskError otherwise.

    With `at`, the evidence is the latest one a lane brought back for that commit (see the module docstring);
    the summary records it as `verified_at_rev`. Every other check is the same.

    G15-S2: first, what changed since the task was claimed is compared with the claim. An edited baseline
    refuses; a change outside the claim refuses unless the orchestrator acknowledges it, and the
    acknowledgement and every changed shared file are recorded in the ledger."""
    spec = load_task(root, task_id)
    commit = None if at is None else resolve_commit(root, at)
    from mlops_factory.harness.parallel import scope_report

    report = scope_report(root, task_id)
    if report.tampered:
        raise TaskError(f"{task_id}: {report.tampered}; a person reviews the change before completion")
    if report.outside and not acknowledge_outside:
        raise TaskError(
            f"{task_id}: changed outside its claim since it was claimed: {report.outside[:10]}; review them, "
            f"then `factory task done {task_id} --acknowledge-outside` (recorded in the ledger)"
        )
    ev_dir = FactoryPaths(root).evidence / task_id
    version: tuple[list[_Run], _Run] | None = None  # `done --at`: the task's records and the one taken
    if commit is None:
        found = latest_evidence(ev_dir)
        if found is None:
            raise TaskError(f"{task_id}: no verify evidence; run `make verify TASK={task_id}`")
        ev_path, ev = found
    else:
        runs = _runs(ev_dir, task_id)
        chosen = _lane_run_at(runs, commit)
        if chosen is None:
            raise TaskError(
                f"{task_id}: no verify evidence from a lane at {commit[:12]} (a run in this work tree does "
                f"not count); run `factory verify {task_id} --lane --rev {commit[:12]}`"
            )
        version = (runs, chosen)
        ev_path, ev = chosen.path, chosen.ev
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
    current_snap = take_snapshot(root)
    if commit is not None and version is not None:
        _check_version(root, spec, commit, *version)
    elif not source_current(ev, current_snap):
        raise TaskError(
            f"{task_id}: source changed after verification ({ev.source_digest[:19]} != "
            f"{current_snap.digest[:19]}); re-run verify"
        )
    tasks = all_tasks(root)
    undone = [
        d
        for d in spec.depends_on
        if d not in tasks or tasks[d].status != "done" or not _dependency_evidence_ok(root, d)
    ]
    if undone:
        raise TaskError(f"{task_id}: dependencies not done: {undone}")
    if report.outside or report.shared:
        from mlops_factory.control.ledger import Ledger

        with Ledger(FactoryPaths(root).control_db) as led:
            led.record(
                "task_claim",
                task_id,
                "scope_at_done",
                "controller",
                acknowledged_outside=report.outside[:100],
                shared=report.shared[:100],
            )
    summary = root / "tasks" / "evidence" / f"{task_id}.json"
    summary.parent.mkdir(parents=True, exist_ok=True)
    data = ev.model_dump(mode="json")
    for c in data["commands"]:
        c.pop("output_tail", None)  # keep the committed summary small; logs stay in .factory
    data["local_evidence_ref"] = str(ev_path.relative_to(root))
    if commit is not None:
        data["verified_at_rev"] = commit
    # records (hand-off, status page, report text, summaries) written after the evidence: null when the
    # evidence predates the record of that state
    data["bookkeeping_changed_after_verify"] = changed_since_evidence(ev_path, current_snap)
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
    wanted, seen = set(ids), set()
    out: list[str] = []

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
