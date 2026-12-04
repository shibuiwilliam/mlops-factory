"""Parallel development with several Claude Code subagents (ADR-0014).

Roles
- The *orchestrator* (main session) plans batches, writes task definitions and the
  interfaces shared between tasks, spawns one implementer subagent per task,
  integrates shared files, and is the only one who runs `factory verify` and
  `factory task done` — strictly one task at a time, after the code is quiet.
- An *implementer* subagent first runs `uv run --frozen factory task claim <ID>`.
  The PreToolUse hook binds its `agent_id` to that claim and from then on lets
  it write only inside the task's `allowed_paths` (minus the shared files).

Rules enforced here and in hooks.py
- A claim is an exclusive file created with O_EXCL; two claims whose
  `allowed_paths` may overlap are refused.
- Shared integration files (task definitions, evidence, CLI entry point, lock,
  scenario catalog, entry docs) are orchestrator-only in parallel mode.
- A plan batch only contains tasks whose paths cannot overlap. A task whose
  undone dependency is in the same batch is *pipelined*: it may be developed in
  parallel against an agreed interface, but `task done` still requires the
  dependency to be done first.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from mlops_factory.contracts.tasks import TaskSpec
from mlops_factory.layout import PLAN_INDEX, STATUS_DOC
from mlops_factory.pathrules import match_any

SHARED_PATHS: tuple[str, ...] = (
    "tasks/**",
    STATUS_DOC,
    "src/mlops_factory/cli/main.py",
    "pyproject.toml",
    "uv.lock",
    "tests/scenarios/catalog.yaml",
    "tests/conftest.py",
    "CLAUDE.md",
    # other coding agents' instructions and settings (G06, ADR-0080): one owner, the orchestrator
    "AGENTS.md",
    "AGENTS.override.md",
    ".agents/**",
    ".codex/**",
    ".opencode/**",
    "opencode.json",
    "opencode.jsonc",
    PLAN_INDEX,
    "docs/dev/materials.yaml",
    ".claude/**",
    "contracts/**",
    "assets/assets.lock.json",
    "src/mlops_factory/interfaces/**",
    "src/mlops_factory/ports/**",
    # guard, adapter and plugin code (G06, design 20 §3.1): an implementer never edits the code that
    # judges its own tool calls; the orchestrator integrates it
    "src/mlops_factory/agents/**",
    "src/mlops_factory/plugins/**",
    "plugins/**",
)
# Orchestrator-only actions, judged per simple command (review fix #2 + regression H06-R1:
# the first version matched words anywhere, so shell keywords such as `for ...; done` were refused).
_ENTRY = re.compile(r"(^|/)(factory|make)$|mlops_factory\.cli")
_ACTIONS = {"done", "sweep", "release", "verify", "start"}
_WRAPPERS = {"uv", "run", "--frozen", "python", "python3", "-m", "env", "exec", "time", "nice"}
CLAIM_COMMAND = re.compile(r"factory\s+task\s+claim\s+([A-Z][0-9]{2})\b")
OWNER_ARG = re.compile(r"--owner[=\s]+['\"]?([A-Za-z0-9_.-]+)")


def is_orchestrator_only(command: str) -> bool:
    """True if any simple command invokes the factory CLI or make with an orchestrator action."""
    import shlex

    for segment in re.split(r"&&|\|\||[;|\n&]", command):
        try:
            words = shlex.split(segment, posix=True)
        except ValueError:
            words = segment.split()
        words = [w for w in words if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", w)]  # env assignments
        head = next((w for w in words if w not in _WRAPPERS and not w.startswith(".venv/")), "")
        if not (_ENTRY.search(head) or any("mlops_factory.cli" in w for w in words)):
            continue
        if _ACTIONS & {w.strip("'\"") for w in words}:
            return True
    return False


class ClaimError(RuntimeError):
    pass


def _literal_prefix(glob: str) -> str:
    """Characters before the first wildcard, e.g. 'src/mlops_factory/tracking/' for 'src/.../tracking/**'."""
    m = re.search(r"[*?\[]", glob)
    return (glob if m is None else glob[: m.start()]).casefold()


def may_overlap(a: str, b: str) -> bool:
    """Conservative: True unless the two globs provably address disjoint paths."""
    pa, pb = _literal_prefix(a), _literal_prefix(b)
    if not pa or not pb:
        return True
    if "*" not in a and "*" not in b and "?" not in a and "?" not in b:
        return pa == pb
    return pa.startswith(pb) or pb.startswith(pa)


def overlapping(paths_a: list[str], paths_b: list[str]) -> list[tuple[str, str]]:
    return [(a, b) for a in paths_a for b in paths_b if may_overlap(a, b)]


def own_paths(task: TaskSpec) -> list[str]:
    """The task's allowed paths minus those that lie entirely inside a shared integration file/dir."""
    out = []
    for p in task.allowed_paths:
        prefix = _literal_prefix(p).rstrip("/")
        if match_any(p, SHARED_PATHS) or (prefix and match_any(prefix, SHARED_PATHS)):
            continue
        out.append(p)
    return out


@dataclass
class Batch:
    tasks: list[str]
    pipelined: dict[str, list[str]]  # task -> undone deps developed in the same batch


def plan(tasks: dict[str, TaskSpec], *, max_parallel: int = 3) -> list[Batch]:
    """Greedy batches of tasks that can be developed at the same time.

    Regression tasks are never batched: they run the whole suite alone, on a quiet tree, once their
    dependencies are done (`regression_status`, ADR-0033)."""
    done = {t for t, s in tasks.items() if s.status == "done"}
    pending = [t for t, s in tasks.items() if s.status in ("todo", "in_progress") and s.kind == "feature"]
    batches: list[Batch] = []
    scheduled = set(done)
    while pending:
        batch: list[str] = []
        pipelined: dict[str, list[str]] = {}
        # Repeat the pass until nothing more fits, so a dependent that sorts before its
        # dependency (G01 before U01) can still be pipelined after the dependency joins.
        added = True
        while added and len(batch) < max_parallel:
            added = False
            for tid in sorted(t for t in pending if t not in batch):
                spec = tasks[tid]
                undone = [d for d in spec.depends_on if d not in scheduled]
                in_batch = [d for d in undone if d in batch]
                if len(undone) != len(in_batch):
                    continue
                if any(overlapping(own_paths(spec), own_paths(tasks[o])) for o in batch):
                    continue
                batch.append(tid)
                added = True
                if in_batch:
                    pipelined[tid] = in_batch
                if len(batch) >= max_parallel:
                    break
        if not batch:
            break  # remaining tasks depend on undefined or blocked work
        batches.append(Batch(batch, pipelined))
        scheduled |= set(batch)
        pending = [t for t in pending if t not in batch]
    return batches


def regression_status(tasks: dict[str, TaskSpec]) -> list[tuple[str, list[str]]]:
    """(id, dependencies not done yet) for each regression task that is not done; [] means ready."""
    return [
        (tid, [d for d in spec.depends_on if d not in tasks or tasks[d].status != "done"])
        for tid, spec in sorted(tasks.items())
        if spec.kind == "regression" and spec.status != "done"
    ]


# ------------------------------------------------------------------ claims


def claims_dir(root: Path) -> Path:
    return root / ".factory" / "runtime" / "claims"


def agents_dir(root: Path) -> Path:
    return root / ".factory" / "runtime" / "agents"


def list_claims(root: Path) -> dict[str, dict[str, Any]]:
    out = {}
    d = claims_dir(root)
    for p in sorted(d.glob("*.json")) if d.exists() else []:
        try:
            out[p.stem] = json.loads(p.read_text())
        except ValueError:
            continue
    return out


def claim(root: Path, task: TaskSpec, owner: str) -> dict[str, Any]:
    if task.status == "done":
        raise ClaimError(f"{task.id} is already done")
    if task.kind == "regression":
        raise ClaimError(f"{task.id} is a regression task: the orchestrator runs it alone (ADR-0033)")
    mine = own_paths(task)
    if not mine:
        raise ClaimError(f"{task.id} has no non-shared paths to work in")
    # the source as it is now (G15): taken before the lock (it takes a moment), compared at `task done`
    baseline = source_digests(root)
    inventory = code_inventory(root)
    d = claims_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    with _claims_lock(d):  # the overlap check and the creation are one step (G15 review: concurrent claims)
        for other_id, other in list_claims(root).items():
            if other_id == task.id:
                continue
            clash = overlapping(mine, other["paths"])
            if clash:
                raise ClaimError(f"{task.id} paths overlap claim {other_id}: {clash[:3]}")
        record = {
            "task": task.id,
            "owner": owner,
            "paths": mine,
            "claimed_at": datetime.now(UTC).isoformat(),
            "agent_id": None,
            "baseline": baseline,
            "inventory": inventory,
        }  # agent_id is set once, after the claim succeeded (bind_after_claim)
        try:
            fd = os.open(d / f"{task.id}.json", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError as exc:
            existing = json.loads((d / f"{task.id}.json").read_text())
            raise ClaimError(f"{task.id} is already claimed by {existing.get('owner')}") from exc
        with os.fdopen(fd, "w") as fh:
            json.dump(record, fh)
    # the baseline's digest in the hash-chained ledger: an edited claim file is found at `task done`
    _ledger_record(
        root, task.id, "baseline", digest=_baseline_digest(record), claimed_at=record["claimed_at"]
    )
    return record


def release(root: Path, task_id: str, *, outside: list[str] | None = None) -> bool:
    """Drop a claim. Its paths stay explained for the claims that were active meanwhile (a later `done` in the
    same batch: G15 review), and the release is recorded in the ledger (with any change outside the claim)."""
    p = claims_dir(root) / f"{task_id}.json"
    if not p.exists():
        return False
    try:
        rec = json.loads(p.read_text())
    except ValueError:
        rec = {}
    released = {
        "task": task_id,
        "paths": list(rec.get("paths", [])),
        "claimed_at": rec.get("claimed_at"),
        "released_at": datetime.now(UTC).isoformat(),
    }
    with (claims_dir(root) / RELEASED).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(released) + "\n")
    if outside is None:
        outside = scope_report(root, task_id).outside
    _ledger_record(root, task_id, "released", paths=released["paths"], outside=outside[:50])
    p.unlink()
    for b in agents_dir(root).glob("*.json") if agents_dir(root).exists() else []:
        try:
            if json.loads(b.read_text()).get("task") == task_id:
                b.unlink()
        except (OSError, ValueError):
            continue
    return True


def bind_after_claim(root: Path, agent_id: str, command: str) -> str | None:
    """Bind a subagent to a claim *after* its claim command ran (PostToolUse).

    Review fix: binding used to happen before the command ran and from any text that
    looked like a claim, so an agent could attach itself to someone else's claim. Now
    the claim file must exist, its owner must equal the command's `--owner`, and it must
    not be bound yet; the first successful binding is recorded in the claim file and wins."""
    m, o = CLAIM_COMMAND.search(command), OWNER_ARG.search(command)
    if m is None or o is None:
        return None
    task_id: str = m.group(1)
    owner: str = o.group(1)
    path = claims_dir(root) / f"{task_id}.json"
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if record.get("owner") != owner or record.get("agent_id") not in (None, agent_id):
        return None
    record["agent_id"] = agent_id
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record))
    os.replace(tmp, path)
    bind_agent(root, agent_id, task_id)
    return task_id


def bind_agent(root: Path, agent_id: str, task_id: str) -> None:
    d = agents_dir(root)
    d.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", agent_id)
    (d / f"{safe}.json").write_text(json.dumps({"agent_id": agent_id, "task": task_id}))


def agent_task(root: Path, agent_id: str) -> str | None:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", agent_id)
    p = agents_dir(root) / f"{safe}.json"
    try:
        task: str = json.loads(p.read_text())["task"]
        return task
    except (OSError, ValueError, KeyError):
        return None


def subagent_write_decision(root: Path, agent_id: str, agent_type: str | None, rel: str) -> str | None:
    """None if a subagent may write `rel`, else the reason to deny."""
    task_id = agent_task(root, agent_id)
    if task_id is None:
        # every subagent must hold a claim before it writes project files, whatever its type
        return (
            f"subagent ({agent_type or 'unknown'}) must claim a task before writing project files: "
            "`uv run --frozen factory task claim <ID> --owner <name>`"
        )
    record = list_claims(root).get(task_id)
    if record is None:
        return f"task {task_id} is not claimed (the claim failed or was released)"
    if "agent_id" in record and record["agent_id"] != agent_id:
        # claims made after the review fix carry the bound agent; legacy claims (no field)
        # created before it rely on the binding file alone
        return f"task {task_id} is claimed by another agent"
    if match_any(rel, SHARED_PATHS):
        return f"{rel} is a shared integration file: report the change for the orchestrator instead"
    if not match_any(rel, record["paths"]):
        return f"{rel} is outside the paths of task {task_id}: {record['paths']}"
    return None


# ------------------------------------------------------------------ the claim's scope against the real change
# (G15)


def source_digests(root: Path) -> dict[str, str]:
    """{path: digest} of the source snapshot (secrets, data, runtime state and caches excluded)."""
    from mlops_factory.snapshot import take_snapshot

    return {str(f["path"]): str(f["sha256"]) for f in take_snapshot(root).files}


RELEASED = "released.jsonl"
# files that run as code even where the source snapshot does not look (git-ignored, data-like names, too
# large): compared at `task done` by path and digest, contents never reported. `__pycache__` is left out:
# every test run rewrites it (a limit: a crafted cache file there is not found).
CODE_SUFFIXES = (".py", ".pth", ".so", ".pyd", ".dylib", ".pyc", ".pyo")


@dataclass
class ScopeReport:
    outside: list[str]  # changed, explained by nothing: refuses `done` unless acknowledged
    shared: list[str]  # changed shared integration files and bookkeeping: recorded at `done`
    tampered: str | None = None  # the claim's baseline is missing or does not match the ledger


def code_inventory(root: Path) -> dict[str, str]:
    """{path: digest} of every code-like file outside `.git`, `.venv`, `.factory` and `__pycache__`."""
    from mlops_factory.canonical import digest_file
    from mlops_factory.snapshot import walk_files

    out: dict[str, str] = {}
    for rel in walk_files(root):
        if rel.endswith("/") or "__pycache__" in rel.split("/") or not rel.endswith(CODE_SUFFIXES):
            continue
        p = root / rel
        if p.is_file() and not p.is_symlink():
            out[rel] = digest_file(p)
    return out


def _baseline_digest(record: dict[str, Any]) -> str:
    from mlops_factory.canonical import digest_json

    return digest_json({"baseline": record.get("baseline"), "inventory": record.get("inventory")})


def _ledger_record(root: Path, task_id: str, kind: str, **detail: Any) -> None:
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.paths import FactoryPaths

    with Ledger(FactoryPaths(root).control_db) as led:
        led.record("task_claim", task_id, kind, "controller", **detail)


def _ledger_baseline(root: Path, task_id: str, claimed_at: Any) -> str | None:
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.paths import FactoryPaths

    db = FactoryPaths(root).control_db
    if not db.exists():
        return None
    with Ledger(db) as led:
        for e in reversed(led.events(task_id)):
            if (
                e["entity"] == "task_claim"
                and e["kind"] == "baseline"
                and e["detail"].get("claimed_at") == claimed_at
            ):
                return str(e["detail"].get("digest"))
    return None


def _released_since(root: Path, since: Any) -> list[str]:
    path = claims_dir(root) / RELEASED
    out: list[str] = []
    if not path.exists() or not isinstance(since, str):
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict) and str(rec.get("released_at", "")) >= since:
            out += [str(x) for x in rec.get("paths", [])]
    return out


@contextmanager
def _claims_lock(d: Path) -> Generator[None]:
    import fcntl

    with (d / ".lock").open("a") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def scope_report(root: Path, task_id: str) -> ScopeReport:
    """What changed since the task was claimed (G15-S2). Explained: the claim's own paths, another claim that
    was active meanwhile (also one released since). Reported apart (recorded at `done`, not refused): shared
    integration files and bookkeeping. Anything else is outside. A claim made before G15 (no baseline) and no
    claim at all are not checked; a post-G15 claim whose baseline is gone or edited is `tampered`."""
    from mlops_factory.layout import BOOKKEEPING

    claims = list_claims(root)
    record = claims.get(task_id)
    if record is None:
        return ScopeReport([], [])
    recorded = _ledger_baseline(root, task_id, record.get("claimed_at"))
    baseline = record.get("baseline")
    if not isinstance(baseline, dict):
        if recorded is not None:
            return ScopeReport([], [], "the claim's baseline is missing (the claim file was edited)")
        return ScopeReport([], [])  # a claim made before G15
    if recorded is not None and recorded != _baseline_digest(record):
        return ScopeReport(
            [], [], "the claim's baseline does not match the ledger (the claim file was edited)"
        )
    before = {**baseline, **{f"inventory:{k}": v for k, v in (record.get("inventory") or {}).items()}}
    now = {**source_digests(root), **{f"inventory:{k}": v for k, v in code_inventory(root).items()}}
    changed = sorted(
        {p.removeprefix("inventory:") for p in set(before) | set(now) if before.get(p) != now.get(p)}
    )
    others = [p for tid, rec in claims.items() if tid != task_id for p in rec.get("paths", [])]
    others += _released_since(root, record.get("claimed_at"))
    own = (*record.get("paths", []), *others)
    outside, shared = [], []
    for p in changed:
        if match_any(p, own):
            continue
        (shared if match_any(p, (*SHARED_PATHS, *BOOKKEEPING)) else outside).append(p)
    return ScopeReport(outside, shared)


def scope_violations(root: Path, task_id: str) -> list[str]:
    """The changes outside the claim (G15-S2); a tampered baseline is a violation too."""
    report = scope_report(root, task_id)
    return ([f"<{report.tampered}>"] if report.tampered else []) + report.outside
