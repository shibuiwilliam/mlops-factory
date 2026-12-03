"""The ledger side of the pipeline workflow (J03, ADR-0068 decision 4).

The SQLite ledger is the source of truth for budget, approval and state; Temporal is execution history.
This module holds the activities that touch the ledger and the project, and the idempotent mirror of the
workflow's facts into the existing event log.

Mirror
- One event per workflow fact, entity `pipeline_workflow`, entity id = the workflow id, kinds
  `workflow_started`, `stage_recorded`, `workflow_finished`; detail = codes, digests and job ids only
  (never a path outside `.factory`, never a row).
- Idempotent: the outbox row `(kind='pipeline_workflow', entity_id=<key>)` is UNIQUE; the key is
  `<workflow id>:<run id>:<activity id>` of the delivery, which a re-delivered activity task (a lost
  response) repeats. Row and event are written in ONE transaction, so a crash leaves both or neither, and
  a second delivery finds the row and writes nothing. A resumed workflow is a new run, so its facts are new.

Activities (registered by `worker.build_worker`)
- `load_plan`: the spec as data (`PipelinePlan`) and whether the request still describes the project;
- `check_kill_switch`: the ledger flag (`Budget.stopped`), read at every stage boundary;
- `record_outcome`: the mirror above.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from temporalio import activity
from temporalio.exceptions import ApplicationError

from mlops_factory.canonical import canonical_bytes, digest_json
from mlops_factory.contracts.pipeline_spec import PipelineSpec, PipelineSpecError, digest_path
from mlops_factory.control.budget import STOP_FLAG, Budget
from mlops_factory.control.db import write_tx
from mlops_factory.control.ledger import Ledger
from mlops_factory.orchestration.payloads import code_note
from mlops_factory.orchestration.spec import load_params_doc, load_spec
from mlops_factory.orchestration.stagecache import StageCache
from mlops_factory.orchestration.workflows import (
    CHECK_KILL_SWITCH,
    LOAD_PLAN,
    RECORD_OUTCOME,
    OutcomeRecord,
    PipelinePlan,
    PipelineRequest,
)
from mlops_factory.paths import FactoryPaths
from mlops_factory.profiles import get_profile

ENTITY = "pipeline_workflow"
OUTBOX_KIND = "pipeline_workflow"
ACTOR = "pipeline-workflow"
EVENT_KINDS = {"started": "workflow_started", "stage": "stage_recorded", "finished": "workflow_finished"}
REQUEST_STALE = "request_stale"


# ----------------------------------------------------------------------------- the request of a case


def external_inputs(spec: PipelineSpec) -> list[str]:
    """The inputs no stage produces (data contract, manifests): what the run depends on from outside."""
    outs = [o for st in spec.stages for o in st.outputs]
    return sorted(
        {
            ref
            for st in spec.stages
            for ref in st.inputs
            if not any(ref == o or ref.startswith(o + "/") for o in outs)
        }
    )


def input_digest_of(root: Path, spec: PipelineSpec) -> str:
    """Digest of {external input: its digest}. A missing input raises PipelineSpecError."""
    return digest_json({ref: digest_path(root, ref) for ref in external_inputs(spec)})


def params_digest_of(root: Path, case: str) -> str:
    return digest_json(load_params_doc(root, case))


def code_digest_of(root: Path, spec: PipelineSpec, case: str, profile: str = "lite") -> str:
    """Digest of what runs the stages: the spec, the digest of every code dependency (stage sources,
    `uv.lock`), the interpreter, `.python-version` and the profile's thread caps. These are the facts the
    stage cache key is made of, so changing any of them is a new workflow id (the stage cache then decides
    which stages are hits). A missing code file raises PipelineSpecError."""
    files = sorted({p for st in spec.stages for p in spec.code_paths(st.name)})
    return str(
        digest_json(
            {
                "spec": spec.spec_digest(),
                "code": {p: digest_path(root, p) for p in files},
                "environment": StageCache(root, case).environment_facts(
                    dict(get_profile(profile).thread_env)
                ),
            }
        )
    )


def request_for_case(
    root: Path,
    case: str,
    *,
    profile: str = "lite",
    attempt: int = 1,
    budget_scopes: list[str] | None = None,
    request_id: str | None = None,
) -> PipelineRequest:
    """The request for the project's current state of `case`. Raises PipelineSpecError when the spec,
    the params or an input cannot be read."""
    spec = load_spec(root, case)
    return PipelineRequest(
        case=case,
        input_digest=input_digest_of(root, spec),
        params_digest=params_digest_of(root, case),
        code_digest=code_digest_of(root, spec, case, profile),
        profile=profile,  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
        attempt=attempt,
        budget_scopes=budget_scopes or [],
        request_id=request_id,
    )


def build_plan(root: Path, req: PipelineRequest) -> PipelinePlan:
    spec = load_spec(root, req.case)
    current = (
        input_digest_of(root, spec),
        params_digest_of(root, req.case),
        code_digest_of(root, spec, req.case, req.profile),
    )
    return PipelinePlan(
        order=spec.order(),  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
        depends_on={s.name: list(s.depends_on) for s in spec.stages},  # type: ignore[arg-type, misc]  # ty: ignore[invalid-argument-type]
        spec_digest=spec.spec_digest(),
        request_current=current == (req.input_digest, req.params_digest, req.code_digest),
    )


# ----------------------------------------------------------------------------- the mirror


def _detail(rec: OutcomeRecord, key: str, run_id: str) -> dict[str, Any]:
    d: dict[str, Any] = {
        "idempotency_key": key,
        "run_id": run_id,
        "request_id": rec.request_id,
        "case": rec.case,
        "request_digest": rec.request_digest,
        "attempt": rec.attempt,
    }
    if rec.event == "stage" and rec.stage_result is not None:
        r = rec.stage_result
        d.update(
            stage=rec.stage,
            status=r.status,
            reason=r.reason,
            cache=r.cache,
            cache_key=r.cache_key,
            trained=r.trained,
            job_id=r.job_id,
            budget=r.budget,
            quarantined=r.quarantined,
            output_digests=dict(r.output_digests),
        )
    if rec.event == "finished":
        d.update(state=rec.state, reason=rec.reason)
    return d


def mirror_outcome(ledger: Ledger, rec: OutcomeRecord, key: str, run_id: str = "") -> bool:
    """Write the fact once. True when it was recorded now, False when this delivery was already recorded.
    `run_id` (the Temporal run) keys the facts: a resumed workflow is a new run of the same id."""
    kind = EVENT_KINDS[rec.event]
    now = ledger.now()
    with write_tx(ledger.conn):
        cur = ledger.conn.execute(
            "INSERT OR IGNORE INTO outbox(kind, entity_id, payload_json, state, created_at, updated_at)"
            " VALUES (?,?,?,'done',?,?)",
            (OUTBOX_KIND, key, canonical_bytes({"event": kind}).decode(), now, now),
        )
        if cur.rowcount != 1:
            return False
        ledger._append_event(ENTITY, rec.workflow_id, kind, ACTOR, detail=_detail(rec, key, run_id))
    return True


def workflow_events(ledger: Ledger, workflow_id: str | None = None) -> list[dict[str, Any]]:
    """The mirrored events (oldest first), for one workflow or all."""
    if workflow_id:
        rows = ledger.conn.execute(
            "SELECT * FROM events WHERE entity=? AND entity_id=? ORDER BY seq", (ENTITY, workflow_id)
        ).fetchall()
    else:
        rows = ledger.conn.execute("SELECT * FROM events WHERE entity=? ORDER BY seq", (ENTITY,)).fetchall()
    return [dict(r) | {"detail": json.loads(r["detail_json"])} for r in rows]


@dataclass(frozen=True)
class RunFacts:
    """What the ledger knows of ONE run of a workflow id."""

    workflow_id: str
    run_id: str
    case: str
    request_digest: str
    started: bool
    finished_state: str | None
    stages: dict[str, str]  # stage -> status recorded
    attempt: int


@dataclass(frozen=True)
class WorkflowFacts:
    """What the ledger knows of one workflow id: its latest recorded run, and every attempt seen."""

    workflow_id: str
    run_id: str
    case: str
    request_digest: str
    started: bool
    finished_state: str | None
    stages: dict[str, str]
    attempts: list[int]


def facts_by_run(ledger: Any) -> dict[tuple[str, str], RunFacts]:
    """Facts keyed by (workflow id, run id): the end of run 1 never describes run 2."""
    out: dict[tuple[str, str], RunFacts] = {}
    for ev in workflow_events(ledger):
        d = ev["detail"]
        key = (ev["entity_id"], str(d.get("run_id", "")))
        cur = out.get(key)
        stages = dict(cur.stages) if cur else {}
        finished = cur.finished_state if cur else None
        if ev["kind"] == "stage_recorded":
            stages[str(d.get("stage"))] = str(d.get("status"))
        if ev["kind"] == "workflow_finished":
            finished = str(d.get("state"))
        out[key] = RunFacts(
            workflow_id=key[0],
            run_id=key[1],
            case=str(d.get("case")),
            request_digest=str(d.get("request_digest")),
            started=(cur.started if cur else False) or ev["kind"] == "workflow_started",
            finished_state=finished,
            stages=stages,
            attempt=int(d.get("attempt") or 1),
        )
    return out


def facts_by_workflow(ledger: Any) -> dict[str, WorkflowFacts]:
    """The latest run (the one with the newest event) of each workflow id."""
    latest: dict[str, RunFacts] = {}
    attempts: dict[str, list[int]] = {}
    for facts in facts_by_run(ledger).values():
        attempts.setdefault(facts.workflow_id, [])
        if facts.attempt not in attempts[facts.workflow_id]:
            attempts[facts.workflow_id].append(facts.attempt)
    order = {
        (e["entity_id"], str(e["detail"].get("run_id", ""))): e["seq"] for e in workflow_events(ledger)
    }  # the last event of a run decides its place
    for key, facts in facts_by_run(ledger).items():
        cur = latest.get(facts.workflow_id)
        if cur is None or order[key] > order[(cur.workflow_id, cur.run_id)]:
            latest[facts.workflow_id] = facts
    return {
        wid: WorkflowFacts(
            workflow_id=wid,
            run_id=f.run_id,
            case=f.case,
            request_digest=f.request_digest,
            started=f.started,
            finished_state=f.finished_state,
            stages=f.stages,
            attempts=sorted(attempts[wid]),
        )
        for wid, f in latest.items()
    }


class LedgerNotMigrated(RuntimeError):
    """The control database lacks the tables a read-only reader needs: run any Factory command that
    migrates it (for example `factory db verify`); reading never migrates."""


class ReadOnlyLedger:
    """A read-only view of the control database: `mode=ro`, no migration, no write of any kind."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    def active_stage_jobs(self, operation: str) -> list[sqlite3.Row]:
        rows: list[sqlite3.Row] = self.conn.execute(
            "SELECT * FROM jobs WHERE operation=? AND state IN ('planned','reserved','running')"
            " ORDER BY created_at",
            (operation,),
        ).fetchall()
        return rows

    def flag(self, name: str) -> str | None:
        row = self.conn.execute("SELECT value FROM flags WHERE name=?", (name,)).fetchone()
        return None if row is None else str(row["value"])


REQUIRED_TABLES = frozenset({"events", "jobs", "outbox", "flags"})


@contextmanager
def open_readonly(db: Path) -> Generator[ReadOnlyLedger]:
    """Open the control database for reading only. Raises sqlite3.Error for an unreadable file and
    LedgerNotMigrated when a table is missing; never creates, migrates or writes."""
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5.0, isolation_level=None)
    try:
        conn.row_factory = sqlite3.Row
        tables = {str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if not tables >= REQUIRED_TABLES:
            raise LedgerNotMigrated("the control database is not migrated")
        yield ReadOnlyLedger(conn)
    finally:
        conn.close()


# ----------------------------------------------------------------------------- activities


def _refuse(code: str, text: str = "") -> ApplicationError:
    return ApplicationError(f"[{code}] {code_note(text)}".rstrip(), type="StageFailure", non_retryable=True)


class PipelineActivities:
    """The short activities of the workflow. The project root stays here; it never travels in a payload."""

    def __init__(self, root: Path) -> None:
        self.root = root

    @activity.defn(name=LOAD_PLAN)
    async def load_plan(self, req: PipelineRequest) -> PipelinePlan:
        try:
            return await asyncio.to_thread(build_plan, self.root, req)
        except (PipelineSpecError, ValueError, OSError) as exc:
            raise _refuse("spec_invalid", str(exc)) from None

    @activity.defn(name=CHECK_KILL_SWITCH)
    async def check_kill_switch(self) -> bool:
        return await asyncio.to_thread(kill_switch_set, self.root)

    @activity.defn(name=RECORD_OUTCOME)
    async def record_outcome(self, rec: OutcomeRecord) -> bool:
        info = activity.info()
        key = f"{info.workflow_id}:{info.workflow_run_id}:{info.activity_id}"
        return await asyncio.to_thread(record_sync, self.root, rec, key, info.workflow_run_id or "")


def unfinished_workflows(root: Path) -> list[str]:
    """Workflow ids whose latest mirrored run started and has no recorded end (read only)."""
    db = FactoryPaths(root).control_db
    if not db.exists():
        return []
    try:
        with open_readonly(db) as led:
            facts = facts_by_workflow(led)
    except LedgerNotMigrated:
        return []
    return sorted(w for w, f in facts.items() if f.started and f.finished_state is None)


def kill_switch_set(root: Path) -> bool:
    """The activity's read (the ledger the stages use; it is created and migrated when missing)."""
    with Ledger(FactoryPaths(root).ensure().control_db) as led:
        return Budget(led).stopped()


def read_kill_switch(root: Path) -> bool:
    """The bridge's read: read only, never migrates and never waits for a writer (WAL readers do not
    block). A missing database or an unmigrated one has no switch set; an unreadable one raises
    sqlite3.Error, which the bridge treats as 'unknown' (fail safe)."""
    db = FactoryPaths(root).control_db
    if not db.exists():
        return False
    try:
        with open_readonly(db) as led:
            return led.flag(STOP_FLAG) == "1"
    except LedgerNotMigrated:
        return False


def record_sync(root: Path, rec: OutcomeRecord, key: str, run_id: str = "") -> bool:
    with Ledger(FactoryPaths(root).ensure().control_db) as led:
        return mirror_outcome(led, rec, key, run_id)


__all__ = [
    "ACTOR",
    "ENTITY",
    "LedgerNotMigrated",
    "PipelineActivities",
    "ReadOnlyLedger",
    "RunFacts",
    "WorkflowFacts",
    "build_plan",
    "code_digest_of",
    "external_inputs",
    "facts_by_run",
    "facts_by_workflow",
    "input_digest_of",
    "kill_switch_set",
    "mirror_outcome",
    "open_readonly",
    "params_digest_of",
    "read_kill_switch",
    "record_sync",
    "request_for_case",
    "unfinished_workflows",
    "workflow_events",
]
