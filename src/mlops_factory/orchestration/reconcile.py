"""Compare the ledger with the pipeline workflows and classify every discrepancy (J03, ADR-0068 decision 4).

REPORT ONLY. This module reads the ledger (jobs and the mirrored events), lists and describes workflows
and reads their results; it never starts a workflow or a stage, never cancels, signals, terminates or
resets anything, never clears a marker and never writes to the ledger. What to do about a finding is the
controller's or a human's decision (state-machines.md: a retry follows a classified cause, never blindly).

Strictly read only: the control database is opened `mode=ro` (no migration, no WAL checkpoint by us, no
write of any kind; an unmigrated one is refused with `LedgerNotMigrated`), Temporal is only listed,
described and read.

Classes (`Finding.kind`)
- `consistent`       ledger and workflow tell the same story;
- `pending_mirror`   the newest run of a workflow is younger than `MIRROR_GRACE_S` and has not mirrored
                     anything yet (a start, or a resume whose run 1 ended `stopped` in the ledger): not an
                     error. After the grace it is `orphan_workflow`;
- `worker_lost`      the workflow is RUNNING and no worker of this project is alive (record missing or its
                     process gone), or its stage heartbeat is older than `HEARTBEAT_STALE_S`; or the run
                     ended `failed/worker_lost` (the heartbeat timeout after a lost worker). Nothing can
                     advance a running one, and a stage that was running is unfinished (see
                     `heartbeat_age_s`, `orphan_subprocess`). Temporal does not retry the stage
                     (`maximum_attempts=1`); the stage cache's `owner_dead` marker blocks a blind restart;
- `ledger_ahead`     the ledger holds more than the workflow: it recorded an end for THIS run while the
                     workflow still runs, recorded a different end, or knows a workflow Temporal does not;
- `workflow_ahead`   the workflow ended and the ledger did not record it (a lost response, a crash between
                     the activity and the mirror, a terminated workflow);
- `orphan_workflow`  a workflow with no trace in the ledger (after the grace);
- `workflow_task_failing` the workflow's task keeps failing (its pending workflow task has been attempted
                     again and again: a code or payload error): a RUNNING workflow that makes no progress;
- `orphan_ledger_job` a stage job still active in the ledger while no workflow of that case is running.

Ledger facts are keyed by (workflow id, run id): the end of run 1 never describes run 2. A workflow RUNNING
with a live worker, a fresh heartbeat and no ledger end for its run is `consistent`.
"""

from __future__ import annotations

import asyncio
import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import psutil
from temporalio.client import Client, WorkflowExecutionStatus
from temporalio.service import RPCError

from mlops_factory.orchestration import runtime as rt
from mlops_factory.orchestration import worker as wk
from mlops_factory.orchestration.activities import OPERATION_NAME
from mlops_factory.orchestration.ledger import (
    LedgerNotMigrated,
    ReadOnlyLedger,
    RunFacts,
    facts_by_run,
    facts_by_workflow,
    open_readonly,
)
from mlops_factory.orchestration.workflows import MEMO_CASE, MEMO_DIGEST, WORKFLOW_NAME, PipelineResult
from mlops_factory.paths import FactoryPaths

CONSISTENT = "consistent"
WORKER_LOST = "worker_lost"
LEDGER_AHEAD = "ledger_ahead"
WORKFLOW_AHEAD = "workflow_ahead"
ORPHAN_WORKFLOW = "orphan_workflow"
ORPHAN_LEDGER_JOB = "orphan_ledger_job"
PENDING_MIRROR = "pending_mirror"
WORKFLOW_TASK_FAILING = "workflow_task_failing"
KINDS = (
    CONSISTENT,
    PENDING_MIRROR,
    WORKER_LOST,
    LEDGER_AHEAD,
    WORKFLOW_AHEAD,
    ORPHAN_WORKFLOW,
    WORKFLOW_TASK_FAILING,
    ORPHAN_LEDGER_JOB,
)
NOT_ERRORS = (CONSISTENT, PENDING_MIRROR)
MIRROR_GRACE_S = 60.0  # a run younger than this may simply not have mirrored its first event yet
TASK_FAILING_ATTEMPTS = 2  # a pending workflow task on its second attempt has failed at least once
# the stage activity's heartbeat timeout (activities.stage_activity_options): past it Temporal itself would
# time the activity out. Server-side beats are throttled (worker.HEARTBEAT_FLUSH): no shorter bound is safe.
HEARTBEAT_STALE_S = 60.0
ACTIVE_JOB_STATES = ("planned", "reserved", "running")
ALL_WORKFLOWS_QUERY = f'WorkflowType="{WORKFLOW_NAME}"'
ADVICE = "report only: nothing was started, cancelled or changed; the controller or a human decides"


@dataclass(frozen=True)
class Finding:
    kind: str
    subject: str  # "workflow" | "job"
    subject_id: str
    case: str | None
    causes: tuple[str, ...] = ()
    detail: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "subject": self.subject,
            "id": self.subject_id,
            "case": self.case,
            "causes": list(self.causes),
            "detail": dict(self.detail),
        }


@dataclass
class ReconcileReport:
    findings: list[Finding] = field(default_factory=list)
    worker: str = "unknown"

    def of_kind(self, kind: str) -> list[Finding]:
        return [f for f in self.findings if f.kind == kind]

    @property
    def discrepancies(self) -> list[Finding]:
        return [f for f in self.findings if f.kind not in NOT_ERRORS]

    def counts(self) -> dict[str, int]:
        return {k: len(self.of_kind(k)) for k in KINDS}

    def as_dict(self) -> dict[str, Any]:
        return {
            "ok": not self.discrepancies,
            "worker": self.worker,
            "counts": self.counts(),
            "findings": [f.as_dict() for f in self.findings],
            "advice": ADVICE,
        }

    def lines(self) -> list[str]:
        out = []
        for f in self.discrepancies:
            why = ",".join(f.causes)
            out.append(f"{f.subject} {f.subject_id}: {f.kind} ({why})")
        c = self.counts()
        out.append(
            "workflows: "
            + ", ".join(f"{k}={c[k]}" for k in KINDS)
            + " (report only; nothing was restarted or cancelled)"
        )
        return out


def _job_view(ledger: ReadOnlyLedger) -> dict[str, list[dict[str, Any]]]:
    """Active stage jobs by case, with the facts the controller needs to decide."""
    by_case: dict[str, list[dict[str, Any]]] = {}
    for row in ledger.active_stage_jobs(OPERATION_NAME):
        if not row["case_id"]:
            continue
        alive = False
        if row["pid"] is not None:
            try:
                p = psutil.Process(row["pid"])
                alive = row["pid_create_time"] is None or abs(p.create_time() - row["pid_create_time"]) < 0.05
            except psutil.Error:
                alive = False
        by_case.setdefault(row["case_id"], []).append(
            {"job_id": row["job_id"], "state": row["state"], "process_alive": alive}
        )
    return by_case


async def _latest_runs(client: Client) -> dict[str, Any]:
    """The newest run of each pipeline workflow id."""
    latest: dict[str, Any] = {}
    floor = datetime.min.replace(tzinfo=UTC)
    async for wf in client.list_workflows(ALL_WORKFLOWS_QUERY):
        cur = latest.get(wf.id)
        if cur is None or (wf.start_time or floor) > (cur.start_time or floor):
            latest[wf.id] = wf
    return latest


def _pending(described: Any, now: datetime) -> dict[str, Any]:
    """Pending activity and workflow-task facts of a running workflow (read only). Ages are measured
    against `now`, which the caller injects (tests use a fixed clock)."""
    out: dict[str, Any] = {}
    for p in described.raw_description.pending_activities:
        out["pending_activity"] = p.activity_type.name.rsplit(".", 1)[-1]
        if p.HasField("last_heartbeat_time"):
            beat = p.last_heartbeat_time.ToDatetime(tzinfo=UTC)
            out["heartbeat_age_s"] = round(max(0.0, (now - beat).total_seconds()), 1)
        elif p.HasField("last_started_time"):  # it never sent a beat: measure from its start
            began = p.last_started_time.ToDatetime(tzinfo=UTC)
            out["heartbeat_age_s"] = round(max(0.0, (now - began).total_seconds()), 1)
            out["heartbeat_never"] = True
        break
    raw = described.raw_description
    if raw.HasField("pending_workflow_task"):
        out["workflow_task_attempt"] = int(raw.pending_workflow_task.attempt)
    return out


async def reconcile_workflows(root: Path, client: Client, *, now: datetime | None = None) -> ReconcileReport:
    """Classify every pipeline workflow and every active stage job. Strictly read only (module docstring).

    Raises sqlite3.Error for an unreadable ledger and LedgerNotMigrated for an unmigrated one (the caller
    reports it; nothing is guessed)."""
    now = now or datetime.now(UTC)
    paths = FactoryPaths(root)
    by_run: dict[tuple[str, str], RunFacts] = {}
    latest: dict[str, Any] = {}
    jobs: dict[str, list[dict[str, Any]]] = {}
    if paths.control_db.exists():
        with open_readonly(paths.control_db) as led:
            by_run = facts_by_run(led)
            latest = facts_by_workflow(led)
            jobs = _job_view(led)
    alive = wk.worker_alive(paths.factory)
    report = ReconcileReport(worker="alive" if alive else "not_running")
    runs = await _latest_runs(client)
    running_cases: set[str] = set()

    for wid, wf in sorted(runs.items()):
        fact = by_run.get((wid, wf.run_id))  # THIS run's facts, never an earlier run's
        earlier = latest.get(wid)
        status = wf.status
        described = await client.get_workflow_handle(wid, run_id=wf.run_id).describe()
        memo_doc = dict(await described.memo())
        case = memo_doc.get(MEMO_CASE) or (fact.case if fact else (earlier.case if earlier else None))
        case = case if isinstance(case, str) else None
        detail: dict[str, Any] = {"status": status.name if status else "UNKNOWN", "worker": report.worker}
        if memo_doc.get(MEMO_DIGEST):
            detail["request_digest"] = memo_doc[MEMO_DIGEST]
        if case and case in jobs:
            detail["jobs"] = jobs[case]

        if status == WorkflowExecutionStatus.RUNNING:
            if case:
                running_cases.add(case)
            detail.update(_pending(described, now))
            hb = detail.get("heartbeat_age_s")
            stale = isinstance(hb, float) and hb > HEARTBEAT_STALE_S
            young = wf.start_time is not None and (now - wf.start_time) < timedelta(seconds=MIRROR_GRACE_S)
            lost: list[str] = []
            if not alive:
                lost.append("worker_not_alive")
            if stale:
                lost.append("heartbeat_stale")
            if lost and any(j["process_alive"] for j in jobs.get(case or "", [])):
                lost.append("orphan_subprocess")
            if detail.get("workflow_task_attempt", 0) >= TASK_FAILING_ATTEMPTS:
                report.findings.append(
                    Finding(WORKFLOW_TASK_FAILING, "workflow", wid, case, ("workflow_task_retrying",), detail)
                )
            elif fact is None or not fact.started:
                if earlier is not None:
                    detail["earlier_run_ledger_state"] = earlier.finished_state or "unfinished"
                if young and lost:  # a dead worker is worth saying even before the first mirror
                    causes = (*lost, "pending_mirror")
                    report.findings.append(Finding(WORKER_LOST, "workflow", wid, case, causes, detail))
                elif young:
                    report.findings.append(
                        Finding(PENDING_MIRROR, "workflow", wid, case, ("within_grace",), detail)
                    )
                else:
                    causes = ("no_ledger_record", *lost)
                    report.findings.append(Finding(ORPHAN_WORKFLOW, "workflow", wid, case, causes, detail))
            elif fact.finished_state is not None:
                detail["ledger_state"] = fact.finished_state
                report.findings.append(
                    Finding(LEDGER_AHEAD, "workflow", wid, case, ("ledger_recorded_end",), detail)
                )
            elif lost:
                report.findings.append(Finding(WORKER_LOST, "workflow", wid, case, tuple(lost), detail))
            else:
                report.findings.append(Finding(CONSISTENT, "workflow", wid, case, (), detail))
            continue

        state: str | None = None
        reason: str | None = None
        if status == WorkflowExecutionStatus.COMPLETED:
            try:
                res = await client.get_workflow_handle(
                    wid, run_id=wf.run_id, result_type=PipelineResult
                ).result(follow_runs=False)
                state, reason = res.state, res.reason
            except (RPCError, ValueError):
                state = None
        if fact is None or fact.finished_state is None:
            if fact is None:
                cause = "no_ledger_record"
            elif state is not None:
                cause = "ledger_missing_end"
            else:
                cause = f"workflow_ended_{(status.name if status else 'unknown').lower()}"
            if state is not None:
                detail["workflow_state"] = state
            report.findings.append(Finding(WORKFLOW_AHEAD, "workflow", wid, case, (cause,), detail))
        elif state is not None and fact.finished_state != state:
            detail.update(ledger_state=fact.finished_state, workflow_state=state)
            report.findings.append(Finding(LEDGER_AHEAD, "workflow", wid, case, ("state_mismatch",), detail))
        elif state == "failed" and reason == "worker_lost":
            detail["workflow_state"] = state
            report.findings.append(
                Finding(WORKER_LOST, "workflow", wid, case, ("heartbeat_timeout_after_worker_loss",), detail)
            )
        else:
            report.findings.append(Finding(CONSISTENT, "workflow", wid, case, (), detail))

    for wid, summary in sorted(latest.items()):
        if wid not in runs and summary.started and summary.finished_state is None:
            report.findings.append(
                Finding(
                    LEDGER_AHEAD,
                    "workflow",
                    wid,
                    summary.case,
                    ("workflow_missing",),
                    {"worker": report.worker, "stages": dict(summary.stages)},
                )
            )
    for case, items in sorted(jobs.items()):
        if case in running_cases:
            continue
        for item in items:
            report.findings.append(
                Finding(
                    ORPHAN_LEDGER_JOB,
                    "job",
                    item["job_id"],
                    case,
                    ("no_running_workflow", *(("process_alive",) if item["process_alive"] else ())),
                    {"state": item["state"], "worker": report.worker},
                )
            )
    return report


def temporal_address(root: Path) -> str | None:
    """The supervised server's address when it is running (J01), else None. Starts nothing."""
    handle = rt.read_state(rt.layout_for(FactoryPaths(root).factory))
    if handle is None or rt.ownership(handle) != rt.OWNED:
        return None
    return handle.address


async def _reconcile_at(root: Path, address: str) -> ReconcileReport:
    client = await wk.connect(address)
    return await reconcile_workflows(root, client)


def reconcile_for_cli(root: Path, *, timeout_s: float = 30.0) -> list[str]:
    """Lines for `factory reconcile`: the workflow discrepancies, or why they were not checked. Report only;
    never raises for an unreachable server (that is a line, not a crash)."""
    address = temporal_address(root)
    if address is None:
        return ["workflows: not checked (no supervised Temporal server is running)"]
    try:
        report = asyncio.run(asyncio.wait_for(_reconcile_at(root, address), timeout_s))
    except LedgerNotMigrated:
        return ["workflows: not checked (ledger needs migration; reconcile never migrates)"]
    except sqlite3.Error as exc:
        return [f"workflows: not checked (ledger unreadable: {type(exc).__name__})"]
    except (RPCError, OSError, TimeoutError, RuntimeError) as exc:
        return [f"workflows: not checked ({type(exc).__name__})"]
    return report.lines()


__all__ = [
    "ADVICE",
    "KINDS",
    "Finding",
    "ReconcileReport",
    "reconcile_for_cli",
    "reconcile_workflows",
    "temporal_address",
]
