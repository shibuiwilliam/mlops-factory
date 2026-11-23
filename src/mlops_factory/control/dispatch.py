"""Outbox dispatcher, reconciliation and restart recovery (W04).

Submission (each step idempotent, so a crash between steps is resumable):
  1. `submit_job` (idempotency key)                      -> job `planned`
  2. `Budget.reserve` (key `job:<job_id>`)                -> hold
  3. one transaction: `planned -> reserved` + outbox `spawn`
Dispatch: the job token is persisted *before* the child is spawned; the child
writes `started` first; pid + start time are recorded after spawn.
Completion: an op that declares a result manifest writes outputs and then
`out/result.json` (atomic rename) with file digests. Only a manifest whose
digests verify can make a job `succeeded`; partial outputs are quarantined.

Reconciliation after any crash (never blind re-execution):
  - planned without reservation        -> finish steps 2-3
  - reserved, token set, process alive  -> adopt (pid, start time) and supervise
  - reserved, token set, `started` seen -> `lost` (it ran; we do not know how far)
  - reserved, never started             -> dispatch (exactly one logical job)
  - running, owned process alive        -> adopt and supervise by polling
  - running, process gone, valid result -> `succeeded`; otherwise `lost`
  - terminal with an unsettled hold     -> settle (or release if it never ran)
These give one logical result per job on a single host from at-least-once
notifications; they are not a distributed exactly-once guarantee.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import psutil

from mlops_factory.control.budget import Budget, BudgetDenied
from mlops_factory.control.crash import crash_point
from mlops_factory.control.db import write_tx
from mlops_factory.control.executor import Executor, Limits, is_owned, verify_result
from mlops_factory.control.ledger import TERMINAL, Job, LateResultRejected, Ledger, StaleVersion

LEASE_NAME = "dispatcher"


class LeaseHeld(RuntimeError):
    pass


@dataclass
class Report:
    actions: list[tuple[str, str]] = field(default_factory=list)

    def add(self, job_id: str, action: str) -> None:
        self.actions.append((job_id, action))


class Controller:
    def __init__(
        self,
        ledger: Ledger,
        budget: Budget,
        executor: Executor,
        *,
        owner: str = "dispatcher",
        lease_seconds: float = 30.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.ledger = ledger
        self.budget = budget
        self.executor = executor
        self.owner = owner
        self.lease_seconds = lease_seconds
        self.clock = clock

    # ------------------------------------------------------------------ lease

    def acquire_lease(self) -> None:
        me = psutil.Process(os.getpid())
        now = self.clock()
        with write_tx(self.ledger.conn):
            row = self.ledger.conn.execute("SELECT * FROM leases WHERE name=?", (LEASE_NAME,)).fetchone()
            if row is not None and row["pid"] != me.pid:
                alive = False
                try:
                    alive = abs(psutil.Process(row["pid"]).create_time() - row["pid_create_time"]) < 0.05
                except psutil.Error:
                    alive = False
                # review fix: a live holder keeps the lease even past its expiry (long supervision);
                # expiry only lets a successor proceed once the holder process is gone
                if alive:
                    raise LeaseHeld(f"dispatcher lease held by {row['owner']} (pid {row['pid']})")
            self.ledger.conn.execute(
                "INSERT INTO leases(name, owner, pid, pid_create_time, expires_at, updated_at)"
                " VALUES (?,?,?,?,?,?)"
                " ON CONFLICT(name) DO UPDATE SET owner=excluded.owner, pid=excluded.pid,"
                " pid_create_time=excluded.pid_create_time, expires_at=excluded.expires_at,"
                " updated_at=excluded.updated_at",
                (
                    LEASE_NAME,
                    self.owner,
                    me.pid,
                    me.create_time(),
                    now + self.lease_seconds,
                    self.ledger.now(),
                ),
            )

    def release_lease(self) -> None:
        with write_tx(self.ledger.conn):
            self.ledger.conn.execute("DELETE FROM leases WHERE name=? AND pid=?", (LEASE_NAME, os.getpid()))

    # ------------------------------------------------------------------ submission

    def submit(
        self,
        operation: str,
        key: str,
        payload: dict[str, Any],
        *,
        scopes: list[str],
        amounts: dict[str, float],
        actor: str,
        case_id: str | None = None,
        request_id: str | None = None,
        trial_key: str | None = None,
    ) -> Job:
        # review fix: validate the operation and its arguments before anything is recorded,
        # so a bad payload can never sit at the head of the outbox and block later jobs
        op = self.executor.operations.get(operation)
        if op is None:
            raise ValueError(f"operation {operation!r} is not registered")
        op.argv(payload, "validation-token", self.executor.job_dir("validation"))
        job, _ = self.ledger.submit_job(
            operation, key, payload, actor=actor, case_id=case_id, request_id=request_id, trial_key=trial_key
        )
        if job.state != "planned":
            return job  # resubmission of an existing job: same logical job
        return self._reserve_and_enqueue(job, scopes, amounts, actor)

    def _reserve_and_enqueue(self, job: Job, scopes: list[str], amounts: dict[str, float], actor: str) -> Job:
        try:
            res = self.budget.reserve(
                scopes, amounts, key=f"job:{job.job_id}", actor=actor, job_id=job.job_id
            )
        except BudgetDenied as exc:
            self.ledger.transition(
                job.job_id,
                "failed",
                expected_version=job.version,
                actor=actor,
                reason=f"admission refused: {exc}",
                failure_class="policy_denied",
            )
            raise
        with write_tx(self.ledger.conn):
            cur = self.ledger.get_job(job.job_id)
            if cur.state != "planned":
                return cur
            job2 = self.ledger._transition_in_tx(
                job.job_id,
                "reserved",
                expected_version=cur.version,
                actor=actor,
                reason="budget reserved",
                reservation_id=res.reservation_id,
            )
            self.ledger.outbox_put("spawn", job.job_id, {"scopes": scopes, "amounts": amounts})
        crash_point("after_reserve")
        return job2

    # ------------------------------------------------------------------ dispatch

    def dispatch_pending(self, limits: Limits) -> Report:
        """Spawn queued jobs one at a time (training concurrency 1) and supervise each to the end."""
        rep = Report()
        for item in self.ledger.outbox_pending("spawn"):
            job = self.ledger.get_job(item["entity_id"])
            if job.state != "reserved":
                self.ledger.outbox_done(item["id"])
                continue
            if job.job_token is not None:
                rep.add(job.job_id, "skipped: token already set, reconcile first")
                continue
            if self.budget.stopped():
                rep.add(job.job_id, "held: kill switch active")
                continue
            try:
                _job, proc = self.executor.start(job.job_id)
            except (ValueError, RuntimeError) as exc:
                # the job can never start: fail it, free its hold, and keep the queue moving
                cur = self.ledger.get_job(job.job_id)
                if cur.state == "reserved":
                    self.ledger.transition(
                        job.job_id,
                        "failed",
                        expected_version=cur.version,
                        actor=self.owner,
                        reason=f"could not start: {exc}",
                        failure_class="policy_denied",
                    )
                    if cur.reservation_id:
                        self.budget.release(cur.reservation_id, actor=self.owner, reason="could not start")
                self.ledger.outbox_done(item["id"])
                rep.add(job.job_id, f"failed to start: {exc}")
                continue
            self.ledger.outbox_done(item["id"])
            out = self.executor.supervise(job.job_id, proc, limits)
            crash_point("after_finish")
            self._settle(self.ledger.get_job(job.job_id), out.resources)
            rep.add(job.job_id, out.state)
        return rep

    def _settle(self, job: Job, resources: dict[str, float] | None = None) -> None:
        if not job.reservation_id or self.budget.state(job.reservation_id) != "reserved":
            return
        if job.state == "cancelled" and job.pid is None:
            self.budget.release(job.reservation_id, actor=self.owner, reason="never ran")
            return
        row = self.ledger.conn.execute(
            "SELECT amounts_json FROM reservations WHERE reservation_id=?", (job.reservation_id,)
        ).fetchone()
        held = json.loads(row["amounts_json"])
        actual = dict(held)
        if resources and "wall_seconds" in held and "wall_seconds" in resources:
            actual["wall_seconds"] = min(float(resources["wall_seconds"]), float(held["wall_seconds"]))
        self.budget.settle(job.reservation_id, actual, actor=self.owner)

    # ------------------------------------------------------------------ reconciliation

    def reconcile(self, limits: Limits | None = None) -> Report:
        rep = Report()
        limits = limits or Limits.for_profile(self.executor.profile)
        for job in self.ledger.jobs(states=("planned", "reserved", "running")):
            try:
                self._reconcile_one(job, limits, rep)
            except (StaleVersion, LateResultRejected):
                rep.add(job.job_id, "raced; will be retried")
            except Exception as exc:  # noqa: BLE001 - one bad job must not abort the whole pass
                rep.add(job.job_id, f"error: {type(exc).__name__}: {exc}"[:300])
        for job in self.ledger.jobs(states=(*tuple(TERMINAL), "lost")):
            if (
                job.reservation_id
                and self.budget.state(job.reservation_id) == "reserved"
                and job.state != "lost"
            ):
                self._settle(job)
                rep.add(job.job_id, "settled")
        return rep

    def _started_marker(self, job: Job) -> bool:
        return (self.executor.job_dir(job.job_id) / "started").exists()

    def _find_by_token(self, token: str) -> psutil.Process | None:
        for p in psutil.process_iter(["cmdline"]):
            try:
                if token in (p.info["cmdline"] or []):
                    return p
            except psutil.Error:
                continue
        return None

    def _reconcile_one(self, job: Job, limits: Limits, rep: Report) -> None:
        if job.state == "planned":
            item = self.ledger.conn.execute(
                "SELECT amounts_json FROM reservations WHERE job_id=?", (job.job_id,)
            ).fetchone()
            if item is not None:
                payload_scopes = [
                    r["scope"]
                    for r in self.ledger.conn.execute(
                        "SELECT s.scope FROM reservation_scopes s JOIN reservations r USING(reservation_id)"
                        " WHERE r.job_id=?",
                        (job.job_id,),
                    )
                ]
                self._reserve_and_enqueue(job, payload_scopes, json.loads(item["amounts_json"]), self.owner)
                rep.add(job.job_id, "completed reservation and enqueued")
            return
        if job.state == "reserved":
            if job.job_token is None:
                rep.add(job.job_id, "queued (never started)")
                return
            proc = self._find_by_token(job.job_token)
            if proc is not None:
                job = self.ledger.transition(
                    job.job_id,
                    "running",
                    expected_version=job.version,
                    actor=self.owner,
                    reason="adopted after crash (spawned, not recorded)",
                    pid=proc.pid,
                    pid_create_time=proc.create_time(),
                )
                self._mark_outbox_done(job.job_id)
                rep.add(job.job_id, "adopted")
                self._supervise_adopted(job, limits, rep)
                return
            if self._started_marker(job):
                self.ledger.transition(
                    job.job_id,
                    "lost",
                    expected_version=job.version,
                    actor=self.owner,
                    reason="started but no process and no record of the end",
                    failure_class="lost",
                )
                self.executor.quarantine(job.job_id, "lost before completion was recorded")
                self._mark_outbox_done(job.job_id)
                rep.add(job.job_id, "lost")
                return
            # the token was written but the spawn never happened: clear it and requeue
            self.ledger.update_fields(
                job.job_id, expected_version=job.version, actor=self.owner, job_token=None
            )
            rep.add(job.job_id, "requeued (spawn never happened)")
            return
        # running
        if job.pid is not None and is_owned(job.pid, job.pid_create_time, job.job_token):
            rep.add(job.job_id, "adopted")
            self._supervise_adopted(job, limits, rep)
            return
        self._conclude_without_process(job, rep)

    def _mark_outbox_done(self, job_id: str) -> None:
        for item in self.ledger.outbox_pending("spawn"):
            if item["entity_id"] == job_id:
                self.ledger.outbox_done(item["id"])

    def _supervise_adopted(self, job: Job, limits: Limits, rep: Report) -> None:
        """We are not the parent of an adopted process: poll it with the same limits as a
        supervised child (review fix: RSS, log, output, heartbeat and the kill switch were
        unchecked and the wall clock restarted at adoption)."""
        assert job.pid is not None
        from mlops_factory.control.executor import dir_bytes, tree, tree_rss

        try:
            proc = psutil.Process(job.pid)
            started = proc.create_time()
        except psutil.Error:
            proc, started = None, time.time()
        job_dir = self.executor.job_dir(job.job_id)
        op = self.executor.operations.get(job.operation)
        while proc is not None and proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE:
            why = None
            log = job_dir / "job.log"
            if time.time() - started > limits.wall_seconds:
                why = "adopted job exceeded its wall time (measured from process start)"
            elif self.ledger.get_job(job.job_id).cancel_requested or self.budget.stopped():
                why = "adopted job cancelled or kill switch"
            elif tree_rss(tree(job.pid)) > limits.rss_bytes:
                why = "adopted job exceeded its RSS cap"
            elif log.exists() and log.stat().st_size > limits.log_bytes:
                why = "adopted job exceeded its log cap"
            elif dir_bytes(job_dir / "out") > limits.output_bytes:
                why = "adopted job exceeded its output cap"
            elif op is not None and op.needs_heartbeat and limits.heartbeat_timeout:
                hb = job_dir / "heartbeat"
                if hb.exists() and time.time() - hb.stat().st_mtime > limits.heartbeat_timeout:
                    why = "adopted job stopped sending heartbeats"
            if why:
                self.executor.stop_job(job.job_id, reason=why)
                rep.add(job.job_id, self.ledger.get_job(job.job_id).state)
                return
            time.sleep(limits.poll_seconds)
        self._conclude_without_process(self.ledger.get_job(job.job_id), rep)

    def _conclude_without_process(self, job: Job, rep: Report) -> None:
        if job.state in TERMINAL:
            return
        ok, why = verify_result(self.executor.job_dir(job.job_id) / "out")
        if ok:
            j = self.ledger.transition(
                job.job_id,
                "succeeded",
                expected_version=job.version,
                actor=self.owner,
                reason=f"completed while unobserved; {why}",
                result_json={"recovered": True, "verification": why},
            )
            self._settle(j)
            rep.add(job.job_id, "succeeded (verified result)")
        else:
            self.ledger.transition(
                job.job_id,
                "lost",
                expected_version=job.version,
                actor=self.owner,
                reason=f"process gone, {why}; not re-run automatically",
                failure_class="lost",
            )
            self.executor.quarantine(job.job_id, f"lost: {why}")
            rep.add(job.job_id, "lost")
