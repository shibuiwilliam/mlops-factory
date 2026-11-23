"""The `run_stage` activity: one pipeline stage in a supervised subprocess (J02, ADR-0068 decisions 1, 5, 9).

`run_stage_sync` is the pure-Python core; `StageActivities.run_stage` is the Temporal activity around it.

One delivery does, in this order:
1. load the case spec and params, take the per-case file lock (`pipeline-<case>.lock`, the one the DVC
   runner uses, so a case has one updater at a time), compute the stage cache key (code, declared params,
   inputs, declared outputs, numerics environment);
2. cache lookup: a HIT returns at once and is never a new run (`trained` stays false);
3. refuse to start when an earlier delivery of this stage left an in-progress marker: `owner_dead` (the
   worker was killed), `failed_unrecorded` (an exception between marker and outcome) or
   `previous_attempt_unresolved`. The activity never restarts a stage on its own (W03, W04); the
   controller decides, and releases the stage with the audited `StageCache.clear_marker(stage, reason)`;
4. create the ledger job (idempotency key = case, stage, cache key, attempt, so a re-delivery of a
   failed or cancelled attempt does not run again; the controller owns the attempt number), reserve the
   wall-time budget when `budget_scopes` are given, and start the child through the supervised
   `Executor` (wall time and RSS limits from the profile, own process group, SIGTERM, grace, SIGKILL);
5. on cancellation the executor signals the whole process group; the stage's partial outputs are moved
   to `.factory/quarantine/<job>`; the hold is settled (charged when the child ran, released when it
   never started) through the existing `Budget` API;
6. after the child ended (any outcome) every process that still carries the job token in its environment
   is terminated (SIGTERM, grace, SIGKILL): this reaches a grandchild that called `setsid()` and
   double-forked, which the executor's process-group signal cannot (control/executor.py is protected and
   unchanged; a process that scrubbed the token from its environment is still out of reach);
7. on success the key inputs are recomputed; only when they equal the pre-run key are the outputs
   digested and recorded. A params or input edit during the run is `inputs_changed_during_run`: the
   outputs stay but no cache entry is written.

Any exception between the marker and the recorded outcome terminates the child and its token
processes (best effort), settles or releases the hold, and rewrites the marker as `failed_unrecorded`
before it propagates.

The activity is never retried by Temporal (`STAGE_RETRY_POLICY`, `maximum_attempts=1`): a retry is the
controller's decision on budget and state (state-machines.md).

For J03: every `workflow.execute_activity` / `start_activity` in `src/mlops_factory/orchestration/` must
pass `retry_policy=` or spread `**stage_activity_options(profile)`; `tests/unit/test_j02_activities.py`
parses the sources and fails otherwise. Nothing here imports torch; the stage subprocess handles its own
imports.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
import shutil
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from subprocess import Popen
from typing import Any

import psutil
from filelock import FileLock, Timeout
from temporalio import activity
from temporalio.common import RetryPolicy
from temporalio.workflow import ActivityCancellationType

from mlops_factory.contracts.pipeline_spec import PipelineSpec, PipelineSpecError
from mlops_factory.control.budget import Budget, BudgetDenied
from mlops_factory.control.executor import Executor, Limits, Operation, Outcome
from mlops_factory.control.ledger import Ledger, LedgerError
from mlops_factory.orchestration import stagecache as sc
from mlops_factory.orchestration.payloads import (
    ProfileName,
    StageHeartbeat,
    StageRequest,
    StageResult,
    code_note,
)
from mlops_factory.orchestration.spec import load_params_doc, load_spec, params_path
from mlops_factory.orchestration.stagecache import RunKind, StageCache, StageCacheError
from mlops_factory.paths import FactoryPaths
from mlops_factory.profiles import get_profile

RUN_STAGE_ACTIVITY = "factory.pipeline.run_stage"
OPERATION_NAME = "pipeline.stage"
STAGE_RETRY_POLICY = RetryPolicy(maximum_attempts=1)
ACTOR = "stage-activity"
HEARTBEAT_SECONDS = 5.0

# What control/executor.py's `terminate` waits for after the group signal (its own constants, mirrored
# here so the cleanup timeout is computed from them rather than guessed): `proc.wait(grace)`,
# `wait_procs(descendants, 0.5)`, `wait_procs(alive, grace)` and the final `proc.wait(timeout=30)`.
EXECUTOR_DESCENDANT_WAIT_SECONDS = 0.5
EXECUTOR_FINAL_REAP_SECONDS = 30.0
WATCHER_JOIN_SECONDS = 5.0
CLEANUP_SLACK_SECONDS = 15.0  # process scan, quarantine move, ledger writes, settlement

# reason codes (stable strings; payloads.Reason is the closed vocabulary and validates them)
EXECUTED = "executed"
CACHE_HIT = "cache_hit"
UNKNOWN_STAGE = "unknown_stage"
SPEC_INVALID = "spec_invalid"
PARAMS_MISSING = "params_missing"
INPUT_MISSING = "input_missing"
PIPELINE_BUSY = "pipeline_busy"
PREVIOUS_UNRESOLVED = "previous_attempt_unresolved"
ALREADY_ATTEMPTED = "already_attempted"
BUDGET_DENIED = "budget_denied"
KILL_SWITCH = "kill_switch"
START_FAILED = "start_failed"
CANCELLED = "cancelled"
CANCELLED_BEFORE_START = "cancelled_before_start"
TIMEOUT = "timeout"
RESOURCE_LIMIT = "resource_limit"
DEVICE_ERROR = "device_error"
NOT_IMPLEMENTED = "not_implemented"
STAGE_FAILED = "stage_failed"
OUTPUT_MISSING = "output_missing"
OWNER_DEAD = "owner_dead"
FAILED_UNRECORDED = "failed_unrecorded"
CACHE_RECORD_FAILED = "cache_record_failed"
INPUTS_CHANGED = "inputs_changed"
INTERNAL_ERROR = "internal_error"

_SAFE_ID = re.compile(r"^[a-z0-9]+(-[a-z0-9]+){0,7}$")


def worst_case_cleanup_seconds(limits: Limits) -> float:
    """How long the cancellation cleanup can take at most, from the grace period and the executor's own
    waits: the executor's TERM, grace, KILL sequence, then our token-process sweep (TERM, grace, KILL),
    one poll interval to notice the cancel, the watcher join, and some slack."""
    g = limits.grace_seconds
    executor = g + EXECUTOR_DESCENDANT_WAIT_SECONDS + g + EXECUTOR_FINAL_REAP_SECONDS
    sweep = g + g
    return limits.poll_seconds + executor + sweep + WATCHER_JOIN_SECONDS + CLEANUP_SLACK_SECONDS


class StageOperation(Operation):
    """`python -m mlops_factory.pipelines.stage <stage> --case <case>` under the supervisor.

    The base `Operation` starts children with `python -I`, which ignores `PYTHONHASHSEED`; the DVC runner
    set it to 0 and some stages depend on it for byte-identical outputs, so this runs `-s -P` instead
    (no user site, no cwd on `sys.path`). The environment is still the executor's allowlist."""

    def argv(self, payload: Mapping[str, Any], token: str, job_dir: Path) -> list[str]:
        out = super().argv(payload, token, job_dir)
        if out[1] != "-I":  # pragma: no cover - guards a change of the base class
            raise RuntimeError("unexpected executor argv layout")
        return [out[0], "-s", "-P", *out[2:]]


STAGE_OPERATION = StageOperation("mlops_factory.pipelines.stage", frozenset({"case"}))


@dataclass(frozen=True)
class ChildOverride:
    """Test seam: run another registered child behaviour instead of the stage process. Everything else
    (lock, cache, ledger, budget, supervision, quarantine) is the production path."""

    operation: Operation
    payload: Mapping[str, Any]


def stage_activity_options(profile_name: str = "lite") -> dict[str, Any]:
    """Keyword arguments for `workflow.execute_activity` (J03): never retried, the workflow waits for the
    cancellation cleanup (kill, quarantine, settlement) to complete."""
    profile = get_profile(profile_name)
    limits = Limits.for_profile(profile)
    return {
        "start_to_close_timeout": timedelta(
            seconds=profile.max_trial_minutes * 60 + worst_case_cleanup_seconds(limits)
        ),
        "heartbeat_timeout": timedelta(seconds=60),
        "retry_policy": STAGE_RETRY_POLICY,
        "cancellation_type": ActivityCancellationType.WAIT_CANCELLATION_COMPLETED,
    }


def _safe_job_id(value: object) -> str | None:
    return value if isinstance(value, str) and len(value) <= 64 and _SAFE_ID.match(value) else None


def _result(req: StageRequest, status: str, reason: str, **kw: Any) -> StageResult:
    note = code_note(kw.pop("note", ""))
    return StageResult(
        case=req.case,
        stage=req.stage,
        status=status,  # type: ignore[arg-type]
        reason=reason,  # type: ignore[arg-type]
        trained=status == "ran" and req.stage == "train",
        note=note,
        **kw,
    )


def _failure_reason(outcome: Outcome) -> str:
    if outcome.state == "cancelled":
        return CANCELLED
    return {
        "timeout": TIMEOUT,
        "compute_resource": RESOURCE_LIMIT,
        "device_error": DEVICE_ERROR,
    }.get(outcome.failure_class or "", NOT_IMPLEMENTED if outcome.exit_code == 69 else STAGE_FAILED)


def _quarantine_outputs(
    executor: Executor, root: Path, job_id: str, outputs: list[str], reason: str
) -> str | None:
    """Move the stage's (partial) outputs into the job's `out/` and quarantine it with the executor's
    own routine, so there is one quarantine format."""
    out_dir = executor.job_dir(job_id) / "out"
    moved = False
    for rel in outputs:
        src = root / rel
        if src.exists() or src.is_symlink():
            dst = out_dir / "outputs" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            moved = True
    return executor.quarantine(job_id, reason) if moved else None


def _close_hold(
    ledger: Ledger,
    budget: Budget,
    reservation_id: str | None,
    held: float,
    outcome: Outcome | None,
    job_id: str,
) -> str:
    """Settle (the child ran) or release (it never started) the wall-time hold. Idempotent."""
    if reservation_id is None:
        return "none"
    if budget.state(reservation_id) != "reserved":
        return "settled" if budget.state(reservation_id) == "committed" else "released"
    ran = ledger.get_job(job_id).pid is not None
    if not ran:
        budget.release(reservation_id, actor=ACTOR, reason="stage never started")
        return "released"
    wall = float(outcome.resources.get("wall_seconds", held)) if outcome else held
    budget.settle(reservation_id, {"wall_seconds": min(wall, held)}, actor=ACTOR)
    return "settled"


def reap_token_processes(token: str | None, grace: float) -> int:
    """Terminate every process whose environment carries the job token (SIGTERM, `grace`, SIGKILL).
    Reaches a grandchild that called `setsid()` and double-forked. Returns how many were found."""
    procs = sc.processes_with_token(token)
    if not procs:
        return 0
    for p in procs:
        with contextlib.suppress(psutil.Error):
            p.terminate()
    _gone, alive = psutil.wait_procs(procs, timeout=grace)
    for p in alive:
        with contextlib.suppress(psutil.Error):
            p.kill()
    if alive:
        psutil.wait_procs(alive, timeout=grace)
    return len(procs)


@dataclass
class _Ctx:
    """What an abort needs to clean up after an exception between the marker and the outcome."""

    ledger: Ledger | None = None
    budget: Budget | None = None
    executor: Executor | None = None
    proc: Popen[bytes] | None = None
    job_id: str | None = None
    token: str | None = None
    reservation_id: str | None = None
    held: float = 0.0


def _abort(ctx: _Ctx, cache: StageCache, stage: str, grace: float) -> None:
    """Best effort, each step on its own: stop the child, sweep its token processes, close the ledger
    job and the hold, and rewrite the marker as `failed_unrecorded`. Never raises."""
    if ctx.proc is not None and ctx.executor is not None and ctx.ledger is not None and ctx.job_id:
        with contextlib.suppress(Exception):
            if ctx.proc.poll() is None:
                ctx.executor.terminate(ctx.ledger.get_job(ctx.job_id), grace, ctx.proc)
    with contextlib.suppress(Exception):
        reap_token_processes(ctx.token, grace)
    if ctx.ledger is not None and ctx.job_id:
        with contextlib.suppress(Exception):
            job = ctx.ledger.get_job(ctx.job_id)
            if job.state not in ("succeeded", "failed", "cancelled"):
                ctx.ledger.transition(
                    ctx.job_id,
                    "failed",
                    expected_version=job.version,
                    actor=ACTOR,
                    reason="internal error before the outcome was recorded",
                    failure_class="implementation_bug",
                )
        if ctx.budget is not None:
            with contextlib.suppress(Exception):
                _close_hold(ctx.ledger, ctx.budget, ctx.reservation_id, ctx.held, None, ctx.job_id)
    with contextlib.suppress(Exception):
        cache.resolve(stage, INTERNAL_ERROR)


def _blocked(req: StageRequest, key: str, miss: str, status: sc.MarkerStatus) -> StageResult:
    doc = status.doc or {}
    jid = _safe_job_id(doc.get("job_id"))
    reason, note = {
        sc.LIVE: (PREVIOUS_UNRESOLVED, "owner_live"),
        sc.OWNER_DEAD: (OWNER_DEAD, "worker_died"),
        sc.FAILED_UNRECORDED: (FAILED_UNRECORDED, str(doc.get("reason") or "")),
    }.get(status.state, (PREVIOUS_UNRESOLVED, "marker_unreadable"))
    return _result(
        req,
        "failed",
        reason,
        cache_key=key,
        miss_reason=miss,
        job_id=jid,
        note=note,  # type: ignore[arg-type]
    )


def run_stage_sync(
    root: Path,
    req: StageRequest,
    *,
    cancel_event: threading.Event | None = None,
    limits: Limits | None = None,
    child: ChildOverride | None = None,
) -> StageResult:
    paths = FactoryPaths(root).ensure()
    profile = get_profile(req.profile)
    limits = limits or Limits.for_profile(profile)
    threads = dict(profile.thread_env)

    # ---- 1. spec, params, stage
    try:
        if not params_path(root, req.case).is_file():
            return _result(req, "failed", PARAMS_MISSING, note="params file is missing")
        spec = load_spec(root, req.case)
        stage = next((s for s in spec.stages if s.name == req.stage), None)
        if stage is None:
            return _result(req, "failed", UNKNOWN_STAGE, note="stage not in spec")
        params_doc = load_params_doc(root, req.case)
        cache = StageCache(root, req.case)
    except (PipelineSpecError, StageCacheError, ValueError) as exc:
        note = str(exc) if isinstance(exc, PipelineSpecError) else "spec could not be loaded"
        return _result(req, "failed", SPEC_INVALID, note=note)

    lock = FileLock(str(paths.locks / f"pipeline-{req.case}.lock"))
    try:
        lock.acquire(timeout=0)
    except Timeout:
        return _result(req, "failed", PIPELINE_BUSY, note="case workspace in use")
    ctx = _Ctx()
    try:
        # ---- 2. key and cache
        try:
            key = cache.key(spec, req.stage, params_doc, threads=threads)
        except PipelineSpecError as exc:
            return _result(req, "failed", INPUT_MISSING, note=str(exc))
        looked = cache.lookup(req.stage, key, stage.outputs)
        if looked.hit and looked.record is not None and looked.kind is RunKind.HIT:
            return _result(
                req, "hit", CACHE_HIT, cache_key=key, cache="hit", output_digests=looked.record.digests()
            )
        miss = looked.reason

        # ---- 3. an unfinished earlier delivery blocks a second start
        existing = cache.marker_status(req.stage)
        if existing.blocks or not cache.begin(req.stage, key, req.attempt):
            return _blocked(req, key, miss, cache.marker_status(req.stage))
        try:
            result = _execute(
                root, paths, req, spec, stage, params_doc, cache, key, miss, threads, ctx, cancel_event,
                limits, child, profile,
            )  # fmt: skip
            cache.end(req.stage)
            return result
        except BaseException:
            _abort(ctx, cache, req.stage, limits.grace_seconds)
            raise
    finally:
        if ctx.ledger is not None:
            with contextlib.suppress(Exception):
                ctx.ledger.close()
        lock.release()


def _recompute_key(
    root: Path, req: StageRequest, cache: StageCache, threads: Mapping[str, str]
) -> str | None:
    """The key as it is NOW (spec, params file and inputs re-read), or None if it cannot be computed."""
    try:
        spec = load_spec(root, req.case)
        return cache.key(spec, req.stage, load_params_doc(root, req.case), threads=threads)
    except Exception:  # noqa: BLE001 - an unreadable state is a changed state
        return None


def _execute(
    root: Path,
    paths: FactoryPaths,
    req: StageRequest,
    spec: PipelineSpec,
    stage: Any,
    params_doc: Mapping[str, Any],
    cache: StageCache,
    key: str,
    miss: str,
    threads: Mapping[str, str],
    ctx: _Ctx,
    cancel_event: threading.Event | None,
    limits: Limits,
    child: ChildOverride | None,
    profile: Any,
) -> StageResult:
    """Steps 4-7 of the module docstring. Raises on an internal error (the caller aborts cleanly)."""
    ledger = ctx.ledger = Ledger(paths.control_db)
    budget = ctx.budget = Budget(ledger)
    op = child.operation if child else STAGE_OPERATION
    payload = dict(child.payload) if child else {"positional": [req.stage], "args": {"case": req.case}}
    base = f"{req.case}:{req.stage}:{key}:{req.attempt}"
    job = None
    created = False
    for n in range(50):
        idem = base if n == 0 else f"{base}:r{n}"
        job, created = ledger.submit_job(
            OPERATION_NAME, idem, payload, actor=ACTOR, case_id=req.case, request_id=req.request_id
        )
        if created or job.state != "succeeded":
            break  # a succeeded job of this key whose cache record was superseded is a finished run
    else:
        raise LedgerError("too many earlier runs of one key")
    assert job is not None
    job_id = ctx.job_id = job.job_id
    if not created:
        code = ALREADY_ATTEMPTED if job.state in ("failed", "cancelled") else PREVIOUS_UNRESOLVED
        return _result(
            req, "failed", code, cache_key=key, miss_reason=miss, job_id=_safe_job_id(job_id),  # type: ignore[arg-type]
            note=f"attempt_{req.attempt}_{job.state}",
        )  # fmt: skip
    cache.set_marker_job(req.stage, job_id)

    held = ctx.held = float(limits.wall_seconds)
    reservation_id: str | None = None
    if req.budget_scopes:
        try:
            reservation_id = budget.reserve(
                req.budget_scopes, {"wall_seconds": held}, key=f"job:{job_id}", actor=ACTOR, job_id=job_id
            ).reservation_id
        except (BudgetDenied, LedgerError) as exc:
            ledger.transition(
                job_id, "failed", expected_version=job.version, actor=ACTOR,
                reason=f"admission refused: {code_note(str(exc))}", failure_class="policy_denied",
            )  # fmt: skip
            return _result(
                req, "failed", BUDGET_DENIED, cache_key=key, miss_reason=miss, job_id=job_id,  # type: ignore[arg-type]
                budget="denied", note=str(exc),
            )  # fmt: skip
    ctx.reservation_id = reservation_id
    fields: dict[str, Any] = {"reservation_id": reservation_id} if reservation_id else {}
    job = ledger.transition(
        job_id, "reserved", expected_version=job.version, actor=ACTOR, reason="stage reserved", **fields
    )
    executor = ctx.executor = Executor(
        ledger, paths, {OPERATION_NAME: op}, profile=profile, actor=ACTOR, stop_flag=budget.stopped
    )

    def not_started(code: str, status: str, note: str) -> StageResult:
        ledger.request_cancel(job_id, actor=ACTOR, reason=note)
        state = _close_hold(ledger, budget, reservation_id, held, None, job_id)
        return _result(
            req, status, code, cache_key=key, miss_reason=miss, job_id=job_id, budget=state, note=note  # type: ignore[arg-type]
        )  # fmt: skip

    if cancel_event is not None and cancel_event.is_set():
        return not_started(CANCELLED_BEFORE_START, "cancelled", "cancelled before the stage started")
    if budget.stopped():
        return not_started(KILL_SWITCH, "cancelled", "kill switch is active")
    try:
        _job, proc = executor.start(job_id)
    except (RuntimeError, ValueError) as exc:
        ledger.transition(
            job_id, "failed", expected_version=ledger.get_job(job_id).version, actor=ACTOR,
            reason=f"could not start: {code_note(str(exc))}", failure_class="policy_denied",
        )  # fmt: skip
        state = _close_hold(ledger, budget, reservation_id, held, None, job_id)
        return _result(
            req, "failed", START_FAILED, cache_key=key, miss_reason=miss, job_id=job_id,  # type: ignore[arg-type]
            budget=state, note=str(exc),
        )  # fmt: skip
    ctx.proc = proc
    token = ctx.token = ledger.get_job(job_id).job_token
    if token:
        cache.set_marker_token(req.stage, token)

    # ---- 5. supervise; a cancel request reaches the ledger job, which the executor polls
    done = threading.Event()

    def watch() -> None:
        if cancel_event is None:
            return
        while not done.is_set():
            if cancel_event.wait(0.05):
                with Ledger(paths.control_db) as other:
                    other.request_cancel(job_id, actor=ACTOR, reason="activity cancelled")
                return

    watcher = threading.Thread(target=watch, name="stage-cancel-watch", daemon=True)
    watcher.start()
    try:
        outcome = executor.supervise(job_id, proc, limits)
    finally:
        done.set()
        watcher.join(timeout=WATCHER_JOIN_SECONDS)

    # ---- 6. nothing that carries the job token may outlive the stage (setsid / double-fork daemons)
    orphans = reap_token_processes(token, limits.grace_seconds)
    wall = float(outcome.resources.get("wall_seconds", 0.0))
    rss = float(outcome.resources.get("peak_rss_mib", 0.0))
    state = _close_hold(ledger, budget, reservation_id, held, outcome, job_id)
    orphan_note = "orphans_killed" if orphans else ""

    # ---- 7. outputs, key re-check, cache
    if outcome.state == "succeeded":
        missing = [o for o in stage.outputs if not (root / o).exists()]
        if not missing:
            if _recompute_key(root, req, cache, threads) != key:
                cache.forget(req.stage)  # the outputs were computed from inputs the key does not describe
                return _result(
                    req, "ran", INPUTS_CHANGED, cache_key=key, cache="inputs_changed_during_run",
                    output_digests={}, wall_seconds=wall, peak_rss_mib=rss, miss_reason=miss,  # type: ignore[arg-type]
                    job_id=job_id, budget=state, note=orphan_note or "params_or_inputs_edited",  # type: ignore[arg-type]
                )  # fmt: skip
            try:
                rec = cache.record(req.stage, key, stage.outputs)
            except (PipelineSpecError, StageCacheError, OSError):
                cache.forget(req.stage)
                quarantined = _quarantine_outputs(
                    executor, root, job_id, stage.outputs, "cache record failed"
                )
                return _result(
                    req, "failed", CACHE_RECORD_FAILED, cache_key=key, wall_seconds=wall, peak_rss_mib=rss,
                    miss_reason=miss, job_id=job_id, quarantined=quarantined, budget=state,  # type: ignore[arg-type]
                    note="outputs_not_recordable",
                )  # fmt: skip
            return _result(
                req, "ran", EXECUTED, cache_key=key, cache="recorded", output_digests=rec.digests(),
                wall_seconds=wall, peak_rss_mib=rss, miss_reason=miss, job_id=job_id, budget=state,  # type: ignore[arg-type]
                note=orphan_note,
            )  # fmt: skip
        outcome = Outcome(
            "failed",
            "implementation_bug",
            outcome.exit_code,
            "outputs missing after exit 0",
            outcome.resources,
        )
        reason_code = OUTPUT_MISSING
    else:
        reason_code = _failure_reason(outcome)
    cache.forget(req.stage)
    quarantined = (
        _quarantine_outputs(executor, root, job_id, stage.outputs, outcome.reason) or outcome.quarantined
    )
    return _result(
        req, "cancelled" if outcome.state == "cancelled" else "failed", reason_code, cache_key=key,
        wall_seconds=wall, peak_rss_mib=rss, miss_reason=miss, job_id=job_id, quarantined=quarantined,  # type: ignore[arg-type]
        budget=state, note=orphan_note or outcome.reason,  # type: ignore[arg-type]
    )  # fmt: skip


def run_case_sync(
    root: Path, case: str, *, profile: ProfileName = "lite", attempt: int = 1, limits: Limits | None = None
) -> list[StageResult]:
    """Every stage of the case in spec order; stops after the first stage that is neither hit nor ran."""
    spec = load_spec(root, case)
    results: list[StageResult] = []
    for name in spec.order():
        res = run_stage_sync(
            root,
            StageRequest(case=case, stage=name, attempt=attempt, profile=profile),  # type: ignore[arg-type]
            limits=limits,
        )
        results.append(res)
        if res.status not in ("hit", "ran") or res.reason == INPUTS_CHANGED:
            break
    return results


class StageActivities:
    """Holds what must not travel in a payload (the project root) and exposes the activity."""

    def __init__(
        self,
        root: Path,
        *,
        limits: Limits | None = None,
        heartbeat_seconds: float = HEARTBEAT_SECONDS,
        cleanup_timeout: float | None = None,
        child: ChildOverride | None = None,
    ) -> None:
        self.root = root
        self.limits = limits
        self.heartbeat_seconds = heartbeat_seconds
        self.cleanup_timeout = cleanup_timeout  # None: computed from the limits (worst_case_cleanup_seconds)
        self.child = child
        self.last_cancelled: StageResult | None = None

    @activity.defn(name=RUN_STAGE_ACTIVITY)
    async def run_stage(self, req: StageRequest) -> StageResult:
        cancel = threading.Event()
        started = time.monotonic()
        limits = self.limits or Limits.for_profile(get_profile(req.profile))
        cleanup = (
            self.cleanup_timeout if self.cleanup_timeout is not None else worst_case_cleanup_seconds(limits)
        )
        work = asyncio.ensure_future(
            asyncio.to_thread(
                run_stage_sync, self.root, req, cancel_event=cancel, limits=limits, child=self.child
            )
        )
        try:
            while True:
                done, _ = await asyncio.wait({work}, timeout=self.heartbeat_seconds)
                if done:
                    return work.result()
                activity.heartbeat(
                    StageHeartbeat(stage=req.stage, elapsed_seconds=int(time.monotonic() - started))
                )
        except asyncio.CancelledError:
            cancel.set()
            # the kill, quarantine and settlement run in the worker thread; wait for them to finish
            with contextlib.suppress(Exception):
                await asyncio.wait_for(asyncio.shield(work), timeout=cleanup)
            if work.done() and not work.cancelled() and work.exception() is None:
                self.last_cancelled = work.result()
            raise


__all__ = [
    "RUN_STAGE_ACTIVITY",
    "STAGE_OPERATION",
    "STAGE_RETRY_POLICY",
    "ChildOverride",
    "StageActivities",
    "StageOperation",
    "reap_token_processes",
    "run_case_sync",
    "run_stage_sync",
    "stage_activity_options",
    "worst_case_cleanup_seconds",
]
