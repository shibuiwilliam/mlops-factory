"""Run one case pipeline as a Temporal workflow (J04, ADR-0068); DVC is retired.

- `render()` writes `pipelines/<case>/{params.yaml,pipeline.yaml}`. `pipeline.yaml` (`pipeline.spec.v1`,
  C03) is the definition: every stage lists its code (the stage code, the case adapter files, `uv.lock`),
  params (incl. the device) and inputs, so a change to any of them re-runs exactly the affected stages
  (the stage cache, `orchestration/stagecache.py`). No `dvc.yaml` or `dvc.lock` is written any more.
- `run()` asks the stage cache which stages are stale, then runs `CasePipelineWorkflow` on the project's
  Temporal dev server: the supervised server of `factory temporal start` when one runs, else a server
  that this call starts on free loopback ports (on `.factory/temporal`) and stops again; the project's
  worker when one runs, else a worker in this process. It reports which stages ran and which were
  cache hits. A cache hit is never reported as a new training run.
- A stage is never retried automatically. A finished workflow of the same identity is not run again
  from scratch either: the stage cache judges it (every stage a hit when nothing changed). A workflow
  that failed is started again only with `retry_failed` (the caller is the decider: the experiment loop,
  or a person).
- The per-case file lock (`pipeline-<case>.lock`) is taken by the stage activity (one updater of
  `.factory/work/<case>` at a time); `run()` only refuses early when it is held.
- `python -m mlops_factory.pipelines.runner run CASE` is the same run as a child process (the
  experiment loop's trials and `factory pipeline run`); it prints one JSON record.

Temporal modules are imported inside the functions that need them: importing this module (the case
helpers, `render`) stays light.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import copy
import json
import os
import socket
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml
from filelock import FileLock, Timeout

from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.cases import CaseNotImplemented, case_module
from mlops_factory.paths import FactoryPaths, ProjectRootError, find_project_root

STAGES = ("validate", "split", "features", "train", "predict_dev")
CODE_DEPS = ["src/mlops_factory/pipelines/stage.py", "src/mlops_factory/data/validate.py", "uv.lock"]
# Case adapter files per stage come from the case package's `STAGE_DEPS` (U01–U06, ADR-0034): a
# change to the adapter re-runs exactly these stages. A case package may also define `PARAMS` and
# `PARAM_NOTES`, which replace the defaults below. Header lines are written above the generated
# params.yaml (yaml.safe_dump drops comments).
CASE_PARAM_NOTES: dict[str, tuple[str, ...]] = {
    "anomaly_demo": (
        "train.alert_rate_cap 0.05 was approved by the business_owner on 2026-11-15",
        "(contracts/cases/anomaly_demo/autonomy.yaml human_decisions alert-rate-cap). The loss assumptions",
        "(missed_failure_cost) are still unknown, so this is a review-capacity cap, not a cost optimum.",
    )
}

CASE_PARAMS: dict[str, dict[str, Any]] = {
    "anomaly_demo": {
        "assets": ["ai4i2020", "anomaly_demo-split"],
        "features": [
            "Type",
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
        ],
        "train": {
            "seed": 0,  # experiment contract seeds[0]
            "alert_rate_cap": 0.05,
            "alert_rate_cap_status": "approved_by_business_owner_2026-11-15",
            "iforest": {"n_estimators": 100, "max_samples": 256, "max_features": 1.0},
        },
    },
    "fraud_demo": {
        "assets": ["fraud-transactions-v1-lite", "fraud_demo-split"],
        "features": ["tx_time", "customer_id", "terminal_id", "amount"],
    },
    "forecast_demo": {
        "assets": ["bike-sharing", "forecast_demo-split"],
        "features": [
            "ts",
            "season",
            "yr",
            "mnth",
            "hr",
            "holiday",
            "weekday",
            "workingday",
            "target_missing",
        ],
        # known only after the hour ends: history inputs that U03 must shift by >= 1h (review fix #11)
        "lagged_inputs": ["weathersit", "temp", "atemp", "hum", "windspeed"],
    },
    "recommendation_demo": {
        "assets": ["online-retail", "recommendation_demo-split"],
        "features": ["CustomerID", "InvoiceNo", "Quantity", "InvoiceDate", "UnitPrice", "Country"],
    },
    "vision_demo": {"assets": ["fashion-mnist", "vision_demo-split"], "features": []},
    "nlp_demo": {"assets": ["sms-spam", "nlp_demo-split"], "features": ["text", "dup_group"]},
}


def _case_package(case: str) -> Any:
    try:
        return case_module(case)
    except CaseNotImplemented:
        return None


def case_params(case: str) -> dict[str, Any]:
    """The case package's `PARAMS` when it defines them, else the default table (a copy)."""
    own = getattr(_case_package(case), "PARAMS", None)
    return copy.deepcopy(own if isinstance(own, dict) else CASE_PARAMS[case])


def case_stage_deps(case: str) -> dict[str, tuple[str, ...]]:
    deps = getattr(_case_package(case), "STAGE_DEPS", None)
    return dict(deps) if isinstance(deps, dict) else {}


def case_param_notes(case: str) -> tuple[str, ...]:
    notes = getattr(_case_package(case), "PARAM_NOTES", None)
    out: tuple[str, ...] = tuple(notes) if isinstance(notes, list | tuple) else CASE_PARAM_NOTES.get(case, ())
    return out


class PipelineBusy(RuntimeError):
    pass


RESULT_LINE = "FACTORY_PIPELINE_RESULT "
EXIT_STOPPED = 75
DEFAULT_PROFILE = "lite"
STALE_MARKER_REASON = "controller_retry"
HEADER = "# Generated by mlops_factory.pipelines.runner.render (P01, J04). Case: {case}.\n"


def init_repo(root: Path) -> None:
    """Create the runtime layout (idempotent). Kept for callers of the DVC era (`factory pipeline init`,
    the tests): there is no repository to initialise any more, and nothing but directories is created."""
    FactoryPaths(root).ensure()


def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(text)
    tmp.replace(path)


def render(
    root: Path, case: str, params: dict[str, Any] | None = None, *, contract_case: str | None = None
) -> Path:
    """Write pipelines/<case>/{params.yaml,pipeline.yaml}; returns the path of `pipeline.yaml` (of
    `params.yaml` for a test-only case name, which has no `pipeline.yaml`).

    The spec is built from the same tables the DVC renderer used (`CODE_DEPS`, the case package's
    `STAGE_DEPS`, the params keys, the manifests and the contract), so its granularity is unchanged."""
    from mlops_factory.orchestration.spec import spec_for_params

    p = dict(params if params is not None else case_params(case))
    p.setdefault("device", "cpu")
    p.setdefault("train", {"scale": 1.0})
    if contract_case:
        p["contract_case"] = contract_case
    spec = spec_for_params(case, p, contract_case=contract_case)
    d = root / "pipelines" / case
    d.mkdir(parents=True, exist_ok=True)
    header = HEADER.format(case=case)
    notes = "".join(f"# {line}\n" for line in case_param_notes(case))
    if case in CASES:
        _atomic_write(
            d / "pipeline.yaml",
            header + yaml.safe_dump(spec.model_dump(mode="json"), sort_keys=False, width=110),
        )
    else:
        # a test-only case name (`fixture`, `future`): its spec header names another case's contract, which
        # `load_pipeline_yaml` refuses, so it is derived on every load, as before pipeline.yaml existed
        (d / "pipeline.yaml").unlink(missing_ok=True)
    _atomic_write(
        d / "params.yaml", header + notes + yaml.safe_dump(p, sort_keys=False, allow_unicode=True, width=110)
    )
    return d / ("pipeline.yaml" if case in CASES else "params.yaml")


def stale_stages(root: Path, case: str, profile: str = DEFAULT_PROFILE) -> list[str]:
    """The stages whose stage-cache record does not describe the project now (no record, a changed key or
    changed or missing outputs). Not transitive: a stage downstream of a stale one is judged on the
    outputs that are on disk, and is stale once the upstream outputs change (that is what the run does)."""
    from mlops_factory.contracts.pipeline_spec import PipelineSpecError
    from mlops_factory.orchestration.spec import load_params_doc, load_spec
    from mlops_factory.orchestration.stagecache import StageCache, StageCacheError
    from mlops_factory.profiles import get_profile

    try:
        spec = load_spec(root, case)
        params_doc = load_params_doc(root, case)
        cache = StageCache(root, case)
        threads = dict(get_profile(profile).thread_env)
    except (PipelineSpecError, StageCacheError, KeyError, ValueError):
        return list(STAGES)
    stale: list[str] = []
    for name in spec.order():
        try:
            key = cache.key(spec, name, params_doc, threads=threads)
        except PipelineSpecError:  # an input (an upstream output) does not exist yet
            stale.append(name)
            continue
        if not cache.lookup(name, key, spec.stage(name).outputs).hit:
            stale.append(name)
    return stale


def release_dead_markers(root: Path, case: str, reason: str = STALE_MARKER_REASON) -> list[str]:
    """Release the stages whose earlier delivery died (`owner_dead`) or ended unrecorded, through the
    audited `StageCache.clear_marker` (it refuses while the owner or a process with the job token lives).
    For a controller that has classified the earlier attempt and decided to retry (the experiment loop);
    never called by a plain `run`. Returns the stages released."""
    from mlops_factory.orchestration import stagecache as sc

    cache = sc.StageCache(root, case)
    released: list[str] = []
    for name in STAGES:
        if cache.marker_status(name).state in (sc.OWNER_DEAD, sc.FAILED_UNRECORDED, sc.UNREADABLE):
            with contextlib.suppress(sc.StageCacheError):
                if cache.clear_marker(name, reason):
                    released.append(name)
    return released


# ----------------------------------------------------------------------------- hosting


def _free_ports(n: int) -> list[int]:
    from mlops_factory.orchestration import runtime as rt

    socks: list[socket.socket] = []
    ports: list[int] = []
    try:
        while len(ports) < n:
            s = socket.socket()
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
            if port in rt.TEMPORAL_DEFAULT_PORTS:
                s.close()
                continue
            socks.append(s)
            ports.append(port)
    finally:
        for s in socks:
            s.close()
    return ports


def _supervised_address(factory: Path) -> str | None:
    """The address of the project's running dev server (`factory temporal start`), or None."""
    from mlops_factory.orchestration import runtime as rt

    handle = rt.read_state(rt.layout_for(factory))
    if handle is None or rt.ownership(handle) != rt.OWNED:
        return None
    return handle.address if rt.endpoint_serving(handle.binary, handle.address, handle.home) else None


def _start_server(factory: Path, profile: str) -> tuple[str, bool]:
    """(address, spawned) of the project's dev server, started on free loopback ports if needed.

    `spawned` is True only when THIS call created the server process (its ownership token is not the one
    of a server that was already recorded). A server that another run started (the `already_running`
    answer, or a recorded one `start_server` returned as is) is adopted: `spawned` is False and it must not
    be stopped by us."""
    from mlops_factory.orchestration import runtime as rt
    from mlops_factory.profiles import get_profile

    layout = rt.layout_for(factory)
    last: rt.TemporalRuntimeError | None = None
    for _ in range(3):
        before = rt.read_state(layout)
        grpc_port, ui_port = _free_ports(2)
        try:
            handle = rt.start_server(
                factory, grpc_port=grpc_port, ui_port=ui_port, profile=get_profile(profile)
            )
        except rt.TemporalRuntimeError as exc:
            if exc.code == rt.ALREADY_RUNNING and (address := _supervised_address(factory)):
                return address, False  # another process of this project started one meanwhile
            if exc.code != rt.PORT_IN_USE:
                raise
            last = exc
            continue
        return handle.address, before is None or handle.token != before.token
    assert last is not None
    raise last


def _stage_activities(root: Path, code_root: Path | None) -> Any:
    """The stage activity of this process. With `code_root` (an experiment workspace's `src`), the stage
    children import `mlops_factory` from there first: the executor starts them with an allowlisted
    environment (no PYTHONPATH), and the code a loop pins and hashes must be the code its stages run."""
    if code_root is None:
        return None
    from dataclasses import dataclass

    from temporalio import activity

    from mlops_factory.control.executor import Operation
    from mlops_factory.orchestration import activities as act
    from mlops_factory.orchestration.payloads import StageRequest, StageResult

    boot = (
        "import runpy, sys; sys.path.insert(0, {root!r}); "
        "runpy.run_module({module!r}, run_name='__main__', alter_sys=True)"
    )

    @dataclass(frozen=True)
    class CodeRootOperation(Operation):
        code_root: str = ""

        def argv(self, payload: Any, token: str, job_dir: Path) -> list[str]:
            base = super().argv(payload, token, job_dir)  # [python, -I, -m, module, args..., --workdir, ...]
            code = boot.format(root=self.code_root, module=self.module)
            return [base[0], "-s", "-P", "-c", code, *base[4:]]

    op = CodeRootOperation(
        act.STAGE_OPERATION.module, act.STAGE_OPERATION.allowed_args, code_root=str(code_root.resolve())
    )

    class WorkspaceStageActivities(act.StageActivities):
        # (no annotations in the signature: this module postpones their evaluation, and Temporal reads the
        # activity's type hints from the module globals, where these two classes are not imported)
        async def run_stage(self, req):  # type: ignore[no-untyped-def]  # noqa: ANN001, ANN202
            self.child = act.ChildOverride(op, {"positional": [req.stage], "args": {"case": req.case}})
            return await super().run_stage(req)

        run_stage.__annotations__ = {"req": StageRequest, "return": StageResult}
        run_stage = activity.defn(name=act.RUN_STAGE_ACTIVITY)(run_stage)

    return WorkspaceStageActivities(root)


def _timeout_seconds(profile: str, stages: int) -> float:
    from mlops_factory.profiles import get_profile

    return stages * (get_profile(profile).max_trial_minutes * 60 + 600.0)


async def _start(client: Any, request: Any, queue: str, *, retry_failed: bool) -> Any:
    """(`StartOutcome`-like tuple) workflow id, run id, disposition, attempt. A finished workflow of the
    same identity starts a NEW RUN of the same id: the stage cache then decides what is a hit, so a run
    after the outputs were deleted or overwritten re-runs those stages instead of reporting an old end."""
    from temporalio.common import WorkflowIDConflictPolicy, WorkflowIDReusePolicy

    from mlops_factory.orchestration.workflows import (
        MEMO_ATTEMPT,
        MEMO_CASE,
        MEMO_DIGEST,
        WORKFLOW_NAME,
        request_digest,
        start_pipeline,
    )

    out = await start_pipeline(client, request, task_queue=queue, retry_failed=retry_failed)
    if out.disposition != "existing_finished":
        return out.workflow_id, out.run_id, out.disposition, out.attempt, out.state, out.reason
    started = await client.start_workflow(
        WORKFLOW_NAME,
        request.model_copy(update={"attempt": out.attempt}),
        id=out.workflow_id,
        task_queue=queue,
        memo={MEMO_DIGEST: request_digest(request), MEMO_ATTEMPT: out.attempt, MEMO_CASE: request.case},
        id_conflict_policy=WorkflowIDConflictPolicy.USE_EXISTING,
        id_reuse_policy=WorkflowIDReusePolicy.ALLOW_DUPLICATE,
    )
    return out.workflow_id, started.result_run_id or "", "revalidated", out.attempt, None, None


async def _drive(
    root: Path,
    request: Any,
    *,
    retry_failed: bool,
    timeout: float,
    code_root: Path | None,
    install_signal_handlers: bool,
) -> dict[str, Any]:
    from mlops_factory.orchestration import runtime as rt
    from mlops_factory.orchestration import worker as wk
    from mlops_factory.orchestration.workflows import TASK_QUEUE, PipelineResult

    factory = FactoryPaths(root).factory
    started_server = False
    supervised = await asyncio.to_thread(_supervised_address, factory)
    if supervised is not None:
        address = supervised
    else:
        address, started_server = await asyncio.to_thread(_start_server, factory, request.profile)
    stop, ready = asyncio.Event(), asyncio.Event()
    serve_task: asyncio.Task[None] | None = None
    try:
        queue = TASK_QUEUE
        external = wk.read_record(factory) if wk.worker_alive(factory) else None
        if external is not None:
            if code_root is not None:  # an external worker would run the repository's stage code
                raise wk.WorkerError(
                    "worker_external",
                    "a worker of this project already runs; a code root needs its own worker",
                )
            queue = external.task_queue
        else:
            serve_task = asyncio.create_task(
                wk.serve(
                    root,
                    address,
                    task_queue=queue,
                    stop=stop,
                    ready=ready,
                    stage_activities=_stage_activities(root, code_root),
                    install_signal_handlers=install_signal_handlers,
                )
            )
            waiter = asyncio.create_task(ready.wait())
            await asyncio.wait({waiter, serve_task}, return_when=asyncio.FIRST_COMPLETED)
            waiter.cancel()
            if serve_task.done():  # the worker could not start: its error is the answer
                serve_task.result()
                raise wk.WorkerError(wk.WORKER_START_FAILED, "the worker ended before it was ready")
        client = await wk.connect(address)
        wid, run_id, disposition, attempt, state, reason = await _start(
            client, request, queue, retry_failed=retry_failed
        )
        out: dict[str, Any] = {
            "workflow_id": wid,
            "run_id": run_id,
            "disposition": disposition,
            "attempt": attempt,
            "result": None,
            "previous_state": state,
            "previous_reason": reason,
        }
        if disposition == "existing_failed":
            return out
        handle = client.get_workflow_handle(wid, run_id=run_id or None, result_type=PipelineResult)
        result_task = asyncio.ensure_future(handle.result(follow_runs=False))
        pending: set[asyncio.Future[Any]] = {result_task}
        if serve_task is not None:
            pending.add(serve_task)
        await asyncio.wait(pending, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        if not result_task.done():
            if serve_task is not None and serve_task.done():  # the worker ended (a stop): the end is near
                await asyncio.wait({result_task}, timeout=60)
            if not result_task.done():
                result_task.cancel()
                raise TimeoutError("the workflow did not end in time; see `factory temporal workflow status`")
        out["result"] = result_task.result()
        return out
    finally:
        stop.set()
        if serve_task is not None:
            with contextlib.suppress(BaseException):
                await asyncio.shield(serve_task)
        if started_server:
            with contextlib.suppress(rt.TemporalRuntimeError):
                await asyncio.to_thread(rt.stop_server, factory)


def _job_log_tail(root: Path, job_id: str | None, limit: int = 1200) -> str:
    if not job_id:
        return ""
    log = FactoryPaths(root).jobs / job_id / "job.log"
    try:
        data = log.read_bytes()[-limit:]
    except OSError:
        return ""
    return data.decode("utf-8", errors="replace")


def _failure_text(root: Path, out: dict[str, Any]) -> str:
    """What went wrong, as codes plus the failed stage's own log tail (the stage prints its refusals)."""
    result = out.get("result")
    if result is None:
        return (
            f"workflow {out['workflow_id']} ended {out['previous_state']} ({out['previous_reason']}); "
            "pass retry_failed (`--retry-failed`) to start a new attempt after the cause was classified"
        )
    lines = [f"workflow {result.workflow_id} {result.state}: {result.reason}"]
    if result.failed_stage:
        res = result.stage_results.get(result.failed_stage)
        lines.append(
            f"stage {result.failed_stage}: {res.reason if res else 'unknown'}"
            + (f" ({res.note})" if res and res.note else "")
        )
        if res is not None:
            lines.append(_job_log_tail(root, res.job_id))
    return "\n".join(lines)[-1500:]


def run(
    root: Path,
    case: str,
    *,
    wait_seconds: float = 0,
    profile: str = DEFAULT_PROFILE,
    retry_failed: bool = False,
    release_stale_markers: bool = False,
    code_root: Path | None = None,
    timeout: float | None = None,
    budget_scopes: list[str] | None = None,
    request_id: str | None = None,
    install_signal_handlers: bool = False,
) -> dict[str, Any]:
    """Run the case's pipeline workflow and report it. The record keeps the keys of the DVC era
    (`exit_code`, `stale_before`, `ran`, `cache_hits`, `wall_seconds`, `stderr_tail`) and adds the
    workflow (`workflow_id`, `run_id`, `disposition`, `state`, `reason`, `attempt`), the per-stage
    `stages` status and `stage_cache_keys`. `exit_code` is 0 (succeeded), 75 (stopped by the kill
    switch) or 1."""
    from mlops_factory.contracts.pipeline_spec import PipelineSpecError
    from mlops_factory.orchestration import runtime as rt
    from mlops_factory.orchestration import worker as wk
    from mlops_factory.orchestration.ledger import request_for_case
    from mlops_factory.orchestration.spec import load_spec
    from mlops_factory.orchestration.stagecache import StageCacheError
    from mlops_factory.orchestration.workflows import PipelineConflict

    paths = FactoryPaths(root).ensure()
    lock = FileLock(str(paths.locks / f"pipeline-{case}.lock"))
    try:
        lock.acquire(timeout=wait_seconds)
    except Timeout as exc:
        raise PipelineBusy(f"pipeline workspace for {case} is in use by another run") from exc
    lock.release()  # the stage activity takes it for every stage; this was only the early refusal

    started = datetime.now(UTC)
    t0 = time.monotonic()
    record: dict[str, Any] = {
        "case": case,
        "started_at": started.isoformat(),
        "exit_code": 1,
        "stale_before": [],
        "ran": [],
        "cache_hits": [],
        "stages": {},
        "stage_cache_keys": {},
        "workflow_id": None,
        "run_id": None,
        "disposition": None,
        "state": None,
        "reason": None,
        "attempt": None,
        "training_runs": 0,
        "stderr_tail": "",
    }

    def finish(code: int, message: str = "") -> dict[str, Any]:
        record["exit_code"] = code
        record["stderr_tail"] = message[-1500:]
        record["wall_seconds"] = round(time.monotonic() - t0, 3)
        (paths.work / case).mkdir(parents=True, exist_ok=True)
        _atomic_write(paths.work / case / "pipeline-run.json", json.dumps(record, indent=1, sort_keys=True))
        return record

    try:
        record["stale_before"] = stale_stages(root, case, profile)
        if release_stale_markers:
            record["released_markers"] = release_dead_markers(root, case)
        request = request_for_case(
            root, case, profile=profile, budget_scopes=budget_scopes, request_id=request_id
        )
        n_stages = len(load_spec(root, case).stages)
    except (PipelineSpecError, StageCacheError, OSError, ValueError) as exc:
        return finish(1, f"pipeline request invalid: {type(exc).__name__}: {str(exc)[:300]}")
    try:
        out = asyncio.run(
            _drive(
                root,
                request,
                retry_failed=retry_failed,
                timeout=timeout if timeout is not None else _timeout_seconds(profile, n_stages),
                code_root=code_root,
                install_signal_handlers=install_signal_handlers,
            )
        )
    except PipelineConflict as exc:
        return finish(1, f"[{exc.code}] {exc}")
    except (rt.TemporalRuntimeError, wk.WorkerError) as exc:
        return finish(1, str(exc))
    except TimeoutError as exc:
        return finish(1, str(exc))
    record.update(
        workflow_id=out["workflow_id"],
        run_id=out["run_id"] or None,
        disposition=out["disposition"],
        attempt=out["attempt"],
    )
    result = out["result"]
    if result is None:
        return finish(1, _failure_text(root, out))
    # the payload converter sorts dict keys: report in pipeline order, not alphabetically
    order = sorted(result.stages, key=lambda n: (STAGES.index(n) if n in STAGES else len(STAGES), n))
    record.update(
        state=result.state,
        reason=result.reason,
        stages=dict(result.stages),
        stage_cache_keys={k: v.cache_key for k, v in result.stage_results.items() if v.cache_key},
        training_runs=result.training_runs,
        ran=[s for s in order if result.stages[s] == "ran"],
        cache_hits=[s for s in order if result.stages[s] == "hit"],
    )
    if result.state == "succeeded":
        return finish(0)
    return finish(EXIT_STOPPED if result.state == "stopped" else 1, _failure_text(root, out))


def main(argv: Sequence[str] | None = None) -> int:
    """`python -m mlops_factory.pipelines.runner run CASE`: one run in this project; prints the record."""
    ap = argparse.ArgumentParser(prog="python -m mlops_factory.pipelines.runner")
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="run the pipeline workflow of a case and wait for it")
    p.add_argument("case")
    p.add_argument("--profile", default=DEFAULT_PROFILE)
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--release-stale-markers", action="store_true")
    p.add_argument("--code-root", default=None, help="import mlops_factory from here in the stage processes")
    p.add_argument("--result-file", default=None, help="also write the record here (atomically)")
    a = ap.parse_args(argv)
    try:
        root = find_project_root()
    except ProjectRootError as exc:
        print(f"pipeline: project boundary error: {exc}", file=sys.stderr)
        return 3
    os.chdir(root)
    try:
        rec = run(
            root,
            a.case,
            profile=a.profile,
            retry_failed=a.retry_failed,
            release_stale_markers=a.release_stale_markers,
            code_root=Path(a.code_root) if a.code_root else None,
            install_signal_handlers=True,
        )
    except PipelineBusy as exc:
        print(f"pipeline: {exc}", file=sys.stderr)
        return 1
    text = json.dumps({k: v for k, v in rec.items() if k != "stderr_tail"}, sort_keys=True)
    if a.result_file:
        _atomic_write(Path(a.result_file), text)
    print(RESULT_LINE + text)
    if rec["exit_code"] != 0:
        print(rec["stderr_tail"], file=sys.stderr)
    return int(rec["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
