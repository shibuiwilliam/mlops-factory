"""J02 (integration): the stage activity on real stage subprocesses in a tmp project.

J02-S1: only stages whose code, params or input changed run again; the others are cache hits and are
        never reported as a new training run (same granularity as tests/integration/test_pipeline.py).
J02-S3: cancelling the activity delivers SIGTERM, waits the grace period, then SIGKILLs the whole process
        group; partial outputs are quarantined; the budget hold is settled. A lost response followed by
        a second delivery does not start a second run.

No test touches the real `.factory/` or a Temporal server (ActivityEnvironment runs in process).
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import psutil
import pytest
import yaml
from filelock import FileLock
from temporalio.testing import ActivityEnvironment

from mlops_factory.canonical import digest_file
from mlops_factory.contracts.manifests import DataManifest, FileEntry, SourceRef
from mlops_factory.contracts.pipeline_spec import PipelineSpecError
from mlops_factory.control.budget import Budget
from mlops_factory.control.executor import Executor, Limits, Operation
from mlops_factory.control.ledger import Ledger, LedgerError
from mlops_factory.orchestration import activities as act
from mlops_factory.orchestration.payloads import (
    StageRequest,
    StageResult,
    guarded_data_converter,
)
from mlops_factory.orchestration.spec import assert_equivalent_to_dvc, dvc_table_doc, spec_for_case
from mlops_factory.orchestration.stagecache import MarkerOwnerAlive, StageCache
from mlops_factory.paths import FactoryPaths
from mlops_factory.pipelines.runner import render

ROOT = Path(__file__).resolve().parents[2]
FEATS = ["Type", "Air temperature [K]", "Torque [Nm]"]
STAGES = ["validate", "split", "features", "train", "predict_dev"]
FAST = Limits(wall_seconds=120, grace_seconds=1.0, poll_seconds=0.1)


def _split_files(root: Path, df: pd.DataFrame) -> None:
    paths = FactoryPaths(root).ensure()
    d = paths.data / "splits" / "fixture"
    d.mkdir(parents=True, exist_ok=True)
    entries = []
    for name, part in (("train", df.iloc[:200]), ("dev", df.iloc[200:])):
        f = d / f"{name}.parquet"
        part.to_parquet(f, index=False)
        entries.append(
            FileEntry(
                path=f.relative_to(paths.factory).as_posix(), digest=digest_file(f), bytes=f.stat().st_size
            )
        )
    man = DataManifest(
        schema_version="factory.manifest.data/v1",
        asset_id="fixture-split",
        kind="split",
        source=SourceRef(url="fixture://anomaly", license="synthetic", publisher="test"),
        files=entries,
        created_at="2026-11-14T00:00:00Z",
    )  # type: ignore[arg-type]
    (paths.data / "manifests").mkdir(parents=True, exist_ok=True)
    (paths.data / "manifests" / "fixture-split.manifest.json").write_text(man.model_dump_json(indent=1))


def _anomaly_frame() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "fixtures/anomaly/clean.csv")
    df.insert(0, "row_id", df["UDI"].astype(str))
    return df


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    root.mkdir()
    for rel in (
        "pyproject.toml",
        "uv.lock",
        "src/mlops_factory/pipelines/stage.py",
        "src/mlops_factory/data/validate.py",
    ):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, root / rel)
    shutil.copytree(ROOT / "contracts", root / "contracts")
    _split_files(root, _anomaly_frame())
    render(
        root,
        "fixture",
        {"assets": ["fixture-split"], "features": FEATS, "train": {"scale": 1.0}, "device": "cpu"},
        contract_case="anomaly_demo",
    )
    return root


def _params(root: Path, **changes: object) -> None:
    p = root / "pipelines/fixture/params.yaml"
    data = yaml.safe_load(p.read_text())
    data.update(changes)
    p.write_text(yaml.safe_dump(data, sort_keys=False))


def _run_all(root: Path, **kw: Any) -> dict[str, StageResult]:
    kw.setdefault("limits", FAST)
    results = act.run_case_sync(root, "fixture", **kw)
    return {r.stage: r for r in results}


def _statuses(results: dict[str, StageResult]) -> dict[str, str]:
    return {s: r.status for s, r in results.items()}


def _jobs(root: Path) -> list[Any]:
    with Ledger(FactoryPaths(root).control_db) as led:
        return list(led.jobs())


# ----------------------------------------------------------------------------- J02-S1


def test_spec_of_the_fixture_project_declares_what_the_retired_dvc_dag_declared(project: Path) -> None:
    params = yaml.safe_load((project / "pipelines/fixture/params.yaml").read_text())
    doc = dvc_table_doc("fixture", params=params, contract_case="anomaly_demo")
    assert_equivalent_to_dvc(spec_for_case("fixture", root=project), doc)


def test_first_run_executes_every_stage_then_everything_is_a_hit(project: Path) -> None:
    first = _run_all(project)
    assert list(first) == STAGES
    assert _statuses(first) == dict.fromkeys(STAGES, "ran"), {s: r.note for s, r in first.items()}
    assert [s for s, r in first.items() if r.trained] == ["train"]  # only a ran training stage is a training
    assert all(
        r.job_id and r.cache_key and r.output_digests and r.miss_reason == "no_record" for r in first.values()
    )
    assert all(r.budget == "none" and r.wall_seconds > 0 and r.cache == "recorded" for r in first.values())
    jobs_before = _jobs(project)
    assert len(jobs_before) == 5 and {j.state for j in jobs_before} == {"succeeded"}

    second = _run_all(project)
    assert _statuses(second) == dict.fromkeys(STAGES, "hit")
    assert not any(r.trained for r in second.values())  # a cache hit is never a new training run
    assert all(r.reason == "cache_hit" and r.job_id is None and r.wall_seconds == 0 for r in second.values())
    assert all(r.cache == "hit" for r in second.values())
    for stage in STAGES:  # a hit reports the digests of the earlier run
        assert second[stage].cache_key == first[stage].cache_key
        assert second[stage].output_digests == first[stage].output_digests
    assert len(_jobs(project)) == 5  # no process was started
    model = json.loads((FactoryPaths(project).work / "fixture/model/model.json").read_text())
    assert model["kind"] == "mean" and model["device"] == "cpu"
    # results cross the workflow boundary through the guard and carry no absolute path
    conv = guarded_data_converter().payload_converter
    for r in [*first.values(), *second.values()]:
        [payload] = conv.to_payloads([r])
        assert conv.from_payloads([payload], [StageResult]) == [r]
        assert str(project) not in payload.data.decode() and "/Users/" not in payload.data.decode()


def _change(project: Path, change: str) -> None:
    if change == "params_train":
        _params(project, train={"scale": 2.0})
    elif change == "params_device":
        _params(project, device="mps")
    elif change == "params_features":
        _params(project, features=[*FEATS, "Tool wear [min]"])
    elif change == "data":
        df = _anomaly_frame()
        df.loc[0, "Torque [Nm]"] += 1.0
        _split_files(project, df)
    elif change == "target_data":
        df = _anomaly_frame()
        df.loc[0, "Machine failure"] = 1 - df.loc[0, "Machine failure"]
        _split_files(project, df)
    elif change == "code":
        with (project / "src/mlops_factory/pipelines/stage.py").open("a") as fh:
            fh.write("\n# code change\n")
    elif change == "lock":
        with (project / "uv.lock").open("a") as fh:
            fh.write("\n# dependency change\n")
    else:  # pragma: no cover
        raise AssertionError(change)


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ("params_train", ["train", "predict_dev"]),
        ("params_device", ["train", "predict_dev"]),
        # content-addressed like DVC: the fixture model (the target mean) is byte-identical after a
        # train-split change. predict_dev, unlike under DVC, also declares the features it really reads
        # (features/dev.parquet, review follow-up item 4), so a changed features dir re-runs it
        ("params_features", ["features", "train", "predict_dev"]),
        ("data", ["validate", "split", "features", "train", "predict_dev"]),
        ("target_data", ["validate", "split", "features", "train", "predict_dev"]),
        ("code", ["validate", "split", "features", "train", "predict_dev"]),
        ("lock", ["validate", "split", "features", "train", "predict_dev"]),
    ],
)
def test_changes_rerun_exactly_the_affected_stages_and_the_rest_are_hits(
    project: Path, change: str, expected: list[str]
) -> None:
    assert set(_statuses(_run_all(project)).values()) == {"ran"}
    _change(project, change)
    again = _run_all(project)
    ran = [s for s, r in again.items() if r.status == "ran"]
    assert ran == expected, {s: (r.status, r.reason, r.note) for s, r in again.items()}
    hits = [s for s in STAGES if s not in expected]
    assert all(again[s].status == "hit" and not again[s].trained for s in hits)
    assert all(again[s].miss_reason in ("key_changed",) for s in expected)
    assert again["train"].trained is ("train" in expected)  # a hit of train is not a training
    assert all(again[s].cache == "recorded" for s in expected) and all(again[s].cache == "hit" for s in hits)


def test_a_deleted_or_modified_output_is_rebuilt_and_its_consumers_stay_cached(project: Path) -> None:
    _run_all(project)
    work = FactoryPaths(project).work / "fixture"
    shutil.rmtree(work / "model")
    res = _run_all(project)
    assert res["train"].status == "ran" and res["train"].miss_reason == "output_missing"
    assert res["predict_dev"].status == "hit"  # the rebuilt model has the same bytes
    assert _statuses(res)["features"] == "hit"
    (work / "model" / "model.json").write_text('{"kind": "tampered"}')
    res = _run_all(project)
    assert res["train"].status == "ran" and res["train"].miss_reason == "output_changed"
    assert json.loads((work / "model/model.json").read_text())["kind"] == "mean"
    assert res["predict_dev"].status == "hit"


def test_a_missing_upstream_output_is_a_refusal_not_a_run(project: Path) -> None:
    res = act.run_stage_sync(project, StageRequest(case="fixture", stage="train"), limits=FAST)
    assert res.status == "failed" and res.reason == "input_missing" and not res.trained
    assert _jobs(project) == []  # nothing was started, nothing recorded
    unknown = act.run_stage_sync(project, StageRequest(case="fixture", stage="nope"), limits=FAST)
    assert unknown.reason == "unknown_stage"
    (project / "pipelines/fixture/params.yaml").unlink()
    assert (
        act.run_stage_sync(project, StageRequest(case="fixture", stage="validate")).reason == "params_missing"
    )


def test_default_limits_come_from_the_profile(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Limits] = []
    real = Executor.supervise

    def spy(self: Executor, job_id: str, proc: Any, limits: Limits) -> Any:
        seen.append(limits)
        return real(self, job_id, proc, limits)

    monkeypatch.setattr(Executor, "supervise", spy)
    res = act.run_stage_sync(project, StageRequest(case="fixture", stage="validate", profile="standard"))
    assert res.status == "ran"
    assert seen[0].wall_seconds == 30 * 60 and seen[0].rss_bytes == 6 * 1024**3  # standard profile


def test_the_case_workspace_stays_exclusive(project: Path) -> None:
    lock = FileLock(str(FactoryPaths(project).locks / "pipeline-fixture.lock"))
    with lock:
        res = act.run_stage_sync(project, StageRequest(case="fixture", stage="validate"), limits=FAST)
    assert res.status == "failed" and res.reason == "pipeline_busy"
    assert _jobs(project) == [] and StageCache(project, "fixture").marker("validate") is None


# ----------------------------------------------------------------------------- failures and retries


def test_failed_stage_quarantines_outputs_forgets_the_record_and_is_not_rerun_by_a_redelivery(
    project: Path,
) -> None:
    _run_all(project)
    cache = StageCache(project, "fixture")
    work = FactoryPaths(project).work / "fixture"
    assert (work / "features.json").exists() and cache.record_path("features").exists()
    _params(
        project, features=[*FEATS, "Machine failure"]
    )  # the target as a feature: the leakage gate exits 2
    req = StageRequest(case="fixture", stage="features")
    res = act.run_stage_sync(project, req, limits=FAST)
    assert res.status == "failed" and res.reason == "stage_failed" and not res.trained
    assert res.quarantined and res.quarantined.startswith(".factory/quarantine/job-")
    q = project / res.quarantined
    assert (q / "outputs/.factory/work/fixture/features.json").exists() and (q / "QUARANTINE.json").exists()
    assert not (work / "features.json").exists() and not (work / "features").exists()  # moved, not copied
    assert not cache.record_path("features").exists() and cache.marker("features") is None
    jobs = {j.job_id: j for j in _jobs(project)}
    assert jobs[res.job_id].state == "failed" and jobs[res.job_id].exit_code not in (None, 0)  # type: ignore[index]
    n_jobs = len(jobs)
    # a second delivery of the same attempt does not run it again; the next attempt is the controller's call
    again = act.run_stage_sync(project, req, limits=FAST)
    assert again.status == "failed" and again.reason == "already_attempted" and again.job_id == res.job_id
    assert len(_jobs(project)) == n_jobs
    attempt2 = act.run_stage_sync(project, req.model_copy(update={"attempt": 2}), limits=FAST)
    assert attempt2.reason == "stage_failed" and attempt2.job_id != res.job_id
    assert len(_jobs(project)) == n_jobs + 1


def test_budget_denied_and_kill_switch_start_nothing(project: Path) -> None:
    _run_all(project, attempt=1)  # upstream outputs exist
    paths = FactoryPaths(project)
    with Ledger(paths.control_db) as led:
        Budget(led).set_limits("profile:lite", {"wall_seconds": 10}, source="test")  # below the hold (120 s)
    _change(project, "params_train")
    req = StageRequest(case="fixture", stage="train", budget_scopes=["profile:lite"])
    denied = act.run_stage_sync(project, req, limits=FAST)
    assert denied.status == "failed" and denied.reason == "budget_denied" and denied.budget == "denied"
    assert StageCache(project, "fixture").marker("train") is None
    with Ledger(paths.control_db) as led:
        assert led.get_job(denied.job_id).state == "failed"  # type: ignore[arg-type]
        assert led.get_job(denied.job_id).failure_class == "policy_denied"  # type: ignore[arg-type]
        Budget(led).set_limits("profile:lite", {"wall_seconds": 1800}, source="test")
        Budget(led).set_flag("stop", "1", actor="test", reason="kill switch test")
    # with the kill switch set a hold is refused outright (Budget.reserve), so nothing is created to release
    refused = act.run_stage_sync(project, req.model_copy(update={"attempt": 2}), limits=FAST)
    assert refused.status == "failed" and refused.reason == "budget_denied" and refused.budget == "denied"
    # without a hold the activity itself refuses to start while the switch is set
    plain = StageRequest(case="fixture", stage="train", attempt=3)
    stopped = act.run_stage_sync(project, plain, limits=FAST)
    assert stopped.status == "cancelled" and stopped.reason == "kill_switch" and stopped.budget == "none"
    with Ledger(paths.control_db) as led:
        job = led.get_job(stopped.job_id)  # type: ignore[arg-type]
        assert job.state == "cancelled" and job.pid is None  # never spawned
    assert StageCache(project, "fixture").marker("train") is None


# ----------------------------------------------------------------------------- J02-S3: lost response


def test_second_delivery_after_a_lost_response_returns_the_recorded_result_and_runs_nothing(
    project: Path,
) -> None:
    req = StageRequest(case="fixture", stage="validate")
    first = act.run_stage_sync(project, req, limits=FAST)
    assert first.status == "ran"
    # the response is lost; Temporal (or the controller) delivers the same request again
    second = act.run_stage_sync(project, req, limits=FAST)
    assert second.status == "hit" and not second.trained and second.job_id is None
    assert second.output_digests == first.output_digests and second.cache_key == first.cache_key
    assert len(_jobs(project)) == 1  # one process in the whole history


def test_an_exception_after_the_child_started_stops_it_resolves_the_marker_and_blocks_a_blind_restart(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Item 1: an exception between the marker and the recorded outcome terminates the child, closes the
    ledger job, and rewrites the marker as `failed_unrecorded` (never `running` without an owner)."""
    started: list[Any] = []

    def die(self: Executor, job_id: str, proc: Any, limits: Limits) -> Any:
        started.append(proc)
        raise RuntimeError("simulated failure in the supervisor")

    req = StageRequest(case="fixture", stage="validate")
    with monkeypatch.context() as m:
        m.setattr(Executor, "supervise", die)
        with pytest.raises(RuntimeError, match="simulated failure"):
            act.run_stage_sync(project, req, limits=FAST)
    assert started[0].poll() is not None  # the child was stopped, not orphaned
    cache = StageCache(project, "fixture")
    status = cache.marker_status("validate")
    assert status.state == "failed_unrecorded" and status.doc is not None
    assert status.doc["reason"] == "internal_error" and status.doc["job_id"]
    jobs = _jobs(project)
    assert len(jobs) == 1 and jobs[0].state == "failed" and jobs[0].failure_class == "implementation_bug"

    second = act.run_stage_sync(project, req, limits=FAST)  # a redelivery gets an explicit reason
    assert second.status == "failed" and second.reason == "failed_unrecorded" and not second.trained
    assert second.job_id == jobs[0].job_id and second.note == "internal_error"
    assert len(_jobs(project)) == 1
    # the controller releases the stage (audited); the failed attempt itself is still not rerun
    assert cache.clear_marker("validate", "controller_cleared") is True
    third = act.run_stage_sync(project, req, limits=FAST)
    assert third.status == "failed" and third.reason == "already_attempted" and len(_jobs(project)) == 1
    fourth = act.run_stage_sync(project, req.model_copy(update={"attempt": 2}), limits=FAST)
    assert fourth.status == "ran" and fourth.cache == "recorded" and len(_jobs(project)) == 2
    audit = [json.loads(x) for x in cache.audit_path.read_text().splitlines()]
    assert [e["action"] for e in audit] == ["resolve", "clear_marker"]


def test_a_marker_without_a_ledger_job_still_blocks_a_second_start(project: Path) -> None:
    """The worker died after the in-progress marker was written and before the ledger job existed: only
    the marker knows. The second delivery refuses and creates no job."""
    req = StageRequest(case="fixture", stage="validate")
    spec = spec_for_case("fixture", root=project)
    cache = StageCache(project, "fixture")
    key = cache.key(spec, "validate", yaml.safe_load((project / "pipelines/fixture/params.yaml").read_text()))
    assert cache.begin("validate", key, 1)  # owned by this (live) process
    res = act.run_stage_sync(project, req, limits=FAST)
    assert res.status == "failed" and res.reason == "previous_attempt_unresolved" and res.job_id is None
    assert res.note == "owner_live" and _jobs(project) == []
    assert not (FactoryPaths(project).work / "fixture/validate.json").exists()  # nothing ran
    # the owner is gone (the worker was killed): the explicit reason, still no start, still no job
    doc = cache.marker("validate")
    assert doc is not None
    doc["owner"]["create_time"] = 1.0
    cache.marker_path("validate").write_text(json.dumps(doc))
    dead = act.run_stage_sync(project, req, limits=FAST)
    assert dead.status == "failed" and dead.reason == "owner_dead" and _jobs(project) == []
    assert cache.clear_marker("validate", "controller_cleared")
    assert act.run_stage_sync(project, req, limits=FAST).status == "ran"


# ----------------------------------------------------------------------------- J02-S3: cancellation

_TREE = """
import os, pathlib, signal, subprocess, sys, time
wd = pathlib.Path(sys.argv[sys.argv.index("--workdir") + 1])
def on_term(*_):
    (wd / "term_received").write_text(str(time.time()))
signal.signal(signal.SIGTERM, on_term)  # the leader ignores SIGTERM: only SIGKILL stops it
grand = subprocess.Popen([sys.executable, "-c",
    "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(300)"])
(wd / "pids").write_text(f"{os.getpid()} {grand.pid}")
time.sleep(300)
"""


class _TreeOperation(Operation):  # type: ignore[misc]
    """A stage-like child: a leader and a grandchild in one process group, both ignoring SIGTERM."""

    def argv(self, payload: Any, token: str, job_dir: Path) -> list[str]:
        return [sys.executable, "-c", _TREE, "--workdir", str(job_dir), "--job-token", token]


def _tree_override() -> act.ChildOverride:
    return act.ChildOverride(_TreeOperation("tests.tree"), {})


def _procs_override(behaviour: str, **args: object) -> act.ChildOverride:
    op = Operation("mlops_factory.testing.procs", frozenset({"seconds", "mib"}), needs_heartbeat=True)
    return act.ChildOverride(op, {"positional": [behaviour], "args": args})


async def _until(pred: Callable[[], bool], timeout: float = 60.0) -> None:
    end = time.monotonic() + timeout
    while not pred():
        if time.monotonic() > end:
            raise AssertionError("condition not reached in time")
        await asyncio.sleep(0.05)


def _alive(pid: int) -> bool:
    try:
        return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


@pytest.fixture
def upstream(project: Path) -> Path:
    """validate, split and features have run; `train` is next."""
    for stage in ("validate", "split", "features"):
        assert (
            act.run_stage_sync(project, StageRequest(case="fixture", stage=stage), limits=FAST).status
            == "ran"
        )
    return project


@pytest.fixture
def staged(upstream: Path) -> Path:
    """`train` is next, and its output directory holds a partial file."""
    project = upstream
    model = FactoryPaths(project).work / "fixture/model"
    model.mkdir(parents=True)
    (model / "model.json.partial").write_text("half-written")
    return project


def test_cancelling_the_activity_kills_the_process_group_quarantines_outputs_and_settles_the_budget(
    staged: Path,
) -> None:
    paths = FactoryPaths(staged)
    with Ledger(paths.control_db) as led:
        Budget(led).set_limits("profile:lite", {"wall_seconds": 1800}, source="test")
    beats: list[Any] = []
    activities = act.StageActivities(
        staged, limits=FAST, heartbeat_seconds=0.2, cleanup_timeout=60, child=_tree_override()
    )
    req = StageRequest(case="fixture", stage="train", budget_scopes=["profile:lite"], request_id="req-1")

    async def scenario() -> tuple[float, str]:
        env = ActivityEnvironment()
        env.on_heartbeat = lambda *a: beats.append(a)
        task = asyncio.ensure_future(env.run(activities.run_stage, req))
        await _until(lambda: any(paths.jobs.glob("*/pids")) and len(beats) >= 1)
        pids_file = next(paths.jobs.glob("*/pids"))
        leader, grand = (int(x) for x in pids_file.read_text().split())
        assert _alive(leader) and _alive(grand)
        t0 = time.monotonic()
        env.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        elapsed = time.monotonic() - t0
        await _until(lambda: not _alive(leader) and not _alive(grand), 10)
        return elapsed, str(pids_file.parent)

    elapsed, job_dir = asyncio.run(scenario())
    # SIGTERM was delivered (both processes ignore it), the grace period passed, then SIGKILL
    assert (Path(job_dir) / "term_received").exists()
    assert 0.9 <= elapsed < 30, elapsed
    res = activities.last_cancelled
    assert res is not None and res.status == "cancelled" and res.reason == "cancelled" and not res.trained
    assert res.budget == "settled" and res.job_id
    # partial outputs are quarantined, not left in the workspace
    assert not (paths.work / "fixture/model").exists()
    assert res.quarantined and res.quarantined.startswith(".factory/quarantine/")
    q = staged / res.quarantined
    assert (q / "outputs/.factory/work/fixture/model/model.json.partial").read_text() == "half-written"
    assert (q / "QUARANTINE.json").exists()
    # the stage cache holds no record for it and no marker
    cache = StageCache(staged, "fixture")
    assert not cache.record_path("train").exists() and cache.marker("train") is None
    # the ledger: cancelled by the activity, exit by signal, hold charged with the real wall time
    with Ledger(paths.control_db) as led:
        job = led.get_job(res.job_id)
        assert job.state == "cancelled" and job.cancel_requested and job.failure_class == "cancelled"
        assert job.exit_code is not None and job.exit_code < 0  # killed, not a clean exit
        events = json.dumps(led.events(res.job_id))
        assert '"cancel_requested": 1' in events  # the watcher wrote the request; the executor acted on it
        used, _unknown = Budget(led).usage("profile:lite")
        assert 0 < used["wall_seconds"] < FAST.wall_seconds  # actual, not the 120 s hold
        assert Budget(led).state(job.reservation_id) == "committed"  # type: ignore[arg-type]
    assert beats, "the activity heartbeated while the stage ran"


def test_a_child_that_obeys_sigterm_stops_inside_the_grace_period(staged: Path) -> None:
    paths = FactoryPaths(staged)
    limits = Limits(wall_seconds=120, grace_seconds=8.0, poll_seconds=0.1)
    activities = act.StageActivities(
        staged, limits=limits, heartbeat_seconds=0.2, child=_procs_override("spawn_grandchild", seconds=120)
    )
    req = StageRequest(case="fixture", stage="train")

    async def scenario() -> float:
        env = ActivityEnvironment()
        task = asyncio.ensure_future(env.run(activities.run_stage, req))
        await _until(lambda: any(paths.jobs.glob("*/started")))
        await asyncio.sleep(1.0)  # let the grandchild spawn
        job_dir = next(paths.jobs.glob("*/started")).parent
        leader = int((job_dir / "started").read_text())
        family = [p.pid for p in psutil.Process(leader).children(recursive=True)]
        assert family
        t0 = time.monotonic()
        env.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        elapsed = time.monotonic() - t0
        await _until(lambda: not any(_alive(p) for p in [leader, *family]), 10)
        return elapsed

    assert asyncio.run(scenario()) < 6.0  # well inside the 8 s grace: SIGTERM did the work
    assert activities.last_cancelled is not None and activities.last_cancelled.status == "cancelled"


def test_cancel_before_the_start_releases_the_hold_and_spawns_nothing(staged: Path) -> None:
    import threading

    paths = FactoryPaths(staged)
    with Ledger(paths.control_db) as led:
        Budget(led).set_limits("profile:lite", {"wall_seconds": 1800}, source="test")
    event = threading.Event()
    event.set()
    res = act.run_stage_sync(
        staged,
        StageRequest(case="fixture", stage="train", budget_scopes=["profile:lite"]),
        cancel_event=event,
        limits=FAST,
        child=_tree_override(),
    )
    assert res.status == "cancelled" and res.reason == "cancelled_before_start" and res.budget == "released"
    with Ledger(paths.control_db) as led:
        job = led.get_job(res.job_id)  # type: ignore[arg-type]
        assert job.state == "cancelled" and job.pid is None
        assert Budget(led).usage("profile:lite")[0].get("wall_seconds", 0) == 0
    assert not list(paths.jobs.glob("*/pids"))
    assert (paths.work / "fixture/model/model.json.partial").exists()  # nothing ran, nothing was moved


@pytest.mark.parametrize(
    ("override", "limits", "reason"),
    [
        (
            _procs_override("sleep", seconds=60),
            Limits(wall_seconds=1.5, grace_seconds=1, poll_seconds=0.1),
            "timeout",
        ),
        (
            _procs_override("alloc", seconds=60, mib=400),
            Limits(wall_seconds=60, rss_bytes=150 * 1024**2, grace_seconds=1, poll_seconds=0.1),
            "resource_limit",
        ),
        (_procs_override("device_error"), FAST, "device_error"),
        (_procs_override("fail"), FAST, "stage_failed"),
    ],
)
def test_wall_time_rss_and_failures_are_classified_and_the_hold_is_charged(
    staged: Path, override: act.ChildOverride, limits: Limits, reason: str
) -> None:
    paths = FactoryPaths(staged)
    with Ledger(paths.control_db) as led:
        Budget(led).set_limits("profile:lite", {"wall_seconds": 1800}, source="test")
    res = act.run_stage_sync(
        staged,
        StageRequest(case="fixture", stage="train", budget_scopes=["profile:lite"]),
        limits=limits,
        child=override,
    )
    assert res.status == "failed" and res.reason == reason and not res.trained
    assert res.budget == "settled" and res.quarantined  # the partial output was moved aside
    assert not (paths.work / "fixture/model").exists()
    assert StageCache(staged, "fixture").marker("train") is None


# ============================================================================= review follow-up (2026-11-21)


def _marker_state(root: Path, stage: str) -> str:
    return str(StageCache(root, "fixture").marker_status(stage).state)


def test_a_ledger_failure_after_the_marker_does_not_strand_the_stage(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PoC p1: `submit_job` raising (a locked database) used to leave `running` forever, with no job."""
    req = StageRequest(case="fixture", stage="validate")

    def locked(self: Ledger, *a: Any, **k: Any) -> Any:
        raise LedgerError("database is locked")

    with monkeypatch.context() as m:
        m.setattr(Ledger, "submit_job", locked)
        with pytest.raises(LedgerError):
            act.run_stage_sync(project, req, limits=FAST)
    status = StageCache(project, "fixture").marker_status("validate")
    assert status.state == "failed_unrecorded" and status.doc is not None  # resolved, not `running`
    assert status.doc["reason"] == "internal_error" and status.doc["job_id"] is None
    assert _jobs(project) == []
    again = act.run_stage_sync(project, req, limits=FAST)
    assert again.status == "failed" and again.reason == "failed_unrecorded" and again.job_id is None
    assert StageCache(project, "fixture").clear_marker("validate", "ledger_was_locked")
    assert act.run_stage_sync(project, req, limits=FAST).status == "ran"  # nothing was ever started before


def test_a_failing_ledger_close_does_not_turn_a_finished_stage_into_an_error(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_close(self: Ledger) -> None:
        raise RuntimeError("close failed")

    with monkeypatch.context() as m:
        m.setattr(Ledger, "close", broken_close)
        res = act.run_stage_sync(project, StageRequest(case="fixture", stage="validate"), limits=FAST)
    assert res.status == "ran" and res.cache == "recorded"
    assert _marker_state(project, "validate") == "none"


def test_outputs_that_cannot_be_recorded_are_quarantined_and_the_marker_is_released(
    project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`cache.record` raising (a symlinked output, a full disk) is a failed result, not a stranded stage."""
    req = StageRequest(case="fixture", stage="validate")

    def refuse(self: StageCache, *a: Any, **k: Any) -> Any:
        raise PipelineSpecError("validate.json: a symlink is not hashed")

    with monkeypatch.context() as m:
        m.setattr(StageCache, "record", refuse)
        res = act.run_stage_sync(project, req, limits=FAST)
    assert res.status == "failed" and res.reason == "cache_record_failed" and res.cache == "not_recorded"
    assert res.quarantined and not (FactoryPaths(project).work / "fixture/validate.json").exists()
    assert _marker_state(project, "validate") == "none"
    assert act.run_stage_sync(project, req, limits=FAST).status == "ran"  # the stage can run again


_WORKER = """
import sys
from pathlib import Path
from mlops_factory.control.executor import Limits, Operation
from mlops_factory.orchestration import activities as act
from mlops_factory.orchestration.payloads import StageRequest

op = Operation("mlops_factory.testing.procs", frozenset({"seconds", "mib"}), needs_heartbeat=True)
act.run_stage_sync(
    Path(sys.argv[1]),
    StageRequest(case="fixture", stage="train"),
    limits=Limits(wall_seconds=120, grace_seconds=1.0, poll_seconds=0.1),
    child=act.ChildOverride(op, {"positional": ["sleep"], "args": {"seconds": 120}}),
)
"""


def test_a_killed_worker_leaves_an_owner_dead_marker_that_only_a_controller_can_clear(
    upstream: Path, tmp_path: Path
) -> None:
    """A real SIGKILL of the worker mid-run: no `finally` runs. The marker says `running` but its owner is
    gone, so a redelivery gets `owner_dead`, no second run starts, and the orphaned child (still carrying
    the job token) keeps the marker from being cleared until it is stopped."""
    paths = FactoryPaths(upstream)
    script = tmp_path / "worker.py"
    script.write_text(_WORKER)
    worker = subprocess.Popen([sys.executable, str(script), str(upstream)], env=dict(os.environ))
    cache = StageCache(upstream, "fixture")
    token = None
    try:
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            doc = cache.marker("train")
            if doc and doc.get("job_token") and any(paths.jobs.glob("*/started")):
                token = doc["job_token"]
                break
            time.sleep(0.1)
        assert token, "the worker never reached the supervised child"
        os.kill(worker.pid, signal.SIGKILL)
        worker.wait(timeout=30)
        assert cache.marker_status("train").state == "owner_dead"
        jobs = _jobs(upstream)
        assert len(jobs) == 4 and [j.state for j in jobs].count("running") == 1
        running = next(j for j in jobs if j.state == "running")

        req = StageRequest(case="fixture", stage="train")
        second = act.run_stage_sync(upstream, req, limits=FAST)
        assert second.status == "failed" and second.reason == "owner_dead" and not second.trained
        assert second.job_id == running.job_id and len(_jobs(upstream)) == 4  # no second run
        assert psutil_alive_with_token(token)  # the orphan is still running
        with pytest.raises(MarkerOwnerAlive):
            cache.clear_marker("train", "controller_cleared")
        assert act.reap_token_processes(token, 1.0) >= 1  # the controller stops the orphan first
        assert cache.clear_marker("train", "controller_cleared") is True
        # the ledger job is still `running` (reconciliation's business): it keeps blocking a blind start
        same_child = _procs_override("sleep", seconds=120)  # the redelivery carries the same payload
        third = act.run_stage_sync(upstream, req, limits=FAST, child=same_child)
        assert third.status == "failed" and third.reason == "previous_attempt_unresolved"
        assert len(_jobs(upstream)) == 4 and _marker_state(upstream, "train") == "none"
    finally:
        if worker.poll() is None:
            worker.kill()
            worker.wait()
        if token:
            act.reap_token_processes(token, 1.0)


def psutil_alive_with_token(token: str) -> bool:
    from mlops_factory.orchestration.stagecache import processes_with_token

    return bool(processes_with_token(token))


@pytest.mark.parametrize("edit", ["params", "code_dep"])
def test_an_edit_during_the_run_is_never_cached_under_the_old_key(
    upstream: Path, monkeypatch: pytest.MonkeyPatch, edit: str
) -> None:
    """PoC p3: params edited after the key was computed and before the child read them used to be recorded
    under the OLD key, so reverting the edit served a model trained on other params as a hit."""
    work = FactoryPaths(upstream).work / "fixture"
    real_start = Executor.start

    def start_after_edit(self: Executor, job_id: str) -> Any:
        if edit == "params":
            _params(upstream, train={"scale": 2.0})
        else:
            with (upstream / "uv.lock").open("a") as fh:
                fh.write("\n# edited during the run\n")
        return real_start(self, job_id)

    req = StageRequest(case="fixture", stage="train")
    with monkeypatch.context() as m:
        m.setattr(Executor, "start", start_after_edit)
        res = act.run_stage_sync(upstream, req, limits=FAST)
    assert res.status == "ran" and res.trained  # it did run ...
    assert res.reason == "inputs_changed" and res.cache == "inputs_changed_during_run"
    assert res.output_digests == {}  # ... but nothing was recorded
    assert not StageCache(upstream, "fixture").record_path("train").exists()
    edited = json.loads((work / "model/model.json").read_text())["value"]
    if edit == "params":
        _params(upstream, train={"scale": 1.0})  # revert the edit
    again = act.run_stage_sync(upstream, req.model_copy(update={"attempt": 2}), limits=FAST)
    assert again.status == "ran" and again.reason == "executed" and again.miss_reason == "no_record"
    assert again.cache == "recorded" and again.trained  # a real run, never a hit on a stale entry
    fresh = json.loads((work / "model/model.json").read_text())["value"]
    if edit == "params":
        assert edited == pytest.approx(2 * fresh) and edited != fresh
    # the honest run is now cached: a redelivery is a hit
    assert act.run_stage_sync(upstream, req.model_copy(update={"attempt": 3}), limits=FAST).status == "hit"


def test_a_truncated_record_with_deleted_outputs_reruns_the_stage(project: Path) -> None:
    """PoC p2 B: a record with `outputs: []` used to pass as a hit although the files were gone."""
    _run_all(project)
    cache = StageCache(project, "fixture")
    rp = cache.record_path("features")
    doc = json.loads(rp.read_text())
    rp.write_text(json.dumps({**doc, "outputs": []}))
    work = FactoryPaths(project).work / "fixture"
    shutil.rmtree(work / "features")
    (work / "features.json").unlink()
    res = act.run_stage_sync(project, StageRequest(case="fixture", stage="features"), limits=FAST)
    assert res.status == "ran" and res.miss_reason == "outputs_mismatch" and res.cache == "recorded"
    assert (work / "features.json").exists() and (work / "features/dev.parquet").exists()
    rp.write_text(
        json.dumps({**doc, "outputs": [*doc["outputs"], {"path": "pyproject.toml", "digest": doc["key"]}]})
    )
    again = act.run_stage_sync(
        project, StageRequest(case="fixture", stage="features", attempt=2), limits=FAST
    )
    assert again.status == "ran" and again.miss_reason == "outputs_mismatch"


_DAEMON = """
import os, pathlib, sys, time
wd = pathlib.Path(sys.argv[sys.argv.index("--workdir") + 1])
pid = os.fork()
if pid == 0:
    os.setsid()  # a new session: the executor's process-group signal cannot reach it
    if os.fork() != 0:
        os._exit(0)  # double fork: the daemon is re-parented and not a child of the stage
    (wd / "daemon").write_text(str(os.getpid()))
    time.sleep(120)
    os._exit(0)
os.waitpid(pid, 0)
if EXIT_AFTER:
    while not (wd / "daemon").exists():
        time.sleep(0.02)
    sys.exit(0)
time.sleep(120)
"""


def _daemon_override(*, exit_after: bool) -> act.ChildOverride:
    script = _DAEMON.replace("EXIT_AFTER", repr(exit_after))

    class Op(Operation):  # type: ignore[misc]
        def argv(self, payload: Any, token: str, job_dir: Path) -> list[str]:
            return [sys.executable, "-c", script, "--workdir", str(job_dir), "--job-token", token]

    return act.ChildOverride(Op("tests.daemon"), {})


def test_a_setsid_double_fork_daemon_does_not_survive_a_cancel(upstream: Path) -> None:
    """PoC p5: the executor signals the process group, which a setsid() grandchild has left. The activity
    sweeps by the job token in the environment. (Processes that scrub the token stay out of reach.)"""
    paths = FactoryPaths(upstream)
    activities = act.StageActivities(
        upstream, limits=FAST, heartbeat_seconds=0.2, child=_daemon_override(exit_after=False)
    )
    daemon: list[int] = []

    async def scenario() -> None:
        env = ActivityEnvironment()
        task = asyncio.ensure_future(
            env.run(activities.run_stage, StageRequest(case="fixture", stage="train"))
        )
        await _until(lambda: any(paths.jobs.glob("*/daemon")))
        daemon.append(int(next(paths.jobs.glob("*/daemon")).read_text()))
        assert _alive(daemon[0]) and psutil.Process(daemon[0]).ppid() == 1  # re-parented: not our child
        env.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await _until(lambda: not _alive(daemon[0]), 10)

    try:
        asyncio.run(scenario())
    finally:
        if daemon and _alive(daemon[0]):
            os.kill(daemon[0], signal.SIGKILL)
    assert not _alive(daemon[0])
    assert activities.last_cancelled is not None and activities.last_cancelled.status == "cancelled"
    assert activities.last_cancelled.note == "orphans_killed"


def test_a_setsid_double_fork_daemon_does_not_survive_a_normal_exit(upstream: Path) -> None:
    paths = FactoryPaths(upstream)
    shutil.rmtree(paths.work / "fixture/model", ignore_errors=True)
    res = act.run_stage_sync(
        upstream,
        StageRequest(case="fixture", stage="train"),
        limits=FAST,
        child=_daemon_override(exit_after=True),
    )
    daemon = int(next(paths.jobs.glob("*/daemon")).read_text())
    try:
        assert not _alive(daemon)  # swept before the result was returned
        assert res.status == "failed" and res.reason == "output_missing" and res.note == "orphans_killed"
    finally:
        if _alive(daemon):
            os.kill(daemon, signal.SIGKILL)
