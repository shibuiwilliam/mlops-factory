"""A06-S2 (M11): the ten steps of Quick modeling run end to end on small synthetic tables, in a real temporary
project (real exclusive lease, real kill switch, real ledger, a real local MLflow store; no network).

A06-S2  a classification and a regression table go from intake to report in one call. Every run gets its
        own directory `{YYYYMMDD}-{uuid4}`, its own MLflow experiment `quick/<run id>`, its own audit events
        in the control ledger (and no job or budget row) and its own report. Two runs never share anything:
        removing one leaves the other whole, and the same request twice makes two runs with the same
        numbers. A run that stopped or crashed continues with the completed steps skipped: the checkpoints
        of the completed steps are the same bytes afterwards, the audit events of a step are not repeated,
        the test split is evaluated once (the claim and the saved predictions survive a crash after
        `final`), a kill switch stops before the test split is claimed and a resume continues from there. A
        succeeded run returns its stored result, a failed run is not resumed, and `quick report` and `run`
        exclude each other.

The pytest process never imports xgboost or lightgbm: the booster families are switched off with
`FACTORY_QUICK_DISABLE_BOOSTERS=1` (the end-to-end run with boosters belongs to a child process).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import subprocess
import sys
import textwrap
import uuid
from collections.abc import Callable, Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from mlops_factory.control.budget import STOP_FLAG, Budget
from mlops_factory.control.ledger import Ledger
from mlops_factory.paths import FactoryPaths
from mlops_factory.quick import pipeline, record
from mlops_factory.quick.errors import QuickError, Reason
from mlops_factory.quick.ids import RUN_ID_RE, QuickPaths, mlflow_experiment
from mlops_factory.quick.manifest import RunStore
from mlops_factory.quick.request import QuickRequest
from mlops_factory.quick.results import STEP_NAMES, FinalResult
from mlops_factory.tracking.mlflow_adapter import TAG_TRIAL

CANARY = "CANARY_a06c0de"
TRIALS = 4
N = 140


class Crash(BaseException):  # a process that dies: not an Exception, so nothing handles it
    pass


# ----------------------------------------------------------------------------- the data


def classification_frame() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    x1, x2 = rng.normal(size=N), rng.normal(size=N)
    kind = rng.choice([f"{CANARY}-u", f"{CANARY}-v", f"{CANARY}-w"], size=N)
    y = (x1 + 0.6 * rng.normal(size=N) > 0).astype(int)
    return pd.DataFrame({"x1": x1, "x2": x2, "kind": kind, "y": y})


def regression_frame() -> pd.DataFrame:
    rng = np.random.default_rng(12)
    x1, x2 = rng.normal(size=N), rng.normal(size=N)
    kind = rng.choice([f"{CANARY}-u", f"{CANARY}-v"], size=N)
    return pd.DataFrame({"x1": x1, "x2": x2, "kind": kind, "y": 2 * x1 - x2 + 0.3 * rng.normal(size=N)})


def write_csv(root: Path, name: str, frame: pd.DataFrame) -> Path:
    path = root / name
    frame.to_csv(path, index=False)
    return path


class World:
    """A temporary project with its factory paths."""

    def __init__(self, root: Path) -> None:
        root.mkdir(parents=True, exist_ok=True)
        self.paths = FactoryPaths(root)
        self.cls_csv = write_csv(root, "cls.csv", classification_frame())
        self.reg_csv = write_csv(root, "reg.csv", regression_frame())

    def cls_request(self, **kw: Any) -> QuickRequest:
        return QuickRequest(data=str(self.cls_csv), target="y", trials=TRIALS, minutes=2, **kw)

    def reg_request(self, **kw: Any) -> QuickRequest:
        return QuickRequest(data=str(self.reg_csv), target="y", trials=TRIALS, minutes=2, **kw)

    # ---- what a test looks at
    def run_dir(self, run_id: str) -> Path:
        return QuickPaths(self.paths, run_id).run_dir

    def store(self, run_id: str) -> RunStore:
        return RunStore(QuickPaths(self.paths, run_id))

    def events(self, run_id: str) -> list[dict[str, Any]]:
        with Ledger(self.paths.control_db) as led:
            return [e for e in led.events(run_id) if e["entity"] == "quick_run"]

    def table_counts(self) -> dict[str, int]:
        with Ledger(self.paths.control_db) as led:
            return {
                t: int(led.conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0])
                for t in (
                    "jobs",
                    "trials",
                    "requests",
                    "reservations",
                    "reservation_scopes",
                    "charges",
                    "outbox",
                )
            }

    def lease_rows(self) -> int:
        with Ledger(self.paths.control_db) as led:
            return int(led.conn.execute("SELECT COUNT(*) FROM leases").fetchone()[0])

    def set_kill_switch(self, value: str) -> None:
        with Ledger(self.paths.control_db) as led:
            Budget(led).set_flag(STOP_FLAG, value, actor="test", reason="a06 test")

    def tracking(self) -> Any:
        return record.open_tracking(self.paths)

    def experiment_runs(self, run_id: str) -> dict[str, Any]:
        client = self.tracking().client
        experiment = client.get_experiment_by_name(mlflow_experiment(run_id))
        assert experiment is not None
        found = client.search_runs([experiment.experiment_id], max_results=1000)
        return {r.data.tags[TAG_TRIAL]: r for r in found}

    def run_ids(self) -> list[str]:
        root = self.paths.factory / "quick"
        return sorted(p.name for p in root.iterdir()) if root.exists() else []


def snapshot(directory: Path) -> dict[str, bytes]:
    return {
        p.relative_to(directory).as_posix(): p.read_bytes()
        for p in sorted(directory.rglob("*"))
        if p.is_file()
    }


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def _boosters_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FACTORY_QUICK_DISABLE_BOOSTERS", "1")
    monkeypatch.setenv("FACTORY_NO_NETWORK", "1")


@pytest.fixture(scope="module", autouse=True)
def _module_env() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("FACTORY_QUICK_DISABLE_BOOSTERS", "1")
        mp.setenv("FACTORY_NO_NETWORK", "1")
        yield


def crash_before(step: str) -> Callable[[str], None]:
    def hook(name: str) -> None:
        if name == step:
            raise Crash

    return hook


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> World:
    return World(tmp_path_factory.mktemp("a06") / "proj")


@pytest.fixture(scope="module")
def cls_run(world: World) -> pipeline.QuickRun:
    return pipeline.run_quick(world.paths, world.cls_request())


@pytest.fixture(scope="module")
def reg_run(world: World) -> pipeline.QuickRun:
    return pipeline.run_quick(world.paths, world.reg_request())


# ======================================================================================= A06-S2


@pytest.mark.parametrize("kind", ["cls", "reg"])
def test_s2_a_table_goes_from_intake_to_report_in_one_call(
    world: World, cls_run: pipeline.QuickRun, reg_run: pipeline.QuickRun, kind: str
) -> None:
    qr, task, metric = (
        (cls_run, "binary", "average_precision") if kind == "cls" else (reg_run, "regression", "mae")
    )
    run_id = qr.run_id
    assert qr.action == "new" and qr.outcome.state == "succeeded" and qr.outcome.exit_code == 0
    assert qr.outcome.reason is None and qr.outcome.exception is None
    assert qr.outcome.ran == list(STEP_NAMES)
    # the name of the run: {YYYYMMDD}-{uuid4}, today's local date, a version 4 uuid
    assert RUN_ID_RE.fullmatch(run_id)
    date, _, rest = run_id.partition("-")
    assert date == datetime.now().strftime("%Y%m%d") and uuid.UUID(rest).version == 4
    # its own directory: the request, the manifest, one checkpoint per step and the stored copy of the data
    run_dir = world.run_dir(run_id)
    assert run_dir.is_dir() and run_dir.name == run_id
    assert (run_dir / "request.json").is_file() and (run_dir / "data" / "frame.parquet").is_file()
    assert sorted(p.stem for p in (run_dir / "steps").glob("*.json")) == sorted(STEP_NAMES)
    manifest = world.store(run_id).read_manifest()
    assert manifest.state == "succeeded" and manifest.attempt == 1 and manifest.exit_code == 0
    assert all(manifest.steps[n].state == "done" and manifest.steps[n].attempt == 1 for n in STEP_NAMES)
    assert manifest.test_evaluations == 1 and manifest.test_claim is not None
    assert manifest.test_claim.predictions_digest is not None
    assert set(manifest.artifacts) == {"final_predictions", "models", "study_db"}
    # the summary of the run is what the CLI prints
    summary = pipeline.summarize(qr.store)
    assert summary["task"] == task and summary["primary_metric"] == metric and summary["state"] == "succeeded"
    assert isinstance(summary["test_value"], float) and isinstance(summary["dummy_value"], float)
    assert isinstance(summary["linear_value"], float) and summary["best_family"] in {
        "hgb",
        "logistic",
        "ridge",
    }
    assert summary["verdict_vs_dummy"] in {"better", "worse", "no_detectable_difference", "inconclusive"}
    assert [s["state"] for s in summary["steps"]] == ["done"] * 10 and summary["reason"] is None
    final = qr.outcome.results["final"]
    assert isinstance(final, FinalResult) and final.test_evaluations == 1
    assert summary["test_value"] == final.test_value
    # the report is in its own place, with the charts, and carries no value of the table
    report_dir = QuickPaths(world.paths, run_id).report_dir
    assert report_dir == world.paths.reports / "quick" / run_id
    for name in ("report.md", "report.html", "summary.json"):
        assert (report_dir / name).is_file() and (report_dir / name).stat().st_size > 0
    assert list((report_dir / "charts").glob("*.png"))
    assert summary["report"] == f".factory/reports/quick/{run_id}/report.md"
    assert summary["summary"] == f".factory/reports/quick/{run_id}/summary.json"
    parsed = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
    assert isinstance(parsed, dict)
    for path in (*report_dir.rglob("*.md"), *report_dir.rglob("*.html"), *report_dir.rglob("*.json")):
        assert CANARY not in path.read_text(encoding="utf-8"), path.name
    # MLflow: one experiment `quick/<run id>` with the baselines, every trial and the final
    runs = world.experiment_runs(run_id)
    keys = {k.removeprefix(f"quick-{run_id}-") for k in runs}
    assert {"baseline-dummy", "baseline-linear", "final"} <= keys
    trials = [k for k in keys if "-trial-" in k]
    assert len(trials) == TRIALS == qr.outcome.results["tune"].trials_requested  # type: ignore[attr-defined]
    assert all(r.data.tags["quick"] == "1" for r in runs.values())
    # the resources are the ones stored by the steps (the process maximum, written once into the checkpoint
    # file), not a new measurement by the record step
    stored = json.loads((run_dir / "logs" / "resources.json").read_text(encoding="utf-8"))
    final_run = runs[f"quick-{run_id}-final"]
    assert final_run.data.metrics["peak_rss_mib_process"] == pytest.approx(stored["peak_rss_mib"])
    assert stored["wall_seconds"] > 0
    # the ledger: audit events only, started, one step_done per step, finished
    events = world.events(run_id)
    assert [e["kind"] for e in events] == ["started", *["step_done"] * 10, "finished"]
    assert [e["detail"]["step"] for e in events if e["kind"] == "step_done"] == list(STEP_NAMES)
    assert {e["actor"] for e in events} == {"quick"} and all(e["detail"]["attempt"] == 1 for e in events)
    assert events[-1]["detail"]["primary_metric"] == metric
    assert CANARY not in json.dumps(events)
    counts = world.table_counts()
    assert counts["jobs"] == 0 and counts["reservations"] == 0 and counts["charges"] == 0
    assert world.lease_rows() == 0  # the training lease is released when the run ends


def test_s2_two_runs_are_independent_and_the_same_request_gives_the_same_numbers(
    world: World, cls_run: pipeline.QuickRun, reg_run: pipeline.QuickRun
) -> None:
    again = pipeline.run_quick(world.paths, world.cls_request())  # the same request, in the same project
    assert again.outcome.state == "succeeded"
    ids = {cls_run.run_id, reg_run.run_id, again.run_id}
    assert len(ids) == 3  # every run has its own id ...
    run_dirs = {world.run_dir(i) for i in ids}
    report_dirs = {QuickPaths(world.paths, i).report_dir for i in ids}
    studies = {QuickPaths(world.paths, i).study_path for i in ids}
    assert len(run_dirs) == len(report_dirs) == len(studies) == 3  # ... directory, report and study
    experiments = {mlflow_experiment(i) for i in ids}
    assert len(experiments) == 3
    for run_id in ids:
        runs = world.experiment_runs(run_id)
        assert runs and all(
            k.startswith(f"quick-{run_id}-") for k in runs
        )  # no run of another in my experiment
        assert {e["entity_id"] for e in world.events(run_id)} == {run_id}
    # the same data, request and seed: the same split and the same numbers
    a, b = cls_run.outcome.results, again.outcome.results
    assert a["split"].assignment_digest == b["split"].assignment_digest  # type: ignore[attr-defined]
    assert a["final"].test_value == pytest.approx(b["final"].test_value)  # type: ignore[attr-defined]
    assert a["tune"].best_family == b["tune"].best_family  # type: ignore[attr-defined]
    # removing one run leaves the others whole (a human deletes a run: nothing else refers to it)
    before = snapshot(QuickPaths(world.paths, reg_run.run_id).report_dir)
    n_reg_runs = len(world.experiment_runs(reg_run.run_id))
    shutil.rmtree(world.run_dir(again.run_id))
    shutil.rmtree(QuickPaths(world.paths, again.run_id).report_dir)
    assert not world.run_dir(again.run_id).exists()
    assert pipeline.summarize(reg_run.store)["state"] == "succeeded"
    assert snapshot(QuickPaths(world.paths, reg_run.run_id).report_dir) == before
    assert len(world.experiment_runs(reg_run.run_id)) == n_reg_runs
    assert world.experiment_runs(cls_run.run_id)
    listed = [r["run_id"] for r in pipeline.list_runs(world.paths)]
    assert again.run_id not in listed and {cls_run.run_id, reg_run.run_id} <= set(listed)


def test_s2_a_crashed_run_resumes_with_the_completed_steps_skipped(
    tmp_path: Path, cls_run: pipeline.QuickRun
) -> None:
    w = World(tmp_path / "proj")
    with pytest.raises(Crash):
        pipeline.run_quick(w.paths, w.cls_request(), before_step=crash_before("tune"))
    (run_id,) = w.run_ids()
    store = w.store(run_id)
    manifest = store.read_manifest()
    assert manifest.state == "running"  # a process that died leaves `running`
    done = ["intake", "profile", "split", "screen", "features", "baseline"]
    assert manifest.done_steps() == done and w.lease_rows() == 0
    steps_dir = w.run_dir(run_id) / "steps"
    before = snapshot(steps_dir)
    frame_before = sha(w.run_dir(run_id) / "data" / "frame.parquet")
    stamps = {n: (steps_dir / f"{n}.json").stat().st_mtime_ns for n in done}
    assert sorted(before) == sorted(f"{n}.json" for n in done)

    qr = pipeline.resume_quick(w.paths, run_id)
    assert qr.action == "continue" and qr.outcome.state == "succeeded" and qr.outcome.exit_code == 0
    assert qr.outcome.ran == ["tune", "final", "record", "report"]  # nothing completed is run again
    after = snapshot(steps_dir)
    assert {k: after[k] for k in before} == before  # the completed checkpoints are the same bytes ...
    assert {n: (steps_dir / f"{n}.json").stat().st_mtime_ns for n in done} == stamps  # ... never rewritten
    assert sha(w.run_dir(run_id) / "data" / "frame.parquet") == frame_before
    final = store.read_manifest()
    assert final.state == "succeeded" and final.attempt == 2
    assert all(final.steps[n].attempt == 1 for n in done)
    assert all(
        final.steps[n].attempt == 1 for n in ("tune", "final", "record", "report")
    )  # started once each
    # the audit events: one per step, none repeated by the resume, `started` once
    kinds = [e["kind"] for e in w.events(run_id)]
    assert kinds == ["started", *["step_done"] * 10, "finished"]
    # the continued run says what the uninterrupted run with the same inputs said
    expected = cls_run.outcome.results["final"]
    assert isinstance(expected, FinalResult) and isinstance(qr.outcome.results["final"], FinalResult)
    assert qr.outcome.results["final"].test_value == pytest.approx(expected.test_value)
    assert qr.outcome.results["split"].assignment_digest == cls_run.outcome.results["split"].assignment_digest  # type: ignore[attr-defined]
    # a succeeded run is not run again: the stored result comes back and nothing changes
    snap = snapshot(w.run_dir(run_id))
    n_events = len(w.events(run_id))
    stored = pipeline.resume_quick(w.paths, run_id)
    assert (
        stored.action == "return_stored" and stored.outcome.state == "succeeded" and stored.outcome.ran == []
    )
    assert stored.outcome.results["final"] == qr.outcome.results["final"]
    assert snapshot(w.run_dir(run_id)) == snap and len(w.events(run_id)) == n_events


def test_s2_the_kill_switch_stops_before_the_test_split_is_used_and_the_run_resumes(tmp_path: Path) -> None:
    w = World(tmp_path / "proj")

    def raise_the_switch(name: str) -> None:
        if name == "final":
            w.set_kill_switch("1")  # an operator stops the factory while the run is about to evaluate

    qr = pipeline.run_quick(w.paths, w.reg_request(), before_step=raise_the_switch)
    assert qr.outcome.state == "stopped" and qr.outcome.exit_code == 75
    assert qr.outcome.reason == "kill_switch_set"
    run_id = qr.run_id
    manifest = w.store(run_id).read_manifest()
    assert manifest.state == "stopped" and manifest.exit_code == 75
    assert manifest.test_claim is None and manifest.test_evaluations == 0  # the test split was not touched
    assert not (w.run_dir(run_id) / "steps" / "final_predictions.npz").exists()
    assert manifest.done_steps() == ["intake", "profile", "split", "screen", "features", "baseline", "tune"]
    assert w.lease_rows() == 0
    events = w.events(run_id)
    assert [e["kind"] for e in events].count("stopped") == 1 and events[-1]["kind"] == "stopped"
    assert events[-1]["detail"]["reason"] == "kill_switch_set"
    # while the switch is set, a resume stops at once (75), without a new attempt
    with pytest.raises(QuickError) as busy:
        pipeline.resume_quick(w.paths, run_id)
    assert busy.value.reason is Reason.kill_switch_set and busy.value.exit_code == 75
    assert busy.value.run_created and busy.value.run_id == run_id
    assert w.store(run_id).read_manifest().attempt == manifest.attempt
    # cleared: the run continues from the completed steps
    tune_bytes = (w.run_dir(run_id) / "steps" / "tune.json").read_bytes()
    w.set_kill_switch("0")
    done = pipeline.resume_quick(w.paths, run_id)
    assert done.outcome.state == "succeeded" and done.outcome.ran == ["final", "record", "report"]
    assert (w.run_dir(run_id) / "steps" / "tune.json").read_bytes() == tune_bytes
    final = w.store(run_id).read_manifest()
    assert final.test_evaluations == 1 and final.attempt == 2 and final.state == "succeeded"


def test_s2_a_crash_after_final_keeps_the_single_test_evaluation(tmp_path: Path) -> None:
    w = World(tmp_path / "proj")
    with pytest.raises(Crash):
        pipeline.run_quick(w.paths, w.cls_request(), before_step=crash_before("record"))
    (run_id,) = w.run_ids()
    store = w.store(run_id)
    manifest = store.read_manifest()
    assert manifest.done_steps()[-1] == "final" and manifest.test_claim is not None
    predictions = w.run_dir(run_id) / "steps" / "final_predictions.npz"
    claim, predictions_bytes, models = (
        manifest.test_claim,
        predictions.read_bytes(),
        manifest.artifacts["models"],
    )
    assert claim.predictions_digest is not None and manifest.test_evaluations == 1
    final_bytes = (w.run_dir(run_id) / "steps" / "final.json").read_bytes()

    qr = pipeline.resume_quick(w.paths, run_id)
    assert qr.outcome.state == "succeeded" and qr.outcome.ran == ["record", "report"]
    after = store.read_manifest()
    assert after.test_claim == claim and after.test_evaluations == 1  # the same declaration: used once
    assert predictions.read_bytes() == predictions_bytes and after.artifacts["models"] == models
    assert (w.run_dir(run_id) / "steps" / "final.json").read_bytes() == final_bytes
    assert [e["kind"] for e in w.events(run_id)] == ["started", *["step_done"] * 10, "finished"]
    # MLflow was written by the resumed record step, once per run
    runs = w.experiment_runs(run_id)
    assert f"quick-{run_id}-final" in runs and len(runs) == 3 + TRIALS


def test_s2_a_failed_run_stays_and_is_not_resumed(tmp_path: Path) -> None:
    w = World(tmp_path / "proj")
    frame = classification_frame().assign(y=1)  # a single class: refused by the profile
    one_class = write_csv(w.paths.root, "one.csv", frame)
    qr = pipeline.run_quick(w.paths, QuickRequest(data=str(one_class), target="y", trials=2, minutes=1))
    assert qr.outcome.state == "failed" and qr.outcome.exit_code == 1 and qr.outcome.reason == "single_class"
    run_id = qr.run_id
    manifest = w.store(run_id).read_manifest()
    assert manifest.state == "failed" and manifest.reason == "single_class"
    assert manifest.steps["intake"].state == "done" and manifest.steps["profile"].state == "failed"
    kinds = [e["kind"] for e in w.events(run_id)]
    assert kinds[0] == "started" and kinds[-1] == "failed"
    summary = pipeline.summarize(qr.store)
    assert summary["state"] == "failed" and summary["reason"] == "single_class"
    assert summary["test_value"] is None and summary["report"] is None  # nothing measured is invented
    with pytest.raises(QuickError) as refused:
        pipeline.resume_quick(w.paths, run_id)
    assert refused.value.reason is Reason.not_resumable and refused.value.exit_code == 1
    assert w.store(run_id).read_manifest().attempt == manifest.attempt


def test_s2_report_and_run_exclude_each_other_and_a_report_can_be_rebuilt(
    world: World, cls_run: pipeline.QuickRun
) -> None:
    run_id = cls_run.run_id
    paths = QuickPaths(world.paths, run_id)
    report_before = snapshot(paths.report_dir)
    run_before = snapshot(world.run_dir(run_id))
    n_runs = len(world.experiment_runs(run_id))
    # the per-run lock is held (by a run or by another report): rebuilding refuses with 73 and writes nothing
    with pipeline.run_lock(paths):
        with pytest.raises(QuickError) as busy:
            pipeline.regenerate_report(world.paths, run_id)
        assert busy.value.reason is Reason.lease_busy and busy.value.exit_code == 73
        with pytest.raises(QuickError) as busy_resume:
            pipeline.resume_quick(world.paths, run_id)
        assert busy_resume.value.exit_code == 73
    assert snapshot(paths.report_dir) == report_before
    # free: the report is rebuilt from the stored results: same bytes, the run itself untouched
    shutil.rmtree(paths.report_dir)
    summary = pipeline.regenerate_report(world.paths, run_id)
    assert snapshot(paths.report_dir) == report_before
    assert snapshot(world.run_dir(run_id)) == run_before
    assert summary["report"] == f".factory/reports/quick/{run_id}/report.md"
    assert len(world.experiment_runs(run_id)) == n_runs  # the record was not written again
    # a run that does not exist
    with pytest.raises(QuickError) as unknown:
        pipeline.regenerate_report(world.paths, "20200101-" + str(uuid.uuid4()))
    assert unknown.value.reason is Reason.run_not_found and unknown.value.exit_code == 64


@pytest.mark.parametrize("strategy", ["time", "group"])
def test_s2_a_time_or_group_split_runs_to_the_report(tmp_path: Path, strategy: str) -> None:
    w = World(tmp_path / "proj")
    frame = regression_frame()
    if strategy == "time":
        frame["when"] = pd.date_range("2024-01-01", periods=N, freq="D").strftime("%Y-%m-%d")
        frame.loc[[3, 70, 99], "when"] = None  # rows without a time sort last: they are in the test rows
        extra = {"time_column": "when"}
    else:
        frame["who"] = np.arange(N) % 28
        extra = {"group_column": "who"}
    csv = write_csv(w.paths.root, f"{strategy}.csv", frame)
    qr = pipeline.run_quick(w.paths, QuickRequest(data=str(csv), target="y", trials=2, minutes=1, **extra))
    assert qr.outcome.state == "succeeded", (qr.outcome.reason, qr.outcome.exception)
    split = qr.outcome.results["split"]
    final = qr.outcome.results["final"]
    assert split.strategy == strategy  # type: ignore[attr-defined]
    assert isinstance(final, FinalResult)
    assert final.interval.method == ("block_bootstrap" if strategy == "time" else "cluster_bootstrap")
    assert final.test_evaluations == 1 and final.test_value is not None
    assert (QuickPaths(w.paths, qr.run_id).report_dir / "report.md").is_file()


def test_s2_the_pytest_process_loaded_no_booster_library() -> None:
    assert "xgboost" not in sys.modules and "lightgbm" not in sys.modules


def test_s2_the_database_of_the_ledger_has_only_audit_rows_for_a_run(
    world: World, cls_run: pipeline.QuickRun
) -> None:
    with sqlite3.connect(world.paths.control_db) as conn:
        kinds = {
            row[0]
            for row in conn.execute("SELECT DISTINCT kind FROM events WHERE entity='quick_run'").fetchall()
        }
    assert kinds <= {"started", "step_done", "finished", "failed", "stopped"}


def test_s2_the_booster_families_run_end_to_end_in_a_fresh_process(tmp_path: Path) -> None:
    """The pytest process may not import xgboost or lightgbm, so the run with boosters is a child process
    (`python -I`, no `FACTORY_QUICK_DISABLE_BOOSTERS`): torch is not loaded, the four families share the
    trials (a missing OpenMP runtime would drop the two boosters with a warning, never fail the run)."""
    code = textwrap.dedent(
        """
        import json, sys
        from pathlib import Path
        import numpy as np, pandas as pd
        root = Path(sys.argv[1]); root.mkdir()
        rng = np.random.default_rng(1)
        x1, x2 = rng.normal(size=200), rng.normal(size=200)
        pd.DataFrame({"x1": x1, "x2": x2, "y": (x1 + 0.5 * rng.normal(size=200) > 0).astype(int)}).to_csv(
            root / "d.csv", index=False)
        from mlops_factory.paths import FactoryPaths
        from mlops_factory.quick import pipeline
        from mlops_factory.quick.request import QuickRequest
        qr = pipeline.run_quick(
            FactoryPaths(root), QuickRequest(data=str(root / "d.csv"), target="y", trials=8, minutes=2))
        tune = qr.outcome.results["tune"]
        print(json.dumps({
            "state": qr.outcome.state,
            "families": [[f.family, f.allocated_trials, f.completed] for f in tune.families],
            "warnings": [w.code for w in tune.warnings],
            "torch": "torch" in sys.modules,
        }))
        """
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code, str(tmp_path / "proj")],
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
        env={"FACTORY_NO_NETWORK": "1", "PATH": "/usr/bin:/bin"},
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out["state"] == "succeeded" and out["torch"] is False
    families = {name: (allocated, completed) for name, allocated, completed in out["families"]}
    assert {"hgb", "logistic"} <= set(families) and all(a == c for a, c in families.values())
    assert sum(a for a, _ in families.values()) == 8  # the trials are shared exactly
    if "lightgbm" in families:  # the boosters were available: all four families searched
        assert set(families) == {"hgb", "logistic", "lightgbm", "xgboost"} and out["warnings"] == []
    else:
        assert "booster_unavailable" in out["warnings"]
