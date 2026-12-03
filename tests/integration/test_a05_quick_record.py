"""A05-S3 (M11): the MLflow record of a Quick modeling run, in a real local MLflow store (SQLite, no network).

A05-S3  a run is recorded in its own experiment `quick/<run id>`: the baselines, every trial (a failed one
        too) and the final are MLflow runs with the params (request, family, seed, split strategy, digests),
        the metrics (valid, test, interval, differences, auxiliary; an undefined metric is omitted, never 0),
        the data digest as a dataset and the resources. The tags are `quick=1` (plus task, split strategy,
        step): none of ours starts with `factory.` or `mlflow.` (the adapter's identity tags are the only
        `factory.*`). Recording again, also through a new adapter (a resume), changes nothing; a crash in
        the middle is completed; a run that is FINISHED is never rewritten (a changed value is a
        `TrackingConflict`). Two runs are independent. Nothing of the data is in the store (a canary planted
        in feature values, categories, ids, a column name and the data path is searched in the whole
        SQLite dump and in the artifacts), the model Registry is untouched, the ledger gets no row, and the
        report files are attached to the final run once.

Since P07 the record is written through the ExperimentTracker port (`record.open_tracker`, from the
composition root, over the same SQLite store, never a server); the assertions read the MLflow run objects
directly, so they check that the runs are the ones the direct `MlflowTracking` path wrote. A failure keeps
today's exception (the port error's cause), so a failed record step records the same exception name as before
the port (`TrackingConflict` in the manifest and the ledger's `failed` event).

The inputs are the ones of the unit test (`make_inputs`: the real profile, split, screen and feature steps on
a frame with canaries; hand-built baseline, tune and final results).
"""

from __future__ import annotations

import importlib.util
import json
import re
import sqlite3
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.paths import FactoryPaths
from mlops_factory.ports.tracking import ExperimentTracker
from mlops_factory.quick import record, report
from mlops_factory.quick.errors import QuickError, Reason
from mlops_factory.quick.ids import QuickPaths, mlflow_experiment, new_run_id, trial_key
from mlops_factory.quick.manifest import RunManifest, RunStore
from mlops_factory.quick.report import ReportInputs, load_report_inputs, write_report
from mlops_factory.quick.results import MetricInterval, TrialPoint
from mlops_factory.tracking.mlflow_adapter import TAG_TRIAL, MlflowTracking, TrackingConflict

_UNIT = Path(__file__).resolve().parents[1] / "unit" / "test_a05_quick_report.py"
_spec = importlib.util.spec_from_file_location("a05_quick_report_fixtures", _UNIT)
assert _spec is not None and _spec.loader is not None
fixtures = importlib.util.module_from_spec(_spec)
sys.modules["a05_quick_report_fixtures"] = fixtures
_spec.loader.exec_module(fixtures)


def make_inputs(**kw: Any) -> ReportInputs:
    built: ReportInputs = fixtures.make_inputs(**kw)
    return built


CANARIES = fixtures.CANARIES
D = fixtures.D

OUR_TAGS = {
    "quick",
    "task",
    "split_strategy",
    "step",
    "trial_state",
    "optimistic",
    "verdict_vs_dummy",
    "verdict_vs_linear",
}
ADAPTER_TAGS = {"factory.trial_key", "factory.baseline"}  # + factory.dataset.<name>


@pytest.fixture(scope="module")
def inputs() -> ReportInputs:
    return make_inputs()


@pytest.fixture
def tracking(tmp_path: Path) -> MlflowTracking:
    """Today's MLflow store, for reading what was recorded (the MLflow run objects) and for the artifacts."""
    return record.open_tracking(FactoryPaths(tmp_path))


@pytest.fixture
def tracker(tmp_path: Path) -> ExperimentTracker:
    """The ExperimentTracker port over the same store, from the composition root (as the record step)."""
    return record.open_tracker(FactoryPaths(tmp_path))


def _experiment_runs(tracking: MlflowTracking, run_id: str) -> dict[str, Any]:
    """The runs of the experiment `quick/<run id>`, by the trial key tag (the full MLflow run objects)."""
    experiment = tracking.client.get_experiment_by_name(mlflow_experiment(run_id))
    assert experiment is not None
    found = tracking.client.search_runs([experiment.experiment_id], max_results=1000)
    return {r.data.tags[TAG_TRIAL]: r for r in found}


def _done(step: str, digest: str) -> Callable[[RunManifest], RunManifest]:
    def change(manifest: RunManifest) -> RunManifest:
        return manifest.with_step(step, "done", result_digest=digest)

    return change


def _key(inputs: ReportInputs, step: str) -> str:
    return trial_key(inputs.run_id, step)


# ======================================================================================= A05-S3


def test_s3_one_experiment_per_run_with_the_designed_runs(
    inputs: ReportInputs, tracking: MlflowTracking, tracker: ExperimentTracker
) -> None:
    result = record.record_run(inputs, tracker, wall_seconds=12.5, peak_rss_mib_process=800.0)
    assert tracking.tracking_uri.startswith("sqlite:") and not tracking.is_http  # a local file store
    assert result.mlflow_experiment == f"quick/{inputs.run_id}"
    runs = _experiment_runs(tracking, inputs.run_id)
    expected = {
        _key(inputs, "baseline-dummy"),
        _key(inputs, "baseline-linear"),
        _key(inputs, "hgb-trial-000"),
        _key(inputs, "hgb-trial-001"),
        _key(inputs, "hgb-trial-002"),  # a failed trial is a run too
        _key(inputs, "logistic-trial-000"),
        _key(inputs, "final"),
    }
    assert set(runs) == expected
    assert result.n_runs == len(expected) == 7
    assert result.ledger_events == 0
    assert all(k == k.lower() and k.startswith(f"quick-{inputs.run_id}-") for k in runs)
    assert all(r.info.status == "FINISHED" for r in runs.values())
    # every run is in this experiment only
    experiment = tracking.client.get_experiment_by_name(f"quick/{inputs.run_id}")
    assert experiment is not None
    assert {r.info.experiment_id for r in runs.values()} == {experiment.experiment_id}


def test_s3_params_metrics_digest_split_seed_and_resources(
    inputs: ReportInputs, tracking: MlflowTracking, tracker: ExperimentTracker
) -> None:
    record.record_run(inputs, tracker, wall_seconds=12.5, peak_rss_mib_process=800.0)
    runs = _experiment_runs(tracking, inputs.run_id)
    final = runs[_key(inputs, "final")]
    p, m = final.data.params, final.data.metrics
    assert p["seed"] == str(inputs.split.seed) and p["split_strategy"] == inputs.split.strategy
    assert p["data_sha256"] == D and p["assignment_digest"] == inputs.split.assignment_digest
    assert p["task"] == "binary" and p["primary_metric"] == "average_precision"
    assert p["best_family"] == "hgb" and p["interval_method"] == "paired_bootstrap"
    assert p["n_test"] == str(inputs.split.counts.n_test) and p["n_train"] == str(inputs.split.counts.n_train)
    assert p["best_param.learning_rate"] == "0.1" and p["best_param.max_iter"] == "100"
    assert p["test_evaluations"] == "1" and p["quick_run_id"] == inputs.run_id
    assert m["test_average_precision"] == 0.6
    assert (m["test_average_precision_lo"], m["test_average_precision_hi"]) == (0.5, 0.7)
    assert m["valid_average_precision"] == 0.55
    assert m["diff_vs_dummy"] == 0.35 and m["diff_vs_linear_lo"] == -0.05
    assert m["test_roc_auc"] == 0.7
    assert m["trials_completed"] == 19 and m["tune_wall_seconds"] == 3.5
    assert m["resource.wall_seconds"] == 12.5
    assert m["peak_rss_mib_process"] == 800.0  # the process maximum has its own name
    assert "resource.peak_rss_mib" not in m
    assert final.data.tags["verdict_vs_dummy"] == "better" and final.data.tags["optimistic"] == "1"
    # the data digest is a dataset input of the run (full digest in the tag, a prefix in mlflow's field)
    assert final.data.tags["factory.dataset.quick-data"] == D
    tags = {t.key: t.value for ds in final.inputs.dataset_inputs for t in ds.tags}
    assert tags["factory.digest"] == D
    dummy = runs[_key(inputs, "baseline-dummy")]
    assert dummy.data.metrics["valid_average_precision"] == 0.25
    assert dummy.data.metrics["test_average_precision"] == 0.25
    assert dummy.data.metrics["test_roc_auc"] == 0.5
    assert dummy.data.metrics["resource.wall_seconds"] == 0.01
    assert dummy.data.params["model"] == "dummy" and dummy.data.params["tuned"] == "false"
    trial = runs[_key(inputs, "hgb-trial-001")]
    assert trial.data.metrics["valid_average_precision"] == 0.55
    assert trial.data.tags["optimistic"] == "1" and trial.data.params["family"] == "hgb"
    assert trial.data.params["trial_number"] == "1" and trial.data.params["data_sha256"] == D


def test_s3_tags_are_quick_only_and_no_factory_or_mlflow_tag_of_ours(
    inputs: ReportInputs, tracking: MlflowTracking, tracker: ExperimentTracker
) -> None:
    record.record_run(inputs, tracker)
    for key, run in _experiment_runs(tracking, inputs.run_id).items():
        tags = run.data.tags
        assert tags["quick"] == "1", key
        assert tags["task"] == "binary" and tags["split_strategy"] == inputs.split.strategy
        ours = {k for k in tags if not k.startswith(("factory.", "mlflow."))}
        assert ours <= OUR_TAGS, (key, ours - OUR_TAGS)
        factory = {k for k in tags if k.startswith("factory.")}
        assert all(k in ADAPTER_TAGS or k.startswith("factory.dataset.") for k in factory), (key, factory)
        for forbidden in (
            "factory.job_id",
            "factory.case_id",
            "factory.request_id",
            "factory.candidate_key",
            "factory.signature_digest",
            "factory.failure_class",
        ):
            assert forbidden not in tags
        assert not any(k.startswith("mlflow.registered") for k in tags)
    assert record.TAG_QUICK == "quick"


def test_s3_an_undefined_metric_is_omitted_never_zero(tmp_path: Path) -> None:
    base = make_inputs()
    undefined = make_inputs(
        final_update={
            "test_value": None,
            "valid_value": None,
            "dummy_value": None,
            "auxiliary": {"roc_auc": None, "log_loss": 0.7},
            "interval": MetricInterval(metric="average_precision", method="paired_bootstrap", undefined=True),
        }
    )
    undefined = ReportInputs(
        **{
            **undefined.__dict__,
            "baseline": base.baseline.model_copy(
                update={"dummy": base.baseline.dummy.model_copy(update={"valid_value": None})}
            ),
            "tune": base.tune,
        }
    )
    tracking = record.open_tracking(FactoryPaths(tmp_path))
    record.record_run(undefined, record.open_tracker(FactoryPaths(tmp_path)))
    runs = _experiment_runs(tracking, undefined.run_id)
    final = runs[_key(undefined, "final")].data.metrics
    for absent in (
        "test_average_precision",
        "test_average_precision_lo",
        "test_average_precision_hi",
        "valid_average_precision",
        "test_roc_auc",
    ):
        assert absent not in final, absent
    assert final["test_log_loss"] == 0.7
    dummy = runs[_key(undefined, "baseline-dummy")].data.metrics
    assert "valid_average_precision" not in dummy and "test_average_precision" not in dummy
    failed = runs[_key(undefined, "hgb-trial-002")]
    assert "valid_average_precision" not in failed.data.metrics
    assert failed.data.tags["trial_state"] == "fail"
    for run in runs.values():
        assert all(v == v and abs(v) != float("inf") for v in run.data.metrics.values())


def test_s3_recording_again_changes_nothing_also_after_a_resume(inputs: ReportInputs, tmp_path: Path) -> None:
    fp = FactoryPaths(tmp_path)
    first = record.open_tracking(fp)
    port = record.open_tracker(fp)
    result = record.record_run(inputs, port, wall_seconds=1.0)
    snapshot = {
        k: (r.info.run_id, dict(r.data.params), dict(r.data.metrics), dict(r.data.tags), r.info.status)
        for k, r in _experiment_runs(first, inputs.run_id).items()
    }
    again = record.record_run(inputs, port, wall_seconds=1.0)
    resumed = record.record_run(inputs, record.open_tracker(fp), wall_seconds=1.0)  # a new adapter (a resume)
    assert again == resumed == result
    after = {
        k: (r.info.run_id, dict(r.data.params), dict(r.data.metrics), dict(r.data.tags), r.info.status)
        for k, r in _experiment_runs(first, inputs.run_id).items()
    }
    assert after == snapshot
    assert len(after) == result.n_runs  # no duplicate run
    assert len(first.find_runs(TAG_TRIAL, _key(inputs, "final"))) == 1


def test_s3_a_crash_in_the_middle_is_completed_by_the_next_call(
    inputs: ReportInputs,
    tracking: MlflowTracking,
    tracker: ExperimentTracker,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = MlflowTracking.record
    calls = {"n": 0}

    def crashing(self: MlflowTracking, rec: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 4:
            raise RuntimeError("process died")
        return real(self, rec)

    monkeypatch.setattr(MlflowTracking, "record", crashing)  # the store the tracker port writes through
    with pytest.raises(RuntimeError, match="process died"):
        record.record_run(inputs, tracker)
    assert len(_experiment_runs(tracking, inputs.run_id)) == 3
    monkeypatch.setattr(MlflowTracking, "record", real)
    result = record.record_run(inputs, tracker)
    runs = _experiment_runs(tracking, inputs.run_id)
    assert len(runs) == result.n_runs == 7
    assert all(r.info.status == "FINISHED" for r in runs.values())


def test_s3_a_finished_run_is_frozen_a_different_value_is_a_conflict(
    inputs: ReportInputs, tracking: MlflowTracking, tracker: ExperimentTracker
) -> None:
    record.record_run(inputs, tracker)
    key = _key(inputs, "final")
    before = _experiment_runs(tracking, inputs.run_id)[key]
    changed = make_inputs(final_update={"test_value": 0.9})
    changed = ReportInputs(**{**changed.__dict__, "run_id": inputs.run_id})
    with pytest.raises(TrackingConflict):
        record.record_run(changed, tracker)
    after = _experiment_runs(tracking, inputs.run_id)[key]
    assert after.data.metrics["test_average_precision"] == 0.6  # nothing was rewritten
    assert after.info.status == "FINISHED"
    assert dict(after.data.metrics) == dict(before.data.metrics)
    assert dict(after.data.params) == dict(before.data.params)
    # a later metric cannot be added to a finished run either
    extra = ReportInputs(
        **{
            **inputs.__dict__,
            "final": inputs.final.model_copy(update={"auxiliary": {"roc_auc": 0.7, "f1": 0.3}}),
        }
    )
    with pytest.raises(TrackingConflict):
        record.record_run(extra, tracker)
    assert "test_f1" not in _experiment_runs(tracking, inputs.run_id)[key].data.metrics


def test_s3_two_runs_are_independent(
    inputs: ReportInputs, tracking: MlflowTracking, tracker: ExperimentTracker
) -> None:
    other = make_inputs(regression=True)
    assert other.run_id != inputs.run_id
    record.record_run(inputs, tracker)
    first = {k: dict(r.data.metrics) for k, r in _experiment_runs(tracking, inputs.run_id).items()}
    record.record_run(other, tracker)
    assert {k: dict(r.data.metrics) for k, r in _experiment_runs(tracking, inputs.run_id).items()} == first
    other_runs = _experiment_runs(tracking, other.run_id)
    assert set(other_runs).isdisjoint(first)
    assert other_runs[_key(other, "final")].data.params["task"] == "regression"
    assert other_runs[_key(other, "final")].data.metrics["test_mae"] == 0.6
    names = {e.name for e in tracking.client.search_experiments() if e.name.startswith("quick/")}
    assert names == {f"quick/{inputs.run_id}", f"quick/{other.run_id}"}
    # deleting one experiment leaves the other whole
    tracking.client.delete_experiment(tracking.ensure_experiment(f"quick/{other.run_id}"))
    assert {k: dict(r.data.metrics) for k, r in _experiment_runs(tracking, inputs.run_id).items()} == first


def test_s3_no_raw_value_reaches_the_store(inputs: ReportInputs, tmp_path: Path) -> None:
    fp = FactoryPaths(tmp_path)
    tracking = record.open_tracking(fp)
    record.record_run(inputs, record.open_tracker(fp), wall_seconds=2.0, peak_rss_mib_process=900.0)
    write_report(QuickPaths(fp, inputs.run_id), inputs)
    record.attach_report_artifacts(tracking, inputs.run_id, QuickPaths(fp, inputs.run_id).report_dir)
    with sqlite3.connect(fp.mlflow / "mlflow.db") as conn:
        dump = "\n".join(conn.iterdump())
    assert inputs.run_id in dump and "quick" in dump  # the dump really holds the record
    artifacts = [p for p in (fp.mlflow / "artifacts").rglob("*") if p.is_file()]
    assert artifacts
    blob = dump.encode() + b"".join(p.read_bytes() for p in artifacts)
    for canary in CANARIES:
        assert canary.encode() not in blob, canary
    runs = _experiment_runs(tracking, inputs.run_id)
    texts = json.dumps(
        {k: [dict(r.data.params), dict(r.data.tags), dict(r.data.metrics)] for k, r in runs.items()}
    )
    assert not any(c in texts for c in CANARIES)


def test_s3_the_registry_and_the_ledger_are_untouched(
    inputs: ReportInputs,
    tracking: MlflowTracking,
    tracker: ExperimentTracker,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*_a: object, **_k: object) -> None:
        raise AssertionError("a quick run never registers a model")

    for name in ("ensure_registered_model", "ensure_model_version", "set_alias"):
        monkeypatch.setattr(MlflowTracking, name, refuse)  # every store object, the port's included
    record.record_run(inputs, tracker)
    write_report(QuickPaths(FactoryPaths(tmp_path), inputs.run_id), inputs)
    record.attach_report_artifacts(
        tracking, inputs.run_id, QuickPaths(FactoryPaths(tmp_path), inputs.run_id).report_dir
    )
    assert list(tracking.client.search_registered_models()) == []
    assert not (tmp_path / ".factory" / "control.sqlite").exists(), "no ledger row, no job, no budget"


def test_s3_report_files_and_figures_are_attached_with_working_links(
    inputs: ReportInputs, tracking: MlflowTracking, tracker: ExperimentTracker, tmp_path: Path
) -> None:
    fp = FactoryPaths(tmp_path)
    paths = QuickPaths(fp, inputs.run_id)
    with pytest.raises(QuickError) as info:
        record.attach_report_artifacts(tracking, inputs.run_id, paths.report_dir)  # no final run yet
    assert info.value.reason is Reason.internal_error
    record.record_run(inputs, tracker)
    written = write_report(paths, inputs)
    n_files = len(written.files)
    assert n_files > 3
    assert record.attach_report_artifacts(tracking, inputs.run_id, paths.report_dir) == n_files
    run = _experiment_runs(tracking, inputs.run_id)[_key(inputs, "final")]
    top = {Path(a.path).name for a in tracking.client.list_artifacts(run.info.run_id, "report")}
    assert top == {*report.REPORT_FILES, "charts"}
    figures = {Path(a.path).name for a in tracking.client.list_artifacts(run.info.run_id, "report/charts")}
    assert figures == {Path(f).name for f in written.files if f.startswith("charts/")} and figures
    # the attached md / html refer to `charts/<name>.png`: each one resolves inside the attached `report/`
    attached = Path(tracking.client.download_artifacts(run.info.run_id, "report", str(tmp_path / "dl")))
    for page in ("report.md", "report.html"):
        text = (attached / page).read_text(encoding="utf-8")
        links = set(re.findall(r"charts/[a-z_]+\.png", text))
        assert links and all((attached / link).is_file() for link in links), page
    assert (attached / "summary.json").read_bytes() == (paths.report_dir / "summary.json").read_bytes()
    # an identical report uploads nothing
    assert record.attach_report_artifacts(tracking, inputs.run_id, paths.report_dir) == 0


def test_s3_a_regenerated_file_replaces_the_attached_copy(
    inputs: ReportInputs, tracking: MlflowTracking, tracker: ExperimentTracker, tmp_path: Path
) -> None:
    paths = QuickPaths(FactoryPaths(tmp_path), inputs.run_id)
    record.record_run(inputs, tracker)
    write_report(paths, inputs)
    record.attach_report_artifacts(tracking, inputs.run_id, paths.report_dir)
    run = _experiment_runs(tracking, inputs.run_id)[_key(inputs, "final")]
    (paths.report_dir / "report.md").write_text("regenerated", encoding="utf-8")
    png = next((paths.report_dir / "charts").glob("*.png"))
    png.write_bytes(png.read_bytes() + b"\x00")
    assert record.attach_report_artifacts(tracking, inputs.run_id, paths.report_dir) == 2
    md = Path(tracking.client.download_artifacts(run.info.run_id, "report/report.md", str(tmp_path / "d1")))
    assert md.read_text(encoding="utf-8") == "regenerated"
    got = Path(
        tracking.client.download_artifacts(run.info.run_id, f"report/charts/{png.name}", str(tmp_path / "d2"))
    )
    assert got.read_bytes() == png.read_bytes()
    assert record.attach_report_artifacts(tracking, inputs.run_id, paths.report_dir) == 0
    # the frozen record itself (params, metrics, tags) was not touched by the artifact refresh
    after = _experiment_runs(tracking, inputs.run_id)[_key(inputs, "final")]
    assert after.info.status == "FINISHED" and after.data.metrics["test_average_precision"] == 0.6


def test_s3_a_resume_with_re_measured_resources_does_not_conflict(
    inputs: ReportInputs, tracking: MlflowTracking, tracker: ExperimentTracker
) -> None:
    first = record.record_run(inputs, tracker, wall_seconds=10.0, peak_rss_mib_process=700.0)
    key = _key(inputs, "final")
    stored = dict(_experiment_runs(tracking, inputs.run_id)[key].data.metrics)
    # a resume that measured again (other numbers) or measured nothing: the stored measurements stay
    assert record.record_run(inputs, tracker, wall_seconds=99.0, peak_rss_mib_process=1500.0) == first
    assert record.record_run(inputs, tracker) == first
    after = dict(_experiment_runs(tracking, inputs.run_id)[key].data.metrics)
    assert after == stored
    assert after["resource.wall_seconds"] == 10.0 and after["peak_rss_mib_process"] == 700.0
    # a difference in a value computed from a checkpoint is still a conflict
    changed = make_inputs(final_update={"test_value": 0.9})
    changed = ReportInputs(**{**changed.__dict__, "run_id": inputs.run_id})
    with pytest.raises(TrackingConflict):
        record.record_run(changed, tracker, wall_seconds=10.0, peak_rss_mib_process=700.0)


def test_s3_the_rss_metric_name_does_not_depend_on_the_wall_time(
    tracking: MlflowTracking, tracker: ExperimentTracker
) -> None:
    with_wall = make_inputs()
    without_wall = make_inputs()
    record.record_run(with_wall, tracker, wall_seconds=3.0, peak_rss_mib_process=111.0)
    record.record_run(without_wall, tracker, peak_rss_mib_process=222.0)
    a = _experiment_runs(tracking, with_wall.run_id)[_key(with_wall, "final")].data.metrics
    b = _experiment_runs(tracking, without_wall.run_id)[_key(without_wall, "final")].data.metrics
    assert a["peak_rss_mib_process"] == 111.0 and b["peak_rss_mib_process"] == 222.0
    assert "resource.peak_rss_mib" not in a and "resource.peak_rss_mib" not in b
    assert "resource.wall_seconds" in a and "resource.wall_seconds" not in b


def test_s3_resources_are_checked_and_a_lone_rss_is_a_plain_metric(
    inputs: ReportInputs, tracking: MlflowTracking, tracker: ExperimentTracker
) -> None:
    for bad in (float("nan"), float("inf")):
        with pytest.raises(QuickError) as info:
            record.record_run(inputs, tracker, wall_seconds=bad)
        assert info.value.reason is Reason.internal_error
    assert not tracking.client.get_experiment_by_name(f"quick/{inputs.run_id}")  # nothing was written
    record.record_run(inputs, tracker, peak_rss_mib_process=512.0)  # no wall time to pair it with
    final = _experiment_runs(tracking, inputs.run_id)[_key(inputs, "final")].data.metrics
    assert final["peak_rss_mib_process"] == 512.0 and "resource.wall_seconds" not in final


def test_s3_a_search_with_many_trials_keeps_keys_valid_and_unique(
    tracking: MlflowTracking, tracker: ExperimentTracker
) -> None:
    history = tuple(TrialPoint(family="xgboost", number=i, value=0.5 + i / 1000) for i in range(200))
    many = make_inputs(tune_update={"history": history, "trials_completed": 200, "trials_failed": 0})
    result = record.record_run(many, tracker)
    runs = _experiment_runs(tracking, many.run_id)
    assert result.n_runs == len(runs) == 200 + 3
    assert all(len(k) <= 128 for k in runs)
    assert _key(many, "xgboost-trial-199") in runs


def test_s3_the_record_is_built_from_the_stored_checkpoints(
    tmp_path: Path, tracking: MlflowTracking, tracker: ExperimentTracker
) -> None:
    """The whole path of the pipeline: results written as checkpoints, loaded with their digests verified,
    recorded and reported; a missing step and a changed checkpoint are refused."""
    built = make_inputs()
    fp = FactoryPaths(tmp_path)
    paths = QuickPaths(fp, built.run_id)
    paths.create_run_dirs()
    store = RunStore(paths)
    manifest = RunManifest.new(built.run_id, built.request, data_sha256=D)
    store.create(built.request, manifest)
    steps = {
        "intake": built.intake,
        "profile": built.profile,
        "split": built.split,
        "screen": built.screen,
        "features": built.features,
        "baseline": built.baseline,
        "tune": built.tune,
    }
    for name, result in steps.items():
        digest = store.write_step(name, result)
        store.update_manifest(_done(name, digest))
    with pytest.raises(QuickError) as info:
        load_report_inputs(store)  # `final` is not done
    assert info.value.reason is Reason.internal_error and info.value.detail["step"] == "final"
    digest = store.write_step("final", built.final)
    store.update_manifest(_done("final", digest))
    loaded = load_report_inputs(store)
    assert loaded.run_id == built.run_id and loaded.final == built.final and loaded.tune == built.tune
    assert report.build_report(loaded) == report.build_report(
        built.__class__(**{**built.__dict__, "libraries": loaded.libraries})
    )
    result = record.record_run(loaded, tracker)
    assert result.n_runs == 7
    written = write_report(paths, loaded)
    assert written.files[:3] == ("report.md", "report.html", "summary.json")
    # a checkpoint that was changed on disk is run_corrupt (the digest in the manifest no longer matches)
    path = paths.step_path("final")
    path.write_text(path.read_text(encoding="utf-8").replace("0.6", "0.7", 1), encoding="utf-8")
    with pytest.raises(QuickError) as corrupt:
        load_report_inputs(store)
    assert corrupt.value.reason is Reason.run_corrupt


def test_s3_the_run_id_helpers_match_the_experiment_names() -> None:
    run_id = new_run_id()
    assert mlflow_experiment(run_id) == f"quick/{run_id}"
    assert trial_key(run_id, "final") == f"quick-{run_id}-final"


# ======================================================================================= P07: the port path


def test_p07_open_tracker_is_the_sqlite_file_store_never_the_server(
    inputs: ReportInputs, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Quick records into `.factory/mlflow/mlflow.db` even when a factory server state file is present (as
    before the port, `open_tracking` is `MlflowTracking.local`): the server is never looked up or used."""
    from mlops_factory.tracking import server

    fp = FactoryPaths(tmp_path)
    fp.mlflow.mkdir(parents=True)
    state = {"pid": 1, "create_time": 0.0, "host": "127.0.0.1", "port": 5999, "backend_uri": "x"}
    server.layout(fp.mlflow).state.write_text(json.dumps(state))

    def never(*_a: object, **_k: object) -> None:
        raise AssertionError("quick's tracker must not consult or open the MLflow server")

    for name in ("read_state", "is_owned", "health"):
        monkeypatch.setattr(server, name, never)
    monkeypatch.setattr(MlflowTracking, "for_server", never)
    tracker = record.open_tracker(fp)
    result = record.record_run(inputs, tracker)
    assert result.n_runs == 7
    with sqlite3.connect(fp.mlflow / "mlflow.db") as conn:
        keys = {k for (k,) in conn.execute("SELECT value FROM tags WHERE key = 'factory.trial_key'")}
    assert keys == {
        _key(inputs, s)
        for s in (
            "baseline-dummy",
            "baseline-linear",
            "hgb-trial-000",
            "hgb-trial-001",
            "hgb-trial-002",
            "logistic-trial-000",
            "final",
        )
    }


def test_p07_a_failed_record_step_keeps_todays_exception_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A frozen-run conflict in the record step of a real quick run: the manifest, the outcome (the CLI's JSON
    line and stderr) and the ledger's `failed` event name `TrackingConflict`, as before the port (not the
    port's `Conflict`)."""
    import numpy as np
    import pandas as pd

    from mlops_factory.control.ledger import Ledger
    from mlops_factory.quick import pipeline
    from mlops_factory.quick.request import QuickRequest

    rng = np.random.default_rng(11)
    x1, x2 = rng.normal(size=140), rng.normal(size=140)
    y = (x1 + 0.6 * rng.normal(size=140) > 0).astype(int)
    data = tmp_path / "cls.csv"
    pd.DataFrame({"x1": x1, "x2": x2, "y": y}).to_csv(data, index=False)

    real = record.record_run

    def conflicting(inputs: ReportInputs, tracker: ExperimentTracker, **kw: Any) -> Any:
        real(inputs, tracker, **kw)  # the runs are recorded and FINISHED (frozen)
        changed = inputs.final.model_copy(update={"test_value": 0.123456})
        return real(ReportInputs(**{**inputs.__dict__, "final": changed}), tracker, **kw)  # another value

    monkeypatch.setattr(record, "record_run", conflicting)
    fp = FactoryPaths(tmp_path / "proj")
    qr = pipeline.run_quick(fp, QuickRequest(data=str(data), target="y", trials=3, minutes=2))
    manifest = qr.outcome.manifest
    assert (manifest.state, manifest.reason, manifest.exit_code) == ("failed", "internal_error", 1)
    assert manifest.exception == "TrackingConflict"
    assert manifest.steps["record"].state == "failed"
    with Ledger(fp.control_db) as led:
        failed = [e for e in led.events(qr.run_id) if e["entity"] == "quick_run" and e["kind"] == "failed"]
    assert [e["detail"]["exception"] for e in failed] == ["TrackingConflict"]
    assert qr.outcome.exception == "TrackingConflict"  # what `factory quick run` prints
