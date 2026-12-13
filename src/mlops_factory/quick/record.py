"""The MLflow record of a Quick modeling run (design 18 section 8.1; task A05).

One run of `factory quick` is one MLflow experiment, `quick/<run id>`, independent of every other run and of
the six cases. Its MLflow runs are the baselines, every trial of the search and the final evaluation:

    quick-<run id>-baseline-dummy
    quick-<run id>-baseline-linear
    quick-<run id>-<family>-trial-<NNN>        one per trial of the search (including a failed one)
    quick-<run id>-final

What `record_run` reads: the stored step results of the run (`report.ReportInputs`: counts, metrics,
digests, safe names) and, when the caller has them, the process' wall seconds and peak RSS. It reads no
data and no model, so a record never needs a value; nothing in it is a cell, a row, a category or an id.

What a run carries: the params (the request, the family, the seed, the split strategy, the digests of the
data, the final's best parameters), the metrics (valid, test, the interval, the paired differences, the
auxiliary metrics, counts; a metric that is undefined is OMITTED, never logged as 0), the data digest as a
`DatasetRef` (`sha256:`), the resources as `Resources` (wall seconds; the peak RSS is the process maximum,
not a per-step value), and the tags `quick=1`, `task`, `split_strategy`, `step`, and for a metric that valid
selected `optimistic=1`. No tag of ours starts with `factory.` or `mlflow.` (the adapter's own identity tags,
`factory.trial_key`, `factory.baseline` and `factory.dataset.*`, are what makes a record idempotent).

The runs are written through the ExperimentTracker port (design 19 §3, P07): `open_tracker` gets it from the
composition root over the local SQLite store (`.factory/mlflow`, never a server, as before the port), and
the local adapter applies each `TrialUpdate` with today's `MlflowTracking.record`, so the runs are the ones
the direct call wrote.

Idempotent. The tracker finds the run by its trial key and applies the update as a diff: the same record
again changes nothing; a run is FINISHED when written and is FROZEN afterwards (a different param, metric or
tag is a `TrackingConflict`, which `record_run` lets through: a checkpoint cannot change, so a difference
means the stored run and the record disagree, and nothing is overwritten). The port reports it as `Conflict`
with today's exception as its cause; `record_run` raises that cause, so a failure keeps its earlier name.
A crash in the middle is completed by the next call. The model Registry is never touched.

The report files are attached to the final run afterwards (`attach_report_artifacts`), because the record
step runs before the report step. The port holds no bytes (design 19 §3), so the artifacts are written with
`MlflowClient.log_artifact` of today's store (`open_tracking`), and an artifact that exists is not written
again. This module is the one place of quick modeling that touches MLflow directly (`quiet_tracking`, the
artifacts); the P02 boundary test lists it with that reason.

The audit events of the control ledger (`quick_run`: started, step_done, finished, failed, stopped) are the
runner's (`steps.run_steps` and `guard.make_emit`), emitted after each step's checkpoint; this module emits
none and `RecordResult.ledger_events` is 0.

mlflow is imported only inside the functions, so importing this module stays light.
"""

from __future__ import annotations

import math
import os
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mlops_factory.paths import FactoryPaths
from mlops_factory.ports.errors import PortError
from mlops_factory.ports.tracking import TERMINAL_TRACKED, TRIAL_KEY_TAG, DatasetRef, TrialUpdate
from mlops_factory.quick.errors import SAFE_NAME_RE, QuickError, Reason
from mlops_factory.quick.ids import mlflow_experiment, trial_key
from mlops_factory.quick.report import REPORT_FILES, ReportInputs
from mlops_factory.quick.results import RecordResult

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

    from mlops_factory.ports.tracking import ExperimentTracker
    from mlops_factory.tracking.mlflow_adapter import MlflowTracking

TAG_QUICK = "quick"
ARTIFACT_DIR = "report"
RSS_METRIC = "peak_rss_mib_process"  # design 18 section 8.1: the process maximum (ru_maxrss), a plain metric
# the time limit of one tracker call: far above the store's own limits (a trial's host lock waits 120 s), so
# it only ends a call to a store that hangs (the port's promise); it never cuts a working record short. Such a
# timeout is new with the port and has no earlier name: it fails the step as `PortTimeout`, and the call it
# abandoned keeps running in the adapter's worker thread (it may still apply; a resume re-sends it safely)
TRACKER_TIMEOUT_S = 900.0
Scalar = str | int | float | bool

__all__ = [
    "ARTIFACT_DIR",
    "TAG_QUICK",
    "attach_report_artifacts",
    "open_tracker",
    "open_tracking",
    "quiet_tracking",
    "record_run",
]


@contextmanager
def quiet_tracking() -> Generator[None]:
    """No progress bar and no INFO log of MLflow on stderr while the record is written (the CLI's stderr is
    one reason code). The levels and the variables are put back afterwards."""
    import logging

    quiet = {
        "MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR": "false",
        "MLFLOW_DISABLE_AGENT_HINT": "1",
        "MLFLOW_DISABLE_TELEMETRY": "true",
    }
    previous = {k: os.environ.get(k) for k in quiet}
    os.environ.update(quiet)
    # importing the factory's MLflow module loads mlflow (after its no-egress environment), which configures
    # the loggers; the levels are set after it
    import mlops_factory.tracking.mlflow_adapter  # noqa: F401

    names = ("mlflow", "alembic")
    levels = {n: logging.getLogger(n).level for n in names}
    for n in names:
        logging.getLogger(n).setLevel(logging.ERROR)
    try:
        yield
    finally:
        for n, level in levels.items():
            logging.getLogger(n).setLevel(level)
        for k, old in previous.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


def _as_before[T](call: Callable[[], T]) -> T:
    """Run one tracker call; a port error that carries today's exception (its `__cause__`) is raised as that
    exception, so a failed record step records the same exception name as before the port (`steps` keeps
    `type(exc).__name__` in the manifest, the CLI line and the ledger's `failed` event; design 18 §8.1 names
    `TrackingConflict`). A port error without a cause (the tracker's own time limit) is raised as it is."""
    original: BaseException | None = None
    try:
        return call()
    except PortError as err:
        if not isinstance(err.__cause__, Exception):
            raise
        original = err.__cause__
    raise original  # outside the handler: today's exception, without the port error as its context


def open_tracker(paths: FactoryPaths) -> ExperimentTracker:
    """The ExperimentTracker port over the factory's local MLflow store (`.factory/mlflow`, SQLite; no server,
    no network), from the composition root."""
    from mlops_factory import composition

    return composition.experiment_tracker(paths, server=False)


def open_tracking(paths: FactoryPaths) -> MlflowTracking:
    """The factory's local MLflow store (`.factory/mlflow`, SQLite and a file artifact root; no network), for
    the report artifacts (the port holds no bytes)."""
    from mlops_factory.tracking.mlflow_adapter import MlflowTracking

    return MlflowTracking.local(paths.mlflow)


def _finite(value: object) -> float | None:
    if value is None or isinstance(value, bool) or not isinstance(value, int | float):
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def _put(metrics: dict[str, float], key: str, value: object) -> None:
    """Add a metric only if it is defined (a missing value is omitted, never 0)."""
    v = _finite(value)
    if v is not None:
        metrics[key] = v


def _dataset_refs(inputs: ReportInputs) -> list[DatasetRef]:
    source = f"quick/{inputs.run_id}/data"
    refs = [DatasetRef(name="quick-data", digest=inputs.intake.data_sha256, context="dev", source=source)]
    if inputs.intake.frame_digest is not None:
        refs.append(
            DatasetRef(name="quick-frame", digest=inputs.intake.frame_digest, context="dev", source=source)
        )
    return refs


def _asset_params(inputs: ReportInputs) -> dict[str, Scalar]:
    """D06: the registered source of an `--asset` run, as tracking params (ids, a repo name, a commit, digests
    and the license and approver as the entry says; no path and no value). Empty for `--data`."""
    a = inputs.asset
    if a is None:
        return {}
    return {
        "asset": a.asset,
        "asset_repo": a.repo,
        "asset_commit": a.commit,
        "asset_license": a.license,
        "asset_approver": a.approver,
        "asset_entry_digest": a.entry_digest,
        "asset_file_digest": a.files[0].sha256,
    }


def _text_params(inputs: ReportInputs) -> dict[str, Scalar]:
    """D07: the encoder and the plugin of a `--text-column` run, as tracking params (ids, a repo name, a
    commit, digests, the license and approver as the entry says, and counts; no text, no embedding value, no
    path). Empty without an encoder."""
    t = inputs.text_embedding
    if t is None:
        return {}
    params: dict[str, Scalar] = {
        "encoder": t.encoder,
        "encoder_repo": t.repo,
        "encoder_commit": t.commit,
        "encoder_license": t.license,
        "encoder_approver": t.approver,
        "encoder_entry_digest": t.entry_digest,
        "encoder_weights_digest": t.files[0].sha256,
        "text_plugin_id": t.plugin_id,
        "text_plugin_version": t.plugin_version,
        "text_plugin_digest": t.plugin_digest,
    }
    if t.counts is not None:
        params.update({"text_rows": t.counts.n_texts, "text_embedding_dim": t.counts.dim})
    return params


def _common_params(inputs: ReportInputs) -> dict[str, Scalar]:
    request, split = inputs.request, inputs.split
    return {
        **_asset_params(inputs),
        **_text_params(inputs),
        "quick_run_id": inputs.run_id,
        "task": inputs.profile.task,
        "primary_metric": inputs.final.primary_metric,
        "seed": split.seed,
        "profile": request.profile,
        "split_strategy": split.strategy,
        "data_sha256": inputs.intake.data_sha256,
        "assignment_digest": split.assignment_digest,
        "n_train": split.counts.n_train,
        "n_valid": split.counts.n_valid,
        "n_test": split.counts.n_test,
    }


def _tags(inputs: ReportInputs, step: str, **extra: str) -> dict[str, str]:
    return {
        TAG_QUICK: "1",
        "task": inputs.profile.task,
        "split_strategy": inputs.split.strategy,
        "step": step,
        **extra,
    }


def _resources(wall_seconds: object) -> Any:
    """`Resources` holding the wall seconds only (`resource.wall_seconds`). The peak RSS is the PROCESS
    maximum, not a per-run value, so it is never put in `Resources.peak_rss_mib` (`resource.peak_rss_mib`):
    it has its own metric name, `peak_rss_mib_process`, whatever else the caller passed."""
    from mlops_factory.contracts.manifests import Resources

    wall = _finite(wall_seconds)
    if wall is None or wall < 0:
        return None
    return Resources(wall_seconds=wall)


def _baseline_records(inputs: ReportInputs, datasets: list[DatasetRef]) -> list[TrialUpdate]:
    final, base = inputs.final, inputs.baseline
    metric = final.primary_metric
    out: list[TrialUpdate] = []
    for name, score, test_value in (
        ("dummy", base.dummy, final.dummy_value),
        ("linear", base.linear, final.linear_value),
    ):
        metrics: dict[str, float] = {}
        _put(metrics, f"valid_{metric}", score.valid_value)
        _put(metrics, f"test_{metric}", test_value)
        for aux, value in final.baseline_auxiliary.get(name, {}).items():
            _put(metrics, f"test_{aux}", value)
        params: dict[str, Scalar] = {**_common_params(inputs), "model": name, "tuned": False}
        if score.model_digest is not None:
            params["model_digest"] = score.model_digest
        out.append(
            TrialUpdate(
                trial_key=trial_key(inputs.run_id, f"baseline-{name}"),
                experiment=mlflow_experiment(inputs.run_id),
                status="FINISHED",
                baseline=True,
                params=params,
                metrics=metrics,
                datasets=datasets,
                resources=_resources(score.wall_seconds),
                tags=_tags(inputs, "baseline"),
            )
        )
    return out


def _trial_records(inputs: ReportInputs, datasets: list[DatasetRef]) -> list[TrialUpdate]:
    metric = inputs.final.primary_metric
    out: dict[str, TrialUpdate] = {}
    for point in inputs.tune.history:
        key = trial_key(inputs.run_id, f"{point.family}-trial-{point.number:03d}")
        if key in out:  # a trial appears once; a repeat in the history would be the same record
            continue
        params: dict[str, Scalar] = {
            **_common_params(inputs),
            "family": point.family,
            "trial_number": point.number,
        }
        if point.params_digest is not None:
            params["params_digest"] = point.params_digest
        metrics: dict[str, float] = {}
        if point.state == "complete":
            _put(metrics, f"valid_{metric}", point.value)  # undefined: omitted
        out[key] = TrialUpdate(
            trial_key=key,
            experiment=mlflow_experiment(inputs.run_id),
            status="FINISHED",
            params=params,
            metrics=metrics,
            datasets=datasets,
            tags=_tags(inputs, "trial", trial_state=point.state, optimistic="1"),
        )
    return list(out.values())


def _final_record(
    inputs: ReportInputs,
    datasets: list[DatasetRef],
    wall_seconds: float | None,
    peak_rss_mib_process: float | None,
) -> TrialUpdate:
    final, tune = inputs.final, inputs.tune
    metric = final.primary_metric
    interval = final.interval
    metrics: dict[str, float] = {}
    _put(metrics, f"test_{metric}", final.test_value)
    if not interval.undefined:
        _put(metrics, f"test_{metric}_lo", interval.lo)
        _put(metrics, f"test_{metric}_hi", interval.hi)
    _put(metrics, f"valid_{metric}", final.valid_value)  # optimistic: valid selected the model
    for aux, value in final.auxiliary.items():
        _put(metrics, f"test_{aux}", value)
    for diff in final.differences:
        _put(metrics, f"diff_vs_{diff.baseline}", diff.diff)
        _put(metrics, f"diff_vs_{diff.baseline}_lo", diff.lo)
        _put(metrics, f"diff_vs_{diff.baseline}_hi", diff.hi)
    _put(metrics, "n_features", inputs.features.n_features)
    _put(metrics, "trials_completed", tune.trials_completed)
    _put(metrics, "trials_failed", tune.trials_failed)
    _put(metrics, "tune_wall_seconds", tune.wall_seconds)
    params: dict[str, Scalar] = {
        **_common_params(inputs),
        "model": "final",
        "best_family": final.best_family,
        "interval_method": interval.method,
        "n_boot": interval.n_boot,
        "test_evaluations": final.test_evaluations,
        "trials_requested": tune.trials_requested,
        "time_cut": bool(final.time_cut or tune.time_cut),
    }
    for name, chosen in sorted(tune.best_params.items()):
        named = name.replace("_", "").isalnum() and name.isascii() and name[:1].isalpha() and len(name) <= 60
        if named and (not isinstance(chosen, str) or SAFE_NAME_RE.fullmatch(chosen)):
            params[f"best_param.{name}"] = chosen
    for model, digest in sorted(final.model_digests.items()):
        params[f"model_digest.{model}"] = digest
    if final.predictions_digest is not None:
        params["predictions_digest"] = final.predictions_digest
    rss = _finite(peak_rss_mib_process)
    if rss is not None and rss >= 0:
        metrics[RSS_METRIC] = rss  # one name, with or without a wall time
    resources = _resources(wall_seconds)
    return TrialUpdate(
        trial_key=trial_key(inputs.run_id, "final"),
        experiment=mlflow_experiment(inputs.run_id),
        status="FINISHED",
        params=params,
        metrics=metrics,
        datasets=datasets,
        resources=resources,
        tags=_tags(
            inputs,
            "final",
            verdict_vs_dummy=final.verdict_vs_dummy,
            verdict_vs_linear=final.verdict_vs_linear,
            optimistic="1",
        ),
    )


def record_run(
    inputs: ReportInputs,
    tracker: ExperimentTracker,
    *,
    wall_seconds: float | None = None,
    peak_rss_mib_process: float | None = None,
) -> RecordResult:
    """Record the run: the baselines, every trial and the final, in the experiment `quick/<run id>`.

    `wall_seconds` goes to the final run as `Resources` (`resource.wall_seconds`); `peak_rss_mib_process` (the
    process maximum, `ru_maxrss`, not a per-step value) is the plain metric `peak_rss_mib_process`. Both are
    optional values the caller took from its own checkpoint. A RESUME must pass the checkpoint values and not
    re-measure: a new measurement is a different number.

    Idempotent: calling it again, also after a resume, changes nothing. When the final run is already
    FINISHED, the resource values of THIS call are ignored (the stored ones stay: they are the process'
    measurements and differ on every call), so a re-measured value cannot make a resume conflict. Any other
    difference (a metric computed from a checkpoint) raises `TrackingConflict` (the cause of the port's
    `Conflict`) and nothing is rewritten.
    A failed trial is recorded as a FINISHED run tagged `trial_state=fail` and without a metric: the adapter
    allows a FAILED run only with a `factory.failure_class`, and the checkpoint knows no cause to name.
    Returns the `RecordResult` (`n_runs` MLflow runs; `ledger_events` is 0: the runner emits the audit
    events).
    """
    for value, what in ((wall_seconds, "wall_seconds"), (peak_rss_mib_process, "peak_rss_mib_process")):
        if value is not None and _finite(value) is None:
            raise QuickError(Reason.internal_error, step="record", why=f"{what}_not_finite")
    final_key = trial_key(inputs.run_id, "final")
    found = _as_before(lambda: tracker.find_runs(TRIAL_KEY_TAG, final_key, timeout_s=TRACKER_TIMEOUT_S))
    frozen = [r for r in found if r.status in TERMINAL_TRACKED]
    if frozen:  # the stored measurements win; this call's resource values are not compared with them
        wall_seconds = peak_rss_mib_process = None
    datasets = _dataset_refs(inputs)
    records = [
        *_baseline_records(inputs, datasets),
        *_trial_records(inputs, datasets),
        _final_record(inputs, datasets, wall_seconds, peak_rss_mib_process),
    ]
    for record in records:
        _as_before(lambda record=record: tracker.record(record, timeout_s=TRACKER_TIMEOUT_S))
    return RecordResult(mlflow_experiment=mlflow_experiment(inputs.run_id), n_runs=len(records))


def _same_bytes(tracking: MlflowTracking, mlflow_run_id: str, artifact: str, local: Path) -> bool:
    """True when the attached copy exists and holds exactly the bytes of `local`."""
    import tempfile

    with tempfile.TemporaryDirectory(prefix="quick-artifact-") as scratch:
        try:
            copy = Path(tracking.client.download_artifacts(mlflow_run_id, artifact, scratch))
            return copy.is_file() and copy.read_bytes() == local.read_bytes()
        except Exception:  # noqa: BLE001 - a missing artifact (any store error) means "not attached yet"
            return False


def attach_report_artifacts(tracking: MlflowTracking, run_id: str, report_dir: Path) -> int:
    """Attach `report.md`, `report.html`, `summary.json` and `charts/*.png` to the final run, under `report/`
    with the same layout as the report directory (`report/report.md`, `report/charts/<name>.png`), so that
    the relative image links of the attached `report.md` and `report.html` resolve.

    Written with the store's `MlflowClient` (`log_artifact`). Artifacts are not part of the adapter's frozen
    record (params, metrics, tags): a file whose bytes equal the attached copy is not uploaded again, a file
    that was regenerated with other bytes REPLACES the attached copy, a new file is added. Returns how many
    files were uploaded (new or replaced), so a second call after an identical report uploads nothing. The
    final run must exist (`record_run` first), else `internal_error` (`why=final_run_missing`).
    """
    from mlops_factory.tracking.mlflow_adapter import TAG_TRIAL

    runs = tracking.find_runs(TAG_TRIAL, trial_key(run_id, "final"))
    if not runs:
        raise QuickError(Reason.internal_error, step="record", why="final_run_missing")
    mlflow_run_id = runs[0].run_id
    wanted: list[tuple[str, Path]] = [(name, report_dir / name) for name in REPORT_FILES]
    chart_dir = report_dir / "charts"
    if chart_dir.is_dir() and not chart_dir.is_symlink():
        wanted += [(f"charts/{p.name}", p) for p in sorted(chart_dir.glob("*.png"))]
    uploaded = 0
    for relative, path in wanted:
        if not path.is_file() or path.is_symlink():
            continue
        artifact = f"{ARTIFACT_DIR}/{relative}"
        if _same_bytes(tracking, mlflow_run_id, artifact, path):
            continue
        folder = ARTIFACT_DIR if "/" not in relative else f"{ARTIFACT_DIR}/{relative.rsplit('/', 1)[0]}"
        tracking.client.log_artifact(mlflow_run_id, str(path), artifact_path=folder)
        uploaded += 1
    return uploaded
