"""The ten steps of Quick modeling wired together and the summaries the CLI shows (design 18 sections 3, 5).

`run_quick` and `resume_quick` start or resume a run (`guard.start_run` / `guard.start_resume`: the checks of
section 3.7, the kill switch, the exclusive training lease, the run directory) and execute the steps
(`steps.run_steps`: checkpoints, resume, audit events). Every step is a `StepSpec` over the functions of the
earlier tasks (intake, profile, split, screen, features, baseline, tune, final, record, report); a step
reads what it needs from the verified results of the earlier steps (`StepContext.prior`) and from the stored
copy of the data (`data/frame.parquet`), never from the original path after intake. A step that is skipped on
resume costs nothing, and the in-memory pieces a later step needs (the prepared frame, the split, the
matrices) are rebuilt from the stored results and CHECKED against them (a profile or split that does not come
out as stored is `run_corrupt`, never silently used).

Process rules (design 18 section 10): importing this module imports no table, model, tracking, plotting or
ledger library; each step imports what it uses when it runs. The booster libraries are asked once, at the
start of an execution, before anything that could load torch (`boosters.available_boosters()`). The torch
family (V06, `torch_family`) runs in plugin processes only: this process never imports torch.

The per-run lock `quick-<run id>.lock` (`run_lock`) is held while a run executes and while `quick report`
rebuilds the report, so that the two never write the report at the same time (busy: exit 73).

What a step records about resources: the wall seconds and the process' peak resident size accumulate in
`logs/resources.json` (written atomically after each step up to `final`); the `record` step reads that file
and never measures anything itself, so a resume records the numbers of the original execution.

The summary (`summarize`) is built from the stored step results only: counts, metric values, verdict words,
reason codes and the project-relative location of the report. No data value and no path of the data file.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import time
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from mlops_factory.canonical import digest_file, digest_json
from mlops_factory.paths import FactoryPaths
from mlops_factory.quick import guard
from mlops_factory.quick.errors import QuickError, Reason
from mlops_factory.quick.guard import RunSession
from mlops_factory.quick.ids import RUN_ID_RE, QuickPaths
from mlops_factory.quick.manifest import RunManifest, RunStore, atomic_write_bytes
from mlops_factory.quick.request import QuickRequest, ResumeRequest, default_metric
from mlops_factory.quick.results import (
    STEP_NAMES,
    BaselineResult,
    BaselineScore,
    FeatureResult,
    FinalResult,
    IntakeResult,
    ProfileResult,
    RecordResult,
    ScreenResult,
    SplitResult,
    StepResult,
    TaskKind,
    TuneResult,
)
from mlops_factory.quick.steps import RunOutcome, StepContext, StepSpec, run_steps

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd

    from mlops_factory.quick.boosters import BoosterStatus
    from mlops_factory.quick.final import SplitData
    from mlops_factory.quick.results import ColumnRoles
    from mlops_factory.quick.tune import FitData

TUNE_TIME_SHARE = (
    0.85  # of the time left of `--minutes` when the search starts; the rest is for final, record, report
)
RESOURCES_FILE = "resources.json"
FEATURES_STEM = "features_"  # models/features_tree.skops, models/features_linear.skops (A03 formats)
_FEATURE_KINDS: tuple[str, ...] = ("tree", "linear")
_STEPS_BEFORE_RECORD: tuple[str, ...] = STEP_NAMES[: STEP_NAMES.index("record")]
_REPORT_NAME = "report.md"
_SUMMARY_NAME = "summary.json"
NOT_READY = "not_ready"  # a CLI-local reason (like `outside_project`): `report` before `final` is done

__all__ = [
    "NOT_READY",
    "QuickRun",
    "ReportNotReady",
    "build_specs",
    "execute",
    "list_runs",
    "regenerate_report",
    "resume_quick",
    "run_lock",
    "run_quick",
    "show_run",
    "summarize",
]


# ----------------------------------------------------------------------------- the per-run lock


@contextmanager
def run_lock(paths: QuickPaths) -> Generator[None]:
    """Hold `.factory/locks/quick-<run id>.lock` (an exclusive, non-blocking `flock`) for the block.

    Held by `run`/`--resume` while the run executes and by `quick report` while it rebuilds the report; a
    holder that is alive makes the other one `QuickError(lease_busy)` (exit 73). The lock is released when
    the descriptor closes, also when the process dies.
    """
    import fcntl

    lock = paths.lock_path
    lock.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    fd = os.open(lock, flags, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise QuickError(Reason.lease_busy, why="run_in_use") from None
        yield
    finally:
        os.close(fd)


# ----------------------------------------------------------------------------- resources


def _peak_rss_mib() -> float:
    import resource
    import sys

    peak = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return (
        peak / (1024.0 * 1024.0) if sys.platform == "darwin" else peak / 1024.0
    )  # bytes on macOS, KiB elsewhere


def _read_resource_doc(paths: QuickPaths) -> dict[str, Any]:
    try:
        doc = json.loads((paths.logs_dir / RESOURCES_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def _finite_non_negative(v: object) -> float | None:
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v) or v < 0:
        return None
    return float(v)


def _read_resources(paths: QuickPaths) -> tuple[float | None, float | None]:
    """(wall seconds, peak RSS in MiB) the earlier steps stored, or None for a value that is absent or bad."""
    doc = _read_resource_doc(paths)
    return _finite_non_negative(doc.get("wall_seconds")), _finite_non_negative(doc.get("peak_rss_mib"))


def _add_resources(paths: QuickPaths, step: str, seconds: float) -> None:
    """Store the wall seconds of `step` (keyed by the step: a step that runs again after a crash between this
    note and its checkpoint replaces its entry instead of adding to it), the total, and the larger peak RSS.
    Best effort: a resource note must never fail a run."""
    with contextlib.suppress(OSError, ValueError):
        doc = _read_resource_doc(paths)
        raw = doc.get("steps")
        steps: dict[str, float] = {}
        if isinstance(raw, dict):
            for name, value in raw.items():
                kept = _finite_non_negative(value)
                if kept is not None and name in STEP_NAMES:
                    steps[name] = kept
        steps[step] = max(0.0, seconds)
        out = {
            "steps": steps,
            "wall_seconds": sum(steps.values()),
            "peak_rss_mib": max(_finite_non_negative(doc.get("peak_rss_mib")) or 0.0, _peak_rss_mib()),
        }
        atomic_write_bytes(paths.logs_dir / RESOURCES_FILE, json.dumps(out, sort_keys=True).encode("utf-8"))


# ----------------------------------------------------------------------------- the execution state


@dataclass(frozen=True)
class _Data:
    """The prepared frame split by the stored assignment (all columns, so the roles' positions apply)."""

    task: TaskKind
    n_classes: int | None
    class_order: tuple[Any, ...]
    roles: ColumnRoles  # after screen
    train: SplitData
    valid: SplitData
    test_index: np.ndarray
    prepared: pd.DataFrame
    y_all: np.ndarray


class _Run:
    """What the steps of one execution share. Everything here is rebuildable from the stored results."""

    def __init__(self, session: RunSession) -> None:
        self.session = session
        self.paths = session.paths
        self.store = session.store
        self.request = session.request
        self.limits = session.limits
        self.fpaths = session.paths.factory_paths
        self._check_kill = guard.running_kill_switch(self.fpaths.root)
        self.started = time.monotonic()
        self._boosters: BoosterStatus | None = None
        self._prepared: pd.DataFrame | None = None
        self._assignment: np.ndarray | None = None
        self._data: _Data | None = None
        self._fit: tuple[FitData, FitData] | None = None

    def kill(self) -> None:
        """The kill switch check (before a screen column, before a trial): 75 when set, 1 if unreadable."""
        self._check_kill("")

    # ---- the process-level questions
    @property
    def boosters(self) -> BoosterStatus:
        if self._boosters is None:
            from mlops_factory.quick.boosters import available_boosters

            self._boosters = available_boosters()
        return self._boosters

    def metric(self, task: TaskKind) -> str:
        return self.request.metric or default_metric(task)

    # ---- the rebuilt pieces
    def stored_frame(self) -> pd.DataFrame:
        import pandas as pd

        try:
            return pd.read_parquet(self.paths.frame_path, engine="pyarrow")
        except Exception:  # noqa: BLE001 - the library text can quote a cell
            raise QuickError(Reason.run_corrupt, file="frame", why="unreadable") from None

    def prepared(self, profile: ProfileResult) -> pd.DataFrame:
        """The prepared frame (`profile_frame`), checked against the stored profile result."""
        if self._prepared is None:
            from mlops_factory.quick.profile import profile_frame

            result, frame = profile_frame(self.stored_frame(), self.request, self.limits)
            if result.digest() != profile.digest():
                raise QuickError(Reason.run_corrupt, step="profile", why="not_reproducible")
            self._prepared = frame
        return self._prepared

    def assignment(self, profile: ProfileResult, split_result: SplitResult) -> np.ndarray:
        """The split assignment (`make_split`), checked against the stored split result."""
        if self._assignment is None:
            from mlops_factory.quick.split import make_split

            made, assignment = make_split(self.prepared(profile), profile.roles, self.request, profile)
            if made.digest() != split_result.digest():
                raise QuickError(Reason.run_corrupt, step="split", why="not_reproducible")
            self._assignment = assignment
        return self._assignment

    def data(self, ctx: StepContext) -> _Data:
        """The prepared frame cut into train, valid and the test rows (`test_index`), with the encoded target.

        The roles are the final ones (after screen). Available to the steps after `screen`."""
        if self._data is None:
            import numpy as np

            from mlops_factory.quick.final import SplitData, encode_target
            from mlops_factory.quick.profile import final_roles, positive_value

            profile = ctx.prior("profile", ProfileResult)
            split_result = ctx.prior("split", SplitResult)
            screened = ctx.prior("screen", ScreenResult)
            prepared = self.prepared(profile)
            assignment = self.assignment(profile, split_result)
            roles = final_roles(profile, screened)
            target = prepared.iloc[:, roles.target.position]
            y_all, order = encode_target(
                target, profile.task, positive_value(target) if profile.task == "binary" else None
            )
            n_classes: int | None = None if profile.task == "regression" else len(order)
            index = {name: np.flatnonzero(assignment == name) for name in ("train", "valid", "test")}

            def part(name: str) -> SplitData:
                rows = index[name]
                return SplitData(frame=prepared.iloc[rows].reset_index(drop=True), y=y_all[rows])

            self._data = _Data(
                task=profile.task,
                n_classes=n_classes,
                class_order=tuple(order),
                roles=roles,
                train=part("train"),
                valid=part("valid"),
                test_index=index["test"],
                prepared=prepared,
                y_all=y_all,
            )
        return self._data

    def fit_data(self, ctx: StepContext) -> tuple[FitData, FitData]:
        """(tree, linear) matrices of train and valid: the stored feature files applied to the frames.

        The files are checked against the digest the features step recorded (`run_corrupt` otherwise)."""
        if self._fit is None:
            from mlops_factory.quick import features
            from mlops_factory.quick.tune import FitData

            recorded = ctx.prior("features", FeatureResult).transformer_digest
            files = {
                k: self.paths.models_dir / f"{FEATURES_STEM}{k}{features.FEATURES_SUFFIX}"
                for k in _FEATURE_KINDS
            }
            try:
                digests = {k: digest_file(p) for k, p in files.items()}
            except OSError:
                raise QuickError(Reason.run_corrupt, file="models", why="features_missing") from None
            if digest_json(digests) != recorded:
                raise QuickError(Reason.run_corrupt, step="features", why="digest_mismatch")
            data = self.data(ctx)
            built: dict[str, FitData] = {}
            for kind, path in files.items():
                fitted = features.load_features(path, expected_digest=digests[kind])
                built[kind] = FitData(
                    X_train=features.transform(fitted, data.train.frame),
                    y_train=data.train.y,
                    X_valid=features.transform(fitted, data.valid.frame),
                    y_valid=data.valid.y,
                )
            self._fit = (built["tree"], built["linear"])
        return self._fit


# ----------------------------------------------------------------------------- the steps


def _step_intake(run: _Run, ctx: StepContext) -> StepResult:
    from mlops_factory.quick import intake

    if run.request.asset is not None:
        # D06: the same verified file as at the start (a resume reads it again): another commit, a changed
        # entry or a changed byte is `asset_changed`, never a silent different input
        from mlops_factory.quick import asset

        resolved = asset.resolve_asset(run.request.asset, run.fpaths)
        # Accepted behaviour: a mismatch here is terminal for the run (`asset_changed`, exit 1, state failed).
        # A resume never continues on other bytes or another registration; a new run starts from the entry.
        if resolved.provenance != ctx.manifest.asset:
            raise QuickError(Reason.path_refused, why="asset_changed")
        frame, result = intake.load_frame(resolved.path, run.request, run.limits, run.fpaths, asset_tree=True)
    else:
        assert run.request.data is not None  # the request model: exactly one of data and asset
        frame, result = intake.load_frame(run.request.data, run.request, run.limits, run.fpaths)
    stored = ctx.manifest.data_sha256
    if stored is not None and result.data_sha256 != stored:
        raise QuickError(
            Reason.run_corrupt, step="intake", why="data_changed"
        )  # not the file that was hashed
    if run.request.encoder is not None and run.request.text_column is not None:
        frame, result = _embed_text_column(run, ctx, frame, result)
    frame_digest = intake.write_frame(run.paths, frame)
    return result.model_copy(update={"frame_digest": frame_digest})


def _embed_text_column(
    run: _Run, ctx: StepContext, frame: pd.DataFrame, result: IntakeResult
) -> tuple[pd.DataFrame, IntakeResult]:
    """D07: the text column becomes the encoder's embedding columns before the frame is stored (no later step
    sees the text). The encoder asset and the plugin are verified again (a resume reads them again): another
    registration, a changed byte or another plugin digest is a refusal, never a silent other encoder. The
    counts of what was embedded go into the manifest (no text and no embedding value)."""
    from mlops_factory.quick import intake, text_embed

    assert run.request.encoder is not None and run.request.text_column is not None
    prepared = text_embed.prepare(run.request.encoder, run.fpaths)
    stored = ctx.manifest.text_embedding
    if stored is None or prepared.provenance != stored.without_counts():
        raise QuickError(Reason.path_refused, why="encoder_changed")
    work = run.paths.run_dir / "work" / "text_embed"
    deadline = run.started + run.request.minutes * 60.0
    try:
        embedded, counts = text_embed.apply(
            frame,
            run.request.text_column,
            prepared,
            limits=run.limits,
            work=work,
            seconds_left=lambda: deadline - time.monotonic(),
            before_call=run.kill,
        )
    finally:
        shutil.rmtree(run.paths.run_dir / "work", ignore_errors=True)
    done = prepared.provenance.model_copy(update={"counts": counts})
    ctx.store.update_manifest(lambda m: m.touch(text_embedding=done))
    changed = {"n_columns_used": embedded.shape[1], "dtype_counts": intake.dtype_counts(embedded)}
    return embedded, result.model_copy(update=changed)


def _step_profile(run: _Run, ctx: StepContext) -> StepResult:
    from mlops_factory.quick.profile import profile_frame

    ctx.prior("intake", IntakeResult)
    result, frame = profile_frame(run.stored_frame(), run.request, run.limits)
    if result.task == "regression" and int(frame.iloc[:, result.roles.target.position].nunique()) <= 1:
        # a regression target with one value predicts nothing and has no R2 (the profile reports it as read):
        # refused like a classification target with one class, before any model is fitted (found by A07)
        raise QuickError(Reason.single_class, n_classes=1, why="constant_target")
    run._prepared = frame
    return result


def _step_split(run: _Run, ctx: StepContext) -> StepResult:
    from mlops_factory.quick.split import make_split

    profile = ctx.prior("profile", ProfileResult)
    result, assignment = make_split(run.prepared(profile), profile.roles, run.request, profile)
    run._assignment = assignment
    return result


def _step_screen(run: _Run, ctx: StepContext) -> StepResult:
    from mlops_factory.quick.profile import screen

    profile = ctx.prior("profile", ProfileResult)
    split_result = ctx.prior("split", SplitResult)
    return screen(
        run.prepared(profile),
        run.assignment(profile, split_result),
        profile.roles,
        run.request,
        profile,
        before_check=run.kill,
    )


def _step_features(run: _Run, ctx: StepContext) -> StepResult:
    from mlops_factory.quick import features

    data = run.data(ctx)
    train_frame = data.train.frame
    fitted: dict[str, Any] = {}
    for kind in _FEATURE_KINDS:
        plan = features.build_feature_plan(data.roles, train_frame, for_linear=kind == "linear")
        fitted[kind], _matrix = features.fit_transform(plan, train_frame, limits=run.limits)
    digests = {
        kind: features.save_features(
            fitted[kind], run.paths.models_dir / f"{FEATURES_STEM}{kind}{features.FEATURES_SUFFIX}"
        )
        for kind in _FEATURE_KINDS
    }
    return features.feature_result(
        fitted["tree"],
        train_rows=len(train_frame),
        limits=run.limits,
        transformer_digest=digest_json(digests),
    )


def _step_baseline(run: _Run, ctx: StepContext) -> StepResult:
    from mlops_factory.quick import metrics, models

    data = run.data(ctx)
    tree, linear = run.fit_data(ctx)
    metric = run.metric(data.task)
    scores: dict[str, BaselineScore] = {}
    for name, fit in (("dummy", tree), ("linear", linear)):
        started = time.monotonic()
        model = models.make_baseline(
            cast("Any", name),
            data.task,
            run.request.seed,
            run.limits.cpu_threads,
            n_classes=data.n_classes,
            profile=run.limits.profile,
        )
        model.fit(fit.X_train, fit.y_train)
        value = metrics.compute(
            data.task, metric, fit.y_valid, model.predict_scores(fit.X_valid), n_classes=data.n_classes
        )
        scores[name] = BaselineScore(
            name=cast("Any", name), valid_value=value, wall_seconds=time.monotonic() - started
        )
    return BaselineResult(primary_metric=metric, dummy=scores["dummy"], linear=scores["linear"])


def _step_tune(run: _Run, ctx: StepContext) -> StepResult:
    from mlops_factory.quick.tune import TuneInputs, run_tune

    data = run.data(ctx)
    tree, linear = run.fit_data(ctx)
    baseline = ctx.prior("baseline", BaselineResult)
    left = run.request.minutes * 60.0 - (time.monotonic() - run.started)
    result = run_tune(
        TuneInputs(
            task=data.task,
            n_classes=data.n_classes,
            metric=baseline.primary_metric,
            seed=run.request.seed,
            trials=run.request.trials,
            limits=run.limits,
            boosters=run.boosters,
            tree=tree,
            linear=linear,
            study_path=run.paths.study_path,
            budget_seconds=max(0.0, left) * TUNE_TIME_SHARE,
            before_trial=run.kill,
            baseline_valid_value=baseline.linear.valid_value,
            run_dir=run.paths.run_dir,
            project_root=run.fpaths.root,
        )
    )
    ctx.record_artifact("study_db")  # the study is closed: its digest is what a resume checks
    return result


def _test_data(run: _Run, data: _Data, split_result: SplitResult) -> Any:
    """The test rows and what the interval method needs (group ids, or the time keys of a time split)."""
    import numpy as np
    import pandas as pd

    from mlops_factory.quick.final import TestData

    frame = data.prepared.iloc[data.test_index].reset_index(drop=True)
    y = data.y_all[data.test_index]
    groups: np.ndarray | None = None
    time_order: np.ndarray | None = None
    if split_result.strategy == "group" and data.roles.group_column is not None:
        groups = np.asarray(pd.factorize(frame.iloc[:, data.roles.group_column.position])[0], dtype=np.int64)
    if split_result.strategy == "time" and data.roles.time_column is not None:
        from mlops_factory.quick.split import _time_keys

        keys = _time_keys(frame, data.roles.time_column.position)
        finite = keys[np.isfinite(keys)]
        # a row without a time sorted last in the split: the same place (after every dated row) for the blocks
        time_order = np.where(np.isfinite(keys), keys, (float(finite.max()) + 1.0) if finite.size else 0.0)
    return TestData(frame=frame, y=y, groups=groups, time_order=time_order)


def _step_final(run: _Run, ctx: StepContext) -> StepResult:
    from mlops_factory.quick.final import FinalInputs, run_final

    data = run.data(ctx)
    split_result = ctx.prior("split", SplitResult)
    result = run_final(
        ctx,
        FinalInputs(
            task=data.task,
            n_classes=data.n_classes,
            metric=run.metric(data.task),
            seed=run.request.seed,
            limits=run.limits,
            roles=data.roles,
            split=split_result,
            class_order=data.class_order,
            train=data.train,
            valid=data.valid,
            test=lambda: _test_data(run, data, split_result),  # read only after the claim is persisted
            tune=ctx.prior("tune", TuneResult),
            run_dir=run.paths.run_dir,
            project_root=run.fpaths.root,
            boosters_ok=run.boosters.available,
            before_call=run.kill,  # V06: the kill switch between the model calls of the step
            deadline=run.started + run.request.minutes * 60.0,  # bounds a plugin family's importance
        ),
    )
    ctx.record_artifact("models")  # after the claim: its digests pin these files from now on
    return result


def _step_record(run: _Run, ctx: StepContext) -> StepResult:
    from mlops_factory.quick.record import open_tracker, quiet_tracking, record_run
    from mlops_factory.quick.report import load_report_inputs

    inputs = load_report_inputs(run.store)
    wall, rss = _read_resources(run.paths)  # the stored values, never a new measurement
    with quiet_tracking():
        return record_run(inputs, open_tracker(run.fpaths), wall_seconds=wall, peak_rss_mib_process=rss)


def _step_report(run: _Run, ctx: StepContext) -> StepResult:
    from mlops_factory.quick.record import attach_report_artifacts, open_tracking, quiet_tracking
    from mlops_factory.quick.report import load_report_inputs, write_report

    ctx.prior("record", RecordResult)
    result = write_report(run.paths, load_report_inputs(run.store))
    with quiet_tracking():
        attach_report_artifacts(open_tracking(run.fpaths), run.paths.run_id, run.paths.report_dir)
    return result


_STEP_FUNCTIONS: dict[str, Callable[[_Run, StepContext], StepResult]] = {
    "intake": _step_intake,
    "profile": _step_profile,
    "split": _step_split,
    "screen": _step_screen,
    "features": _step_features,
    "baseline": _step_baseline,
    "tune": _step_tune,
    "final": _step_final,
    "record": _step_record,
    "report": _step_report,
}


def _timed(run: _Run, name: str, fn: Callable[[_Run, StepContext], StepResult]) -> StepSpec:
    def go(ctx: StepContext) -> StepResult:
        started = time.monotonic()
        result = fn(run, ctx)
        if name in _STEPS_BEFORE_RECORD:
            _add_resources(run.paths, name, time.monotonic() - started)
        return result

    return StepSpec(name, go)


def build_specs(run: _Run) -> list[StepSpec]:
    """The ten steps in order."""
    return [_timed(run, name, _STEP_FUNCTIONS[name]) for name in STEP_NAMES]


def _finish_detail(results: Mapping[str, StepResult]) -> dict[str, object]:
    final = results.get("final")
    if not isinstance(final, FinalResult):
        return {}
    return {
        "primary_metric": final.primary_metric,
        "test_value": final.test_value,
        "verdict_vs_dummy": final.verdict_vs_dummy,
        "verdict_vs_linear": final.verdict_vs_linear,
    }


# ----------------------------------------------------------------------------- executing


@dataclass
class QuickRun:
    """A run after one execution (or the stored result of a succeeded one)."""

    run_id: str
    outcome: RunOutcome
    store: RunStore
    action: str  # "new", "continue" or "return_stored"


@contextmanager
def _thread_limits(n: int) -> Generator[None]:
    from mlops_factory.quick.models import thread_limits

    with thread_limits(n):
        yield


@contextmanager
def _without_lease_token() -> Generator[None]:
    """The lease token (`FACTORY_EXCLUSIVE_TOKEN`) is out of the environment for the block."""
    from mlops_factory.runtime import exclusive

    names = (exclusive.TOKEN_ENV, exclusive.ROOT_ENV)
    saved = {k: os.environ.pop(k) for k in names if k in os.environ}
    try:
        yield
    finally:
        os.environ.update(saved)


def _start_helper_processes() -> None:
    """Start the multiprocessing resource tracker WITHOUT the lease token in its environment.

    scikit-learn (its thread pool) starts this helper on first use, and it lives as long as the process.
    A helper that carries the token keeps the training lease alive after the run (`release_deferred`: the
    next training or resume in the same process, or until the helper dies, is refused with 73). Started here,
    before any model is fitted, it carries nothing, so leaving the run releases the lease."""
    from multiprocessing import resource_tracker

    with _without_lease_token():
        resource_tracker.ensure_running()


def execute(session: RunSession, *, before_step: Callable[[str], None] | None = None) -> RunOutcome:
    """Run the steps of a started or resumed session (the lease and the per-run lock are the caller's).

    `before_step(name)` runs before the session's own kill switch check, for each step that is not skipped; a
    `QuickError` it raises stops the run like the kill switch does, any `BaseException` is a crash (the
    manifest stays `running` and the run resumes as crashed). A `return_stored` session returns the stored
    result without running anything."""
    if session.action == "return_stored":
        return RunOutcome("succeeded", session.store.read_manifest(), dict(session.results), None, 0)
    run = _Run(session)
    _ = run.boosters  # asked first, before any step can load torch (design 18 section 10)
    _start_helper_processes()

    def before(name: str) -> None:
        if before_step is not None:
            before_step(name)
        session.before_step(name)

    from mlops_factory.quick.torch_family import enrolled_plugin_families

    # V06: a built-in plugin family joins the run when the project's allow-list names its plugin
    with _thread_limits(session.limits.cpu_threads), enrolled_plugin_families(run.fpaths.root):
        return run_steps(
            session.store,
            session.manifest,
            build_specs(run),
            before_step=before,
            emit=session.emit,
            finish_detail=_finish_detail,
        )


def run_quick(
    fpaths: FactoryPaths,
    request: QuickRequest,
    *,
    run_id: str | None = None,
    before_step: Callable[[str], None] | None = None,
) -> QuickRun:
    """Start a new run and execute it. A refusal before the run exists is a `QuickError` (nothing created)."""
    with guard.start_run(fpaths, request, run_id=run_id) as session, run_lock(session.paths):
        outcome = execute(session, before_step=before_step)
        return QuickRun(session.paths.run_id, outcome, session.store, session.action)


def resume_quick(
    fpaths: FactoryPaths, run_id: str, *, before_step: Callable[[str], None] | None = None
) -> QuickRun:
    """Resume a stored run (`stopped` or crashed), or return the stored result of a succeeded one."""
    ResumeRequest(run_id=run_id)  # a bad id is run_not_found
    paths = QuickPaths(fpaths, run_id)
    if not paths.exists():
        err = QuickError(Reason.run_not_found)
        err.run_id, err.run_created = run_id, False
        raise err
    try:
        with run_lock(paths), guard.start_resume(fpaths, run_id) as session:
            outcome = execute(session, before_step=before_step)
            return QuickRun(run_id, outcome, session.store, session.action)
    except QuickError as err:
        if err.run_id is None:
            err.run_id, err.run_created = run_id, True
        raise


# ----------------------------------------------------------------------------- what is shown


def _read_done(store: RunStore, manifest: RunManifest, name: str) -> StepResult | None:
    state = manifest.steps[name]
    if state.state != "done" or state.result_digest is None:
        return None
    return store.read_step(name, state.result_digest)


def _tolerant(store: RunStore, manifest: RunManifest, name: str) -> StepResult | None:
    try:
        return _read_done(store, manifest, name)
    except QuickError:
        return None


def _step_states(manifest: RunManifest) -> list[dict[str, str]]:
    return [{"step": n, "state": manifest.steps[n].state} for n in STEP_NAMES]


def _warning_count(results: Mapping[str, StepResult | None]) -> int:
    total = 0
    for result in results.values():
        warnings = getattr(result, "warnings", None)
        if isinstance(warnings, tuple):
            total += len(warnings)
    return total


def _relative(paths: QuickPaths, target: Path) -> str:
    return target.relative_to(paths.factory_paths.root).as_posix()


def summarize(store: RunStore) -> dict[str, Any]:
    """The summary of a stored run (design 18 section 3.4), from its manifest and verified step results.

    Keys: `run_id`, `state`, `task`, `primary_metric`, `test_value`, `dummy_value`, `linear_value`,
    `best_family`, `verdict_vs_dummy`, `verdict_vs_linear`, `report`, `summary` (project-relative paths, or
    None before a report exists), `steps`, `warnings` (how many), `reason`. Test values are the final
    evaluation's (one use of the test split); an undefined value is None. Unreadable results are
    `run_corrupt`."""
    manifest = store.read_manifest()
    results: dict[str, StepResult | None] = {n: _read_done(store, manifest, n) for n in STEP_NAMES}
    profile, baseline = results["profile"], results["baseline"]
    tune, final = results["tune"], results["final"]
    task = profile.task if isinstance(profile, ProfileResult) else None
    metric: str | None = store.read_request().metric
    if isinstance(final, FinalResult):
        metric = final.primary_metric
    elif isinstance(baseline, BaselineResult):
        metric = baseline.primary_metric
    best: str | None = None
    if isinstance(final, FinalResult):
        best = final.best_family
    elif isinstance(tune, TuneResult):
        best = tune.best_family
    report_dir = store.paths.report_dir
    has_report = (report_dir / _REPORT_NAME).is_file() and (report_dir / _SUMMARY_NAME).is_file()
    return {
        "run_id": manifest.run_id,
        "state": manifest.state,
        "task": task,
        "primary_metric": metric,
        "test_value": final.test_value if isinstance(final, FinalResult) else None,
        "dummy_value": final.dummy_value if isinstance(final, FinalResult) else None,
        "linear_value": final.linear_value if isinstance(final, FinalResult) else None,
        "best_family": best,
        "verdict_vs_dummy": final.verdict_vs_dummy if isinstance(final, FinalResult) else None,
        "verdict_vs_linear": final.verdict_vs_linear if isinstance(final, FinalResult) else None,
        "report": _relative(store.paths, report_dir / _REPORT_NAME) if has_report else None,
        "summary": _relative(store.paths, report_dir / _SUMMARY_NAME) if has_report else None,
        "steps": _step_states(manifest),
        "warnings": _warning_count(results),
        "reason": manifest.reason,
    }


class ReportNotReady(Exception):
    """`quick report` of a run that has not finished `final`: there is nothing to report yet. The run is
    unharmed (it may be `running`, `stopped` or `failed`); `state` is the manifest's real state."""

    def __init__(self, run_id: str, state: str) -> None:
        super().__init__(NOT_READY)
        self.run_id = run_id
        self.state = state


def _open_store(fpaths: FactoryPaths, run_id: str) -> RunStore:
    ResumeRequest(run_id=run_id)
    paths = QuickPaths(fpaths, run_id)
    if not paths.exists():
        raise QuickError(Reason.run_not_found)
    return RunStore(paths)


@contextmanager
def _of_existing_run(run_id: str) -> Generator[None]:
    """A refusal about a run that exists (a broken file, a busy lock) says so: `run_created` is true."""
    try:
        yield
    except QuickError as err:
        if err.run_id is None and err.reason is not Reason.run_not_found:
            err.run_id, err.run_created = run_id, True
        raise


def show_run(fpaths: FactoryPaths, run_id: str) -> dict[str, Any]:
    """`factory quick show`: the summary of one run, read only (no lock, nothing written)."""
    store = _open_store(fpaths, run_id)
    with _of_existing_run(run_id):
        return summarize(store)


def list_runs(fpaths: FactoryPaths, limit: int = 20) -> list[dict[str, Any]]:
    """The runs under `.factory/quick`, newest first (at most `limit`): run id, state, task, primary metric,
    the creation time. A run whose manifest cannot be read is listed as `unreadable` with `run_corrupt`."""
    if limit < 1:
        raise QuickError(Reason.invalid_argument, field="limit")
    root = fpaths.factory / "quick"
    try:
        names = sorted(
            p.name
            for p in root.iterdir()
            if RUN_ID_RE.fullmatch(p.name) and p.is_dir() and not p.is_symlink()
        )
    except FileNotFoundError:
        return []
    rows: list[tuple[tuple[str, str, str], dict[str, Any]]] = []
    for run_id in names:
        store = RunStore(QuickPaths(fpaths, run_id))
        try:
            manifest = store.read_manifest()
        except QuickError:
            rows.append(
                (
                    (run_id[:8], "", run_id),
                    {
                        "run_id": run_id,
                        "state": "unreadable",
                        "task": None,
                        "primary_metric": None,
                        "created_at": None,
                        "reason": "run_corrupt",
                    },
                )
            )
            continue
        profile = _tolerant(store, manifest, "profile")
        final = _tolerant(store, manifest, "final") or _tolerant(store, manifest, "baseline")
        metric = getattr(final, "primary_metric", None)
        rows.append(
            (
                (run_id[:8], manifest.created_at, run_id),
                {
                    "run_id": run_id,
                    "state": manifest.state,
                    "task": profile.task if isinstance(profile, ProfileResult) else None,
                    "primary_metric": metric if isinstance(metric, str) else None,
                    "created_at": manifest.created_at,
                    "reason": manifest.reason,
                },
            )
        )
    rows.sort(key=lambda item: item[0], reverse=True)
    return [row for _key, row in rows[:limit]]


def regenerate_report(fpaths: FactoryPaths, run_id: str) -> dict[str, Any]:
    """`factory quick report`: rebuild the report of a run from its stored results (idempotent: the same
    results give the same bytes), under the per-run lock (busy: `QuickError(lease_busy)`, exit 73).

    The report needs the steps up to `final` (otherwise `ReportNotReady`, with the run's real state). When
    the record step is done, the files are attached to the MLflow final run again (a file whose bytes are
    already attached is not uploaded again). Nothing in the run's manifest or checkpoints changes."""
    store = _open_store(fpaths, run_id)
    with _of_existing_run(run_id), run_lock(store.paths):
        from mlops_factory.quick.report import load_report_inputs, write_report

        manifest = store.read_manifest()
        if manifest.steps["final"].state != "done":
            raise ReportNotReady(run_id, manifest.state)
        write_report(store.paths, load_report_inputs(store))
        if manifest.steps["record"].state == "done":
            from mlops_factory.quick.record import attach_report_artifacts, open_tracking, quiet_tracking

            with quiet_tracking():
                attach_report_artifacts(open_tracking(fpaths), run_id, store.paths.report_dir)
        return summarize(store)
