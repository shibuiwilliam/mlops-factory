"""`factory discover evaluate`: the quick pipeline on the project's table, dev evaluation only (ADR-0088
decision 5, stage 6).

The project (`project.json`, made by `scaffold` on a person's decision) of the `tabular` template is turned
into a `QuickRequest` and run by `quick.pipeline.run_quick`, the machinery of `factory quick run`: the same
ten steps, the same
exclusive training lease, the same kill switch, the same run directory `.factory/quick/<run id>/`, MLflow
experiment, audit events and quick report. The test split is used once per quick run and the searched values
are optimistic, as quick says.

A project of the `ranking` template (A11) is handed to `ranking.evaluate_project` after the same gate, design
and
data checks: it takes no `--trials`, has no quick run, and its result is `ranking/<run id>.json` (see there).
Every safeguard below holds for it too (`test_spent` and the `test_claimed` event make the design spent).

What this stage adds, and what it does not:

- the correspondence project -> quick run is written into `project.json` (an entry of `evaluations`: the run
  id, where it lives, the state and the reason code, the settings used) after the run, and ONE `evaluated`
  audit event of the discovery records the same (run id, state, digests). The quick run itself has its own
  events. If the process dies between the end of the quick run and this record, the run exists and is not
  linked: `factory quick list` shows it and a new `evaluate` makes a new run.
- it refuses when the project's decision, goal, profile or options are no longer the ones it rests on
  (`project_stale`), when `project.json` is not a file that `scaffold` or `evaluate` published
  (`project_invalid`: the ledger holds no event with its digests), when the table is not the file the
  project was made on (`data_changed`, checked before the run and again against the bytes quick itself
  read), and when the design is spent (`already_evaluated`: an evaluation succeeded or claimed the test
  split, and a second look at the same test split is a new discovery). A run that failed or stopped BEFORE
  the test split was claimed is recorded and may be run again, or the project scaffolded again. A run that
  read other bytes than the profiled table is recorded as failed with reason `data_changed`; it links no
  report and prints no value.
- it never reads or writes the acceptance, the holdout, a permit, a deployment or the Registry, creates no
  job row and reserves no budget (the ledger gets audit events only).

Nothing of the data leaves: the outputs are the run id, the state, counts and metric values (aggregates of
quick's own summary), never a column name, a value or the path of the data.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from mlops_factory.canonical import format_utc
from mlops_factory.discovery import project as project_mod
from mlops_factory.discovery.errors import DiscoveryError, Reason
from mlops_factory.paths import FactoryPaths
from mlops_factory.quick.errors import QuickError

__all__ = ["evaluate", "not_succeeded"]


def _request(project: project_mod.ProjectDocument, settings: project_mod.QuickSettings) -> Any:
    from mlops_factory.quick.request import QuickRequest

    return QuickRequest(
        data=project.data.path,
        target=project.columns.target,
        task=project_mod._task_for_quick(project.task),  # type: ignore[arg-type]
        time_column=project.columns.time,
        group_column=project.columns.group,
        exclude=tuple(project.columns.exclude),
        metric=project.metric.name,
        trials=settings.trials,
        minutes=settings.minutes,
        seed=settings.seed,
        profile=settings.profile,  # type: ignore[arg-type]
    )


def _settings(
    project: project_mod.ProjectDocument,
    trials: int | None,
    minutes: int | None,
    seed: int | None,
    profile: str | None,
) -> project_mod.QuickSettings:
    base = project.quick.model_dump()
    given = {"trials": trials, "minutes": minutes, "seed": seed, "profile": profile}
    try:
        return project_mod.QuickSettings.model_validate(
            {**base, **{k: v for k, v in given.items() if v is not None}}
        )
    except Exception:  # noqa: BLE001 - the text of a validation error can quote the value
        raise DiscoveryError(Reason.invalid_argument, why="quick_settings") from None


def _check_data_unchanged(paths: FactoryPaths, project: project_mod.ProjectDocument) -> None:
    from mlops_factory.quick import intake

    try:
        real = intake.check_data_path(project.data.path, paths)
        digest = intake.hash_data_file(real)
    except QuickError as err:
        raise project_mod.from_quick_error(err) from None
    if digest != project.data.sha256:
        raise DiscoveryError(Reason.data_changed)


def evaluate(
    paths: FactoryPaths,
    discovery_id: str,
    *,
    trials: int | None = None,
    minutes: int | None = None,
    seed: int | None = None,
    profile: str | None = None,
    now: datetime | None = None,
) -> tuple[project_mod.ProjectDocument, project_mod.Evaluation, dict[str, Any]]:
    """Run the quick pipeline for the project of `discovery_id` and record the run.

    Returns the project with the new evaluation, the evaluation and quick's summary of the run. A quick run
    that did not succeed is recorded too and then raised as `evaluation_not_succeeded` by the caller (the
    returned evaluation says which state it ended in)."""
    from mlops_factory.quick import pipeline
    from mlops_factory.quick.ids import QuickPaths, new_run_id

    docs, _decision, _ = project_mod.open_project(paths, discovery_id)
    where = docs.where
    with project_mod.project_lock(where):
        # everything is read again under the lock: the decision, the documents, the project and its events
        _docs, _decision, project = project_mod.open_project(paths, discovery_id)
        if project.design_locked():
            raise DiscoveryError(Reason.already_evaluated)
        _check_data_unchanged(paths, project)
        if project.template == "ranking":
            from mlops_factory.discovery import ranking

            if trials is not None:  # a ranking evaluation has no search
                raise DiscoveryError(Reason.invalid_argument, why="not_used_by_template", fields=["trials"])
            ranked = _settings(project, None, minutes, seed, profile)
            if not 1 <= ranked.minutes <= ranking.MINUTES_MAX:
                raise DiscoveryError(Reason.invalid_argument, why="quick_settings")
            return ranking.evaluate_project(paths, where, project, ranked, now=now)
        settings = _settings(project, trials, minutes, seed, profile)
        try:
            request = _request(project, settings)
            run_id = new_run_id()
            qr = pipeline.run_quick(paths, request, run_id=run_id)
        except QuickError as err:  # nothing was created (a refusal before the run directory exists)
            raise project_mod.from_quick_error(err) from None
        summary = pipeline.summarize(qr.store)
        outcome = qr.outcome
        state = outcome.state if outcome.state in ("succeeded", "stopped", "failed") else "failed"
        reason = None if state == "succeeded" else (outcome.reason or "unknown")
        spent = _test_split_claimed(qr.store)
        intake = outcome.results.get("intake")
        if intake is not None and getattr(intake, "data_sha256", None) != project.data.sha256:
            # quick read other bytes than the profiled table (the file changed after the check above): the
            # run is void for this project. It is recorded, links no report and prints no value.
            state, reason, spent, summary = "failed", "data_changed", False, {}
        found = summary.get("task")
        quick_paths = QuickPaths(paths, qr.run_id)
        evaluation = project_mod.Evaluation(
            run_id=qr.run_id,
            location=quick_paths.run_dir.relative_to(paths.root).as_posix(),
            report=summary.get("report") if summary else None,
            state=state,  # type: ignore[arg-type]
            reason=reason if isinstance(reason, str) and reason.isidentifier() else None,
            settings=settings,
            task_found=found if found in ("binary", "multiclass", "regression") else None,
            test_spent=spent,
            evaluated_at=format_utc(now or datetime.now(UTC)),
        )
        updated = project_mod.with_evaluation(project, evaluation)
        project_mod.write_project(
            paths,
            where,
            updated,
            "evaluated",
            quick_run_id=evaluation.run_id,
            quick_state=evaluation.state,
            quick_reason=evaluation.reason,
            task_found=evaluation.task_found,
            test_spent=evaluation.test_spent,
            task_planned=project.task,
            trials=settings.trials,
            minutes=settings.minutes,
            seed=settings.seed,
            profile=settings.profile,
            evaluation_count=len(updated.evaluations),
        )
    return updated, evaluation, summary


def _test_split_claimed(store: Any) -> bool:
    """Whether the quick run claimed its test split (the manifest says so). An unreadable manifest counts as
    claimed: the design is only left open when it is known that the test split was not touched."""
    try:
        return bool(store.read_manifest().test_claim is not None)
    except QuickError:
        return True


def not_succeeded(evaluation: project_mod.Evaluation) -> DiscoveryError:
    """The refusal that reports a quick run that failed or stopped (its record is kept in the project)."""
    return DiscoveryError(
        Reason.evaluation_not_succeeded, quick_state=evaluation.state, quick_reason=evaluation.reason
    )
