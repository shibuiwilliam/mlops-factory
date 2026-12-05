"""The hyperparameter search of Quick modeling (design 18 sections 5.9 and 7; task A04).

`run_tune(inputs)` searches the candidate families with Optuna, one study per family in ONE SQLite file
(`study.db`), and returns a `TuneResult`. The pipeline step (A06) builds `TuneInputs` from the stored
results, calls it, and then calls `ctx.record_artifact("study_db")` (recording the study's digest is the
PIPELINE's job: the study is closed and flushed when `run_tune` returns).

What the search does

- Allocation (`allocate_trials`): the usable families in the priority order hgb, linear (logistic / ridge),
  lightgbm, xgboost, then any family registered after them by its descriptor's priority
  (`models.available_families`; a family behind a closed gate, such as a booster that is not available, is
  not counted). Every family gets `floor(trials / F)`, the remainder goes to the first families one by
  one, so the sum is EXACTLY `trials`. With `trials < F` only the first `trials` families search (one
  trial each); the rest get a `family_skipped_budget` warning. The baselines are not tuned and are never
  skipped (the baseline step evaluates them).
- Time (`time_slice`): when a family starts, it gets the remaining time times
  (its remaining trials / the remaining trials of every family not yet finished). A family that ends early
  gives its unused time to the later ones; a slow first family cannot take the later families' time.
  `budget_seconds` counts from the start of `run_tune`; the clock is injectable. A trial is never
  interrupted: the time is checked BEFORE each trial. `limits.max_trial_minutes` is a SOFT limit checked
  between trials: a trial that took longer ends its family (its value is kept; the cut is `time_cut`).
- Sampler: `TPESampler(seed=derive_sampler_seed(seed, trial_number), n_startup_trials=startup_trials(cap))`
  re-created for every ask (`cap` = the trials allocated to the family), sequential ask/tell (no
  `study.optimize`). The objective is the primary metric of a model fitted on the TRAIN matrix and scored on
  the VALID matrix; this module never sees the test split.
- Failures: a trial that raises, or whose metric is undefined (None / NaN), is told to Optuna as FAIL and
  counted as used (never retried). Only the exception CLASS NAME is kept (`TuneResult.failure_types`); a
  library's text can echo a value. A family whose every allocated trial failed is dropped
  (`family_failed`); every family dropped is `QuickError(no_model)`. When time ended before any trial
  completed, the result selects the linear BASELINE (`best_family="linear_baseline"`, warning
  `no_trials_completed`).
- Resume: `study.db` already holds trials. Completed and failed trials count as used (the quota is the
  allocation, not "completed trials"); a trial a crash left RUNNING is set to FAIL, counted as used and
  failed (a trial that killed the process is not run again), and reported in `stale_failed`. With the same
  seed and the same finished trials the ask sequence continues deterministically (the sampler seed depends
  only on the trial number). A run whose quotas are all used just rebuilds its result from the study.
- Kill switch: `before_trial()` runs before every ask and may raise `QuickError` (exit 75); it propagates
  after the study is closed, leaving no RUNNING trial, so the step stops and resumes.
- Selection: the best valid value over all complete trials (direction of the metric); equal values go to the
  simpler family (`models.TIE_BREAK_ORDER`), then to the earlier trial. The value is OPTIMISTIC: valid chose
  the model (`TuneResult.optimistic`).
- Safety: a study path with `?`, `#` or `%`, a symlink at the file or the three directories above it, or a
  file that is not an SQLite database is refused (`path_refused` / `run_corrupt`). Parameters in the result
  are the numbers of the family's search space (`models.search_space`), nothing else.
"""

from __future__ import annotations

import contextlib
import contextvars
import math
import re
import time
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import optuna
from optuna.distributions import BaseDistribution, FloatDistribution, IntDistribution
from optuna.samplers import TPESampler
from optuna.trial import FrozenTrial, TrialState

from mlops_factory.canonical import digest_json
from mlops_factory.quick import metrics, models
from mlops_factory.quick.boosters import BoosterStatus
from mlops_factory.quick.errors import QuickError, Reason, WarningCode
from mlops_factory.quick.families import BOOSTER_GATE, run_context
from mlops_factory.quick.limits import Limits
from mlops_factory.quick.metrics import Direction
from mlops_factory.quick.results import (
    FamilyTune,
    StepWarning,
    TaskKind,
    TrialPoint,
    TuneResult,
)
from mlops_factory.tuning.study import derive_sampler_seed, startup_trials

optuna.logging.set_verbosity(optuna.logging.WARNING)

SQLITE_MAGIC = b"SQLite format 3\x00"
_UNSAFE_PATH_CHARS = "?#%"
_TIE = 1e-12  # two values closer than this are the same value (floating-point noise)
_CLASS_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,80}$")
STUDY_PREFIX = "quick-"

__all__ = [
    "Allocation",
    "FitData",
    "TuneInputs",
    "allocate_trials",
    "run_tune",
    "storage_url",
    "study_name",
    "time_slice",
]


# --------------------------------------------------------------------------------------------- inputs


@dataclass(frozen=True)
class FitData:
    """The train and valid matrices of one feature plan (rows aligned with their targets)."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_valid: np.ndarray
    y_valid: np.ndarray


@dataclass(frozen=True)
class TuneInputs:
    """Everything `run_tune` needs. No test row is in here.

    `tree` and `linear` are the matrices of the two feature plans (`features.build_feature_plan` with
    `for_linear` False / True, fitted on train): a family whose descriptor reads `linear` (logistic, ridge)
    reads `linear`, every other family reads `tree`. `metric` is the primary metric (the direction follows
    `metrics.direction`).
    `boosters` is the answer of `boosters.available_boosters()` (the booster families are searched only when
    it says so). `budget_seconds` is the time left for the search counted from the call (None: no limit);
    `clock` is `time.monotonic` unless a test injects one. `before_trial` is the kill-switch check: it may
    raise `QuickError` (exit 75). `baseline_valid_value` is the linear baseline's valid value, used only
    when no trial completes in time. `run_dir` and `project_root` (V05) give every model call its
    `families.FamilyContext` (a work directory `<run_dir>/work/<family>/trial-<NNN>`, the project whose
    plugin allow-list applies, and the deadline of the trial's time share); `gates` answers gates other
    than `boosters` (a gate nobody answers is asked with the family's probe).
    """

    task: TaskKind
    n_classes: int | None
    metric: str
    seed: int
    trials: int
    limits: Limits
    boosters: BoosterStatus
    tree: FitData
    linear: FitData
    study_path: Path
    budget_seconds: float | None = None
    before_trial: Callable[[], None] | None = None
    clock: Callable[[], float] = field(default=time.monotonic)
    baseline_valid_value: float | None = None
    run_dir: Path | None = None
    project_root: Path | None = None
    gates: Mapping[str, bool] | None = None


# ----------------------------------------------------------------------------------------- allocation


@dataclass(frozen=True)
class Allocation:
    """`counts`: family -> allocated trials (families in priority order, skipped ones absent);
    `skipped`: the families that got no trial because `trials < F`."""

    counts: dict[str, int]
    skipped: tuple[str, ...]


def allocate_trials(trials: int, families: tuple[str, ...]) -> Allocation:
    """`floor(trials / F)` each, the remainder one by one to the first families; the sum is exactly `trials`.

    With `trials < F` only the first `trials` families search (1 each) and the others are skipped."""
    if trials < 1:
        raise ValueError("trials must be at least 1")
    f = len(families)
    if f == 0:
        raise QuickError(Reason.no_model, why="no_family")
    if trials < f:
        return Allocation({name: 1 for name in families[:trials]}, tuple(families[trials:]))
    base, extra = divmod(trials, f)
    return Allocation({name: base + (1 if i < extra else 0) for i, name in enumerate(families)}, ())


def time_slice(remaining_seconds: float, family_trials_left: int, all_trials_left: int) -> float:
    """The time a family may use: the remaining time times its share of the remaining trials."""
    if all_trials_left <= 0 or family_trials_left <= 0:
        return 0.0
    return max(0.0, remaining_seconds) * (family_trials_left / all_trials_left)


# ------------------------------------------------------------------------------------------ the store


def storage_url(path: Path) -> str:
    """The SQLAlchemy URL of the study file, or `QuickError(path_refused)`.

    Refused: a relative path, `?`, `#` or `%` in the path (they would corrupt the URL), a NUL byte, a symlink
    at the file or at any of the three directories above it (run, `quick`, `.factory`), and an existing
    file that is not a regular file. An existing non-empty file must start with the SQLite header
    (`run_corrupt` otherwise: the DB is never repaired).
    """
    db = Path(path)
    text = str(db)
    if not db.is_absolute() or "\x00" in text or any(c in text for c in _UNSAFE_PATH_CHARS):
        raise QuickError(Reason.path_refused, why="study_path_unsafe")
    chain = [db, *list(db.parents)[:3]]
    if any(p.is_symlink() for p in chain):
        raise QuickError(Reason.path_refused, why="study_path_symlink")
    if db.exists():
        if not db.is_file():
            raise QuickError(Reason.path_refused, why="study_path_not_a_file")
        if db.stat().st_size > 0:
            with db.open("rb") as fh:
                if fh.read(len(SQLITE_MAGIC)) != SQLITE_MAGIC:
                    raise QuickError(Reason.run_corrupt, why="study_db_not_sqlite")
    return f"sqlite:///{text}"


def study_name(family: str) -> str:
    return f"{STUDY_PREFIX}{family}"


def _distributions(family: str) -> dict[str, BaseDistribution]:
    out: dict[str, BaseDistribution] = {}
    for spec in models.search_space(family):
        if spec.integer:
            out[spec.name] = IntDistribution(int(spec.low), int(spec.high), log=spec.log)
        else:
            out[spec.name] = FloatDistribution(float(spec.low), float(spec.high), log=spec.log)
    return out


@contextmanager
def _storage_guard(why: str) -> Generator[None]:
    """Optuna and SQLAlchemy errors may carry paths or parameters: only a reason code leaves."""
    try:
        yield
    except QuickError:
        raise
    except Exception:  # noqa: BLE001 - the library text is never kept
        raise QuickError(Reason.run_corrupt, why=why) from None


# ------------------------------------------------------------------------------------- one family


@dataclass
class _Family:
    name: str
    allocated: int
    study: optuna.Study
    used: int = 0  # completed + failed trials in the study
    stale: int = 0
    time_cut: bool = False
    failure_types: dict[str, int] = field(default_factory=dict)

    def counts(self) -> tuple[int, int]:
        trials = self.study.get_trials(deepcopy=False)
        completed = sum(1 for t in trials if t.state == TrialState.COMPLETE)
        failed = sum(1 for t in trials if t.state == TrialState.FAIL)
        return completed, failed

    @property
    def remaining(self) -> int:
        return max(0, self.allocated - self.used)


def _open_family(storage: Any, name: str, allocated: int, direction: Direction, seed: int) -> _Family:
    with _storage_guard("study_unreadable"):
        study = optuna.create_study(
            study_name=study_name(name),
            storage=storage,
            direction=direction,
            load_if_exists=True,
            sampler=TPESampler(seed=derive_sampler_seed(seed, 0), n_startup_trials=startup_trials(allocated)),
        )
        stale = 0
        for t in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
            study.tell(t.number, state=TrialState.FAIL)  # a crash left it: failed, never run again
            stale += 1
        trials = study.get_trials(deepcopy=False)
        used = sum(1 for t in trials if t.state in (TrialState.COMPLETE, TrialState.FAIL))
    return _Family(name=name, allocated=allocated, study=study, used=used, stale=stale)


def _class_name(exc: BaseException) -> str:
    name = type(exc).__name__
    return name if _CLASS_NAME.fullmatch(name) else "Exception"


# the trial being evaluated: (its work label, the `time.monotonic()` deadline of its time share)
_TRIAL: contextvars.ContextVar[tuple[str, float | None] | None] = contextvars.ContextVar(
    "quick_tune_trial", default=None
)


def _evaluate(inputs: TuneInputs, family: str, params: dict[str, float | int]) -> float | None:
    """Fit on train, score on valid: the only place a value of the search is made."""
    data = inputs.linear if models.needs_scaling(family) else inputs.tree
    label, deadline = _TRIAL.get() or ("trial", None)
    context = run_context(
        seed=inputs.seed,
        family=family,
        label=label,
        purpose="trial",
        run_dir=inputs.run_dir,
        project_root=inputs.project_root,
        deadline=deadline,
    )
    model = models.make_model(
        family,
        inputs.task,
        params,
        inputs.seed,
        inputs.limits.cpu_threads,
        n_classes=inputs.n_classes,
        profile=inputs.limits.profile,
        context=context,
    )
    model.fit(data.X_train, data.y_train)
    scores = model.predict_scores(data.X_valid)
    value = metrics.compute(inputs.task, inputs.metric, data.y_valid, scores, n_classes=inputs.n_classes)
    if value is None or not math.isfinite(value):
        return None
    return float(value)


def _run_one_trial(inputs: TuneInputs, fam: _Family, *, seconds_left: float | None = None) -> bool:
    """Ask, evaluate, tell one trial. Returns True when it completed, False when it failed. `seconds_left`
    is what remains of the family's time share (the trial's deadline in its `FamilyContext`)."""
    number = len(fam.study.get_trials(deepcopy=False))
    with _storage_guard("study_unreadable"):
        fam.study.sampler = TPESampler(
            seed=derive_sampler_seed(inputs.seed, number),
            n_startup_trials=startup_trials(fam.allocated),
        )
        trial = fam.study.ask(_distributions(fam.name))
        params = {k: v for k, v in trial.params.items()}
    value: float | None
    deadline = None if seconds_left is None else time.monotonic() + max(0.0, seconds_left)
    token = _TRIAL.set((f"trial-{number:03d}", deadline))
    try:
        value = _evaluate(inputs, fam.name, cast("dict[str, float | int]", params))
    except Exception as exc:  # noqa: BLE001 - only the class name is kept (a QuickError is a failure too)
        value = None
        _count_failure(fam, exc)
    else:
        if value is None:
            _count_failure(fam, None)
    finally:
        _TRIAL.reset(token)
    with _storage_guard("study_unreadable"):
        if value is None:
            fam.study.tell(trial, state=TrialState.FAIL)
        else:
            fam.study.tell(trial, value)
    fam.used += 1
    return value is not None


def _count_failure(fam: _Family, exc: BaseException | None) -> None:
    name = "UndefinedMetric" if exc is None else _class_name(exc)
    fam.failure_types[name] = fam.failure_types.get(name, 0) + 1


def _search(inputs: TuneInputs, fams: list[_Family], deadline: float | None) -> bool:
    """The sequential search over the families in order. Returns whether time cut anything."""
    clock = inputs.clock
    cut = False
    max_trial = inputs.limits.max_trial_minutes * 60.0
    for index, fam in enumerate(fams):
        if fam.remaining == 0:
            continue
        all_left = sum(f.remaining for f in fams[index:])
        started = clock()
        slice_end: float | None = None
        if deadline is not None:
            slice_end = started + time_slice(deadline - started, fam.remaining, all_left)
        while fam.remaining > 0:
            if inputs.before_trial is not None:
                inputs.before_trial()
            now = clock()
            if deadline is not None and (now >= deadline or (slice_end is not None and now >= slice_end)):
                fam.time_cut = cut = True
                break
            began = now
            ends = [t for t in (deadline, slice_end) if t is not None]
            _run_one_trial(inputs, fam, seconds_left=min(ends) - now if ends else None)
            if fam.remaining > 0 and clock() - began > max_trial:
                fam.time_cut = cut = True  # the soft per-trial limit: the next trial would likely be as slow
                break
    return cut


# -------------------------------------------------------------------------------------- the result


def _params_of(family: str, trial: FrozenTrial) -> dict[str, float | int]:
    names = {spec.name for spec in models.search_space(family)}
    if set(trial.params) != names:
        raise QuickError(Reason.run_corrupt, why="study_params_mismatch")
    out: dict[str, float | int] = {}
    for key, value in trial.params.items():
        if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(float(value)):
            raise QuickError(Reason.run_corrupt, why="study_params_mismatch")
        out[key] = value
    return out


def _better(a: float, b: float, direction: str) -> bool:
    return a > b + _TIE if direction == "maximize" else a < b - _TIE


def _select(fams: list[_Family], direction: str) -> tuple[str, dict[str, float | int], float] | None:
    """The best complete trial. Every complete trial's parameters are checked against the family's space
    (a trial of another space in the DB is `run_corrupt`), not only the winner's."""
    best: tuple[str, dict[str, float | int], float] | None = None
    for fam in fams:
        for trial in fam.study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)):
            params = _params_of(fam.name, trial)
            value = trial.value
            if value is None or not math.isfinite(value):
                continue
            if (
                best is None
                or _better(value, best[2], direction)
                or (
                    abs(value - best[2]) <= _TIE
                    and models.tie_break_rank(fam.name) < models.tie_break_rank(best[0])
                )
            ):
                best = (fam.name, params, float(value))
    return best


def _family_best(fam: _Family, direction: str) -> float | None:
    values = [
        t.value
        for t in fam.study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,))
        if t.value is not None
    ]
    if not values:
        return None
    return float(max(values) if direction == "maximize" else min(values))


def _history(fams: list[_Family]) -> tuple[TrialPoint, ...]:
    points: list[TrialPoint] = []
    for fam in fams:
        for t in sorted(fam.study.get_trials(deepcopy=False), key=lambda x: x.number):
            if t.state == TrialState.COMPLETE:
                state = "complete"
            elif t.state == TrialState.FAIL:
                state = "fail"
            else:
                continue
            params = {
                k: v for k, v in t.params.items() if k in {s.name for s in models.search_space(fam.name)}
            }
            points.append(
                TrialPoint(
                    family=cast("Any", fam.name),
                    number=t.number,
                    value=t.value if state == "complete" else None,
                    state=cast("Any", state),
                    params_digest=digest_json(params) if params else None,
                )
            )
    return tuple(points)


def _booster_warnings(inputs: TuneInputs) -> list[StepWarning]:
    """`booster_unavailable` for each booster family the task could use and the process cannot."""
    wanted = set(models.candidate_families(inputs.task)) & set(models.BOOSTER_FAMILIES)
    return [w for w in inputs.boosters.warnings() if (w.detail or "").split(" ")[0] in wanted]


def _unavailable_warnings(unusable: Mapping[str, Any]) -> list[StepWarning]:
    """`family_unavailable` ("<family> <reason code>") for each family behind a gate other than `boosters`
    that the process cannot use (the boosters keep `booster_unavailable`, as in M11)."""
    return [
        StepWarning(code=WarningCode.family_unavailable, detail=f"{name} {answer.reason or 'unavailable'}")
        for name, answer in unusable.items()
        if models.descriptor(name).requires != BOOSTER_GATE
    ]


def run_tune(inputs: TuneInputs) -> TuneResult:
    """Search the families and return the `TuneResult` (see the module text for every rule)."""
    if inputs.trials < 1:
        raise QuickError(Reason.invalid_argument, field="trials")
    clock = inputs.clock
    t0 = clock()
    deadline = None if inputs.budget_seconds is None else t0 + max(0.0, float(inputs.budget_seconds))
    direction = metrics.direction(inputs.metric)
    answers = models.family_availability(inputs.task, inputs.boosters.available, gates=inputs.gates)
    families = tuple(name for name, answer in answers if answer.ok)
    allocation = allocate_trials(inputs.trials, families)
    url = storage_url(inputs.study_path)
    warnings: list[StepWarning] = _booster_warnings(inputs)
    warnings.extend(_unavailable_warnings({name: answer for name, answer in answers if not answer.ok}))
    warnings.extend(
        StepWarning(code=WarningCode.family_skipped_budget, detail=name) for name in allocation.skipped
    )
    storage: Any = None
    fams: list[_Family] = []
    try:
        with _storage_guard("study_unreadable"):
            storage = optuna.storages.RDBStorage(url, engine_kwargs={"connect_args": {"timeout": 30}})
        for name, count in allocation.counts.items():
            fams.append(_open_family(storage, name, count, direction, inputs.seed))
        cut = _search(inputs, fams, deadline)
        return _result(inputs, fams, allocation, direction, warnings, cut, clock() - t0)
    finally:
        if storage is not None:
            with contextlib.suppress(Exception):  # closing must not hide the real outcome
                storage.engine.dispose()


def _result(
    inputs: TuneInputs,
    fams: list[_Family],
    allocation: Allocation,
    direction: str,
    warnings: list[StepWarning],
    cut: bool,
    wall: float,
) -> TuneResult:
    summaries: list[FamilyTune] = []
    failure_types: dict[str, int] = {}
    total_completed = total_failed = stale = 0
    for fam in fams:
        completed, failed = fam.counts()
        total_completed += completed
        total_failed += failed
        stale += fam.stale
        for name, n in fam.failure_types.items():
            failure_types[name] = failure_types.get(name, 0) + n
        dropped = completed == 0 and failed >= fam.allocated and fam.allocated > 0
        if dropped:
            warnings.append(StepWarning(code=WarningCode.family_failed, detail=fam.name))
        summaries.append(
            FamilyTune(
                family=cast("Any", fam.name),
                allocated_trials=fam.allocated,
                completed=completed,
                failed=failed,
                best_value=_family_best(fam, direction),
                dropped=dropped,
                time_cut=fam.time_cut,
            )
        )
    summaries.extend(
        FamilyTune(family=cast("Any", name), allocated_trials=0, completed=0, failed=0, skipped_budget=True)
        for name in allocation.skipped
    )
    if total_failed:
        warnings.append(StepWarning(code=WarningCode.trial_failed, count=total_failed))
    best = _select(fams, direction)
    best_family: str
    best_params: dict[str, float | int | str | bool]
    best_value: float | None
    if best is None:
        if not cut:  # every allocated trial failed: nothing to build a model from
            raise QuickError(Reason.no_model, failed=total_failed, families=len(fams))
        warnings.append(StepWarning(code=WarningCode.no_trials_completed))
        best_family, best_params, best_value = "linear_baseline", {}, inputs.baseline_valid_value
    else:
        best_family, best_value = best[0], best[2]
        best_params = dict(best[1])
    return TuneResult(
        direction=cast("Any", direction),
        trials_requested=inputs.trials,
        families=tuple(summaries),
        best_family=cast("Any", best_family),
        best_value=best_value,
        best_params=best_params,
        history=_history(fams),
        time_cut=cut,
        optimistic=True,
        wall_seconds=max(0.0, wall),
        warnings=tuple(warnings),
        trials_completed=total_completed,
        trials_failed=total_failed,
        stale_failed=stale,
        failure_types=failure_types,
    )
