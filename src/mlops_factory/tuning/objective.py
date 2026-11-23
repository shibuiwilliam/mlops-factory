"""The dev-only objective of a parameter search (N01, ADR-0069 section 3).

A trial's value is the evaluation contract's primary metric on the DEV validation split, recomputed by
the evaluator from the trial's STORED dev predictions and the project's own dev labels
(`devcompare.load_truth`: the trusted side). The caller supplies `evaluate(params)`, which runs the
trial (N02 trains; this task trains nothing) and returns where its dev predictions are
(`DevPrediction`: a store reference and its digest). It cannot return a number: a returned float, dict
or anything else is a self-reported value and is refused (`self_reported_value`). The result is a sealed
`ObjectiveResult` (`tuning.result`), the only thing `TuningStudy.tell` accepts.

The space handed in is re-validated against the experiment contract, TUNABLES and the data contract
(`space.revalidate`): a forged `SearchSpace` is refused at construction.

`DevOnlyObjective` refuses with `AcceptanceAccessError` any attempt to touch acceptance (holdout) data:

- params whose name or string value refers to acceptance data (`scope.ACCEPTANCE_WORDS`,
  `scope.path_category`) or carries a digest the caller lists as an acceptance digest;
- a prediction reference that is URL-like or percent-encoded (`://`, `%`, `//`, `..`, a drive or query
  character, an absolute path), passes through ANY symlink, resolves (realpath, before any read) to an
  acceptance path (any `scope.ACCEPTANCE_GLOBS` category) or outside the project's `.factory`, or whose
  digest is an acceptance digest;
- dev truth whose split digest is an acceptance digest, or that belongs to another case.
Predictions that do not cover exactly the dev rows (e.g. holdout predictions) are refused by the
evaluator's coverage check (`predictions_not_dev_rows`), so a path that merely looks innocent cannot
smuggle other rows in. Evidence below the contract's `min_samples`, or an undefined metric, gives no
value (`evidence_insufficient`): the trial is failed, never filled with a guess.

`run_next_trial` runs one ask -> objective -> tell step. The wall-time limit of a trial is enforced by the
caller's activity timeout (N02/J02); it only checks an optional monotonic `deadline` before and after the
evaluation. Whatever happens during the evaluation (even a `BaseException`), the trial is told
failed/cancelled with a reason code; it is never left running.

Reused: `loops.experiment.devcompare` (`DevTruth`, `load_scores`, `measure`) and `loops.experiment.scope`.
"""

from __future__ import annotations

import math
import os
import re
import time
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal

from mlops_factory.contracts.contracts import DataContract, EvaluationContract, ExperimentContractV2
from mlops_factory.contracts.experiment_diff import tuning_problems
from mlops_factory.contracts.manifests import Scalar
from mlops_factory.loops.experiment import devcompare, scope
from mlops_factory.loops.experiment.devcompare import DevDataError, DevTruth
from mlops_factory.paths import FactoryPaths
from mlops_factory.tuning.result import ObjectiveResult, _mint
from mlops_factory.tuning.space import SearchSpace, SpaceRefusal, revalidate
from mlops_factory.tuning.study import AskedTrial, StudyRefusal, TuningStudy

_URLISH = re.compile(r"[%:?#\\\x00-\x1f~]|//")


class AcceptanceAccessError(PermissionError):
    """An objective evaluation touched, or tried to touch, acceptance (holdout) data."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


class ObjectiveRefusal(ValueError):
    """The objective gives no value for this trial (the trial is failed, not scored)."""

    def __init__(self, code: str, detail: str) -> None:
        self.code = code
        self.detail = detail
        super().__init__(f"{code}: {detail}")


@dataclass(frozen=True)
class DevPrediction:
    """Where a trial's dev predictions are: a reference below `.factory` and its digest. Not a metric."""

    ref: str
    digest: str


EvaluateFn = Callable[[Mapping[str, Scalar]], DevPrediction]


def _refers_to_acceptance(text: str) -> bool:
    low = text.lower()
    return any(w in low for w in scope.ACCEPTANCE_WORDS) or scope.path_category(text) == "acceptance_data"


class DevOnlyObjective:
    def __init__(
        self,
        *,
        paths: FactoryPaths,
        experiment: ExperimentContractV2,
        evaluation: EvaluationContract,
        data: DataContract,
        truth: DevTruth,
        space: SearchSpace,
        evaluate: EvaluateFn,
        acceptance_digests: Collection[str] = (),
        seed: int = 0,
        label: str = "tuning-objective",
    ) -> None:
        self._paths = paths
        self._evaluation = evaluation
        self._truth = truth
        self._evaluate = evaluate
        self._acceptance = frozenset(acceptance_digests)
        self._seed = seed
        self._label = label
        if not (truth.case == evaluation.case == experiment.case == data.case):
            raise ObjectiveRefusal(
                "wrong_case",
                "the experiment and evaluation contracts, the data and the dev truth differ in case",
            )
        problems = tuning_problems(experiment, evaluation)
        if problems:
            raise ObjectiveRefusal("tuning_contract", "; ".join(problems))
        try:
            self._space = revalidate(space, experiment, data.forbidden_features)
        except SpaceRefusal as exc:
            raise ObjectiveRefusal(
                "forged_space", f"the space is not what the contract allows: {exc}"
            ) from None
        if truth.split_digest in self._acceptance:
            raise AcceptanceAccessError(
                "acceptance_data", "the truth the objective is given is an acceptance split"
            )

    @property
    def case(self) -> str:
        return self._evaluation.case

    @property
    def space_digest(self) -> str:
        return self._space.digest

    @property
    def metric(self) -> str:
        return self._evaluation.primary_metric.name

    @property
    def direction(self) -> Literal["maximize", "minimize"]:
        return self._evaluation.primary_metric.direction

    # -- guards

    def _guard_params(self, params: Mapping[str, Any]) -> None:
        for key, value in params.items():
            texts = [key]
            if isinstance(value, str):
                texts.append(value)
            elif isinstance(value, list | tuple):
                texts.extend(v for v in value if isinstance(v, str))
            for t in texts:
                if _refers_to_acceptance(t):
                    raise AcceptanceAccessError(
                        "acceptance_data", f"the param {key!r} refers to acceptance data"
                    )
                if t in self._acceptance:
                    raise AcceptanceAccessError(
                        "acceptance_digest", f"the param {key!r} carries an acceptance digest"
                    )
        problems = self._space.problems(params)
        if problems:
            raise ObjectiveRefusal(
                "params_outside_space", "; ".join(f"{r.code}: {r.detail}" for r in problems)
            )

    def _guard_ref(self, ref: str) -> None:
        """Refuse a reference that is not a plain project-relative path to a regular file below `.factory`,
        BEFORE anything is read: no URL or percent forms, no symlink on the way, and the resolved path (not
        the written one) is checked against the acceptance categories."""
        if not isinstance(ref, str) or not ref:
            raise ObjectiveRefusal("bad_ref", "the prediction reference is not a project-relative path")
        if _URLISH.search(ref):
            raise AcceptanceAccessError("bad_ref", "the prediction reference is URL-like or encoded")
        if _refers_to_acceptance(ref) or _refers_to_acceptance(f".factory/{ref}"):
            raise AcceptanceAccessError("acceptance_data", "the prediction reference is an acceptance path")
        p = PurePosixPath(ref)
        if p.is_absolute() or any(seg in ("", ".", "..") for seg in ref.split("/")):
            raise AcceptanceAccessError(
                "path_outside_store", "the prediction reference leaves the project store"
            )
        base = self._paths.factory
        cur = base
        for part in p.parts:
            cur = cur / part
            if os.path.lexists(cur) and cur.is_symlink():
                raise AcceptanceAccessError(
                    "symlink_in_ref", "the prediction reference passes through a symlink"
                )
        resolved = Path(os.path.realpath(base / ref))
        root = Path(os.path.realpath(base))
        try:
            rel = resolved.relative_to(root).as_posix()
        except ValueError:
            raise AcceptanceAccessError(
                "path_outside_store", "the prediction reference leaves the project store"
            ) from None
        if _refers_to_acceptance(rel) or _refers_to_acceptance(f".factory/{rel}"):
            raise AcceptanceAccessError("acceptance_data", "the prediction resolves to an acceptance path")

    def _guard_prediction(self, pred: Any) -> DevPrediction:
        if not isinstance(pred, DevPrediction):
            raise ObjectiveRefusal(
                "self_reported_value",
                "evaluate() must return a DevPrediction (a stored dev prediction); the value is recomputed",
            )
        self._guard_ref(pred.ref)
        if pred.digest in self._acceptance:
            raise AcceptanceAccessError("acceptance_digest", "the prediction digest is an acceptance digest")
        return pred

    # -- the value

    def __call__(self, params: Mapping[str, Scalar]) -> ObjectiveResult:
        self._guard_params(params)
        pred = self._guard_prediction(self._evaluate(dict(params)))
        try:
            scores = devcompare.load_scores(
                self._paths, {"ref": pred.ref, "digest": pred.digest}, self._truth
            )
        except (DevDataError, OSError, ValueError, KeyError) as exc:
            raise ObjectiveRefusal(
                "predictions_not_dev_rows",
                f"the stored predictions are not usable as dev predictions ({type(exc).__name__})",
            ) from None
        m = devcompare.measure(self._evaluation, self._truth, scores, seed=self._seed, label=self._label)
        value = m.get("value")
        if m["problems"] or value is None or not math.isfinite(value):
            codes = sorted({str(p).split(":", 1)[0] for p in m["problems"]})
            raise ObjectiveRefusal("evidence_insufficient", f"the dev metric has no usable value ({codes})")
        return _mint(
            case=self.case,
            metric=m["name"],
            direction=self.direction,
            value=float(value),
            ci_low=m["low"],
            ci_high=m["high"],
            rows=int(m["rows"]),
            prediction_digest=pred.digest,
            split_digest=self._truth.split_digest,
            space_digest=self._space.digest,
        )


def run_next_trial(
    study: TuningStudy,
    objective: DevOnlyObjective,
    *,
    deadline: float | None = None,
    used_elsewhere: int = 0,
) -> ObjectiveResult | None:
    """One ask -> objective -> tell step (the outstanding trial first, if a process died holding one).

    Returns the result, or None when the trial got no value (it is told failed with its reason code). An
    acceptance access fails the trial AND is raised: it is never retried quietly. `deadline` is a
    `time.monotonic()` instant: past it before or after the evaluation the trial fails with
    `deadline_exceeded` (the real wall-time limit is the caller's activity timeout). Whatever the
    evaluation raises, even a `BaseException`, the trial is told failed (cancelled for a
    `BaseException`) before the exception propagates. The study decides nothing about stopping."""
    if (objective.case, objective.space_digest) != (study.case, study.space.digest):
        raise ObjectiveRefusal("objective_mismatch", "the objective is for another case or search space")
    if objective.direction != study.direction or objective.metric != study.metric:
        raise ObjectiveRefusal("objective_mismatch", "the objective's metric or direction is not the study's")
    trial: AskedTrial = study.outstanding() or study.ask(used_elsewhere=used_elsewhere)
    if deadline is not None and time.monotonic() > deadline:
        study.fail(trial.number, "deadline_exceeded")
        return None
    try:
        result = objective(trial.params)
    except AcceptanceAccessError:
        study.fail(trial.number, "acceptance_access")
        raise
    except ObjectiveRefusal as exc:
        study.fail(trial.number, exc.code)
        return None
    except Exception:  # the trial's own failure: record it, then let the caller see it
        study.fail(trial.number, "evaluate_error")
        raise
    except BaseException:  # an interrupt or exit: the trial is not running any more
        study.cancel(trial.number, "interrupted")
        raise
    if deadline is not None and time.monotonic() > deadline:
        study.fail(trial.number, "deadline_exceeded")
        return None
    try:
        study.tell(trial.number, result)
    except StudyRefusal:
        study.fail(trial.number, "tell_refused")
        raise
    return result


__all__ = [
    "AcceptanceAccessError",
    "DevOnlyObjective",
    "DevPrediction",
    "ObjectiveRefusal",
    "ObjectiveResult",
    "run_next_trial",
]
