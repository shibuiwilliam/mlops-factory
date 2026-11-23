"""Budgeted, batched scoring of requests through a Predictor, and the control predictors (E01).

- The explainer explains the requests the *trusted side* built. `check_inputs` runs the candidate's
  `validate` only for its verdict (the same input checks as inference: `InvalidInput` propagates) and
  refuses a validate that returns a different number of records; its output is never used as data,
  so a candidate cannot reorder, drop or rewrite the rows that are explained (review of E01).
- `Evaluator` sends (copies of) the trusted requests to `Predictor.predict` in chunks of at most
  `info.max_batch`, requires exactly one mapping per request, and turns each output into a float with
  the case's `ScoreFn`. Every scored request is one *evaluation*.
- `CallBudget` is shared by the evaluators of one explanation (control predictors included). A call
  that would exceed `max_evaluations` raises `BudgetExceeded` *before* anything is sent: an
  explanation is refused, never silently cut short. Budgets above the fixed ceilings
  (`MAX_LOCAL_RECORDS`, `MAX_LOCAL_EVALUATIONS`, `MAX_REPORT_EVALUATIONS`) are refused outright.
- `ScrambledPredictor` (model-randomization control): the wrapped predictor's outputs with the score
  fields replaced by a deterministic pseudo-random function of the request, so the output no longer
  depends on the model. A faithful explainer's attributions for it must differ from the real ones.
- `ConstantPredictor` (dummy control): every request gets one fixed output, so no unit can matter and
  every attribution must be 0.

E02 additions (optional, the E01 behaviour is unchanged without them):
- `Anchor`: a score fixed by the output for the request itself (vision: the probability of the class
  predicted for the request; recommendation: the share of the request's recommended items that stay
  recommended). A game binds it from the output of its full coalition (`shapley.Game.bind`).
- `Scramble`: how the randomization control replaces a real output when a score is not a plain numeric
  field (recommendation: pseudo-random sentinel items, unrelated to the model).
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from mlops_factory.canonical import canonical_bytes
from mlops_factory.interfaces.predictor import InvalidInput, Predictor, PredictorInfo

ScoreFn = Callable[[Mapping[str, Any]], float]
Anchor = Callable[[Mapping[str, Any]], ScoreFn]
"""The score of one request's game, fixed by the output for the request itself."""
Scramble = Callable[[Mapping[str, Any], dict[str, Any], int], dict[str, Any]]
"""(request, real output, seed) -> the randomization control's output (deterministic per request)."""

# Hard ceilings: a budget asking for more is refused, whoever asks (CLI flags, online requests).
MAX_LOCAL_RECORDS = 64
MAX_LOCAL_EVALUATIONS = 16_384
MAX_REPORT_EVALUATIONS = 2_000_000


class ExplanationError(RuntimeError):
    """An explanation cannot be computed (bad inputs, missing data, predictor misbehaviour)."""


class BudgetExceeded(ExplanationError):
    """The explanation needs more predictor evaluations or records than allowed; nothing was truncated."""


class AxiomViolation(ExplanationError):
    """A Shapley attribution broke completeness or the dummy axiom: an implementation error."""


@dataclass(frozen=True)
class LocalBudget:
    """Limits of one local-explanation call."""

    max_records: int = 16
    max_evaluations: int = 2048
    """Per explained request."""

    def __post_init__(self) -> None:
        if self.max_records < 1 or self.max_evaluations < 1:
            raise ValueError("budget limits must be positive")
        if self.max_records > MAX_LOCAL_RECORDS or self.max_evaluations > MAX_LOCAL_EVALUATIONS:
            raise BudgetExceeded(
                f"a local budget of {self.max_records} records x {self.max_evaluations} evaluations is above "
                f"the ceiling of {MAX_LOCAL_RECORDS} x {MAX_LOCAL_EVALUATIONS}; refused"
            )


@dataclass(frozen=True)
class ReportBudget:
    """Limit of one global explanation report (every evaluation, controls included)."""

    max_evaluations: int = 1_000_000

    def __post_init__(self) -> None:
        if self.max_evaluations < 1:
            raise ValueError("budget limits must be positive")
        if self.max_evaluations > MAX_REPORT_EVALUATIONS:
            raise BudgetExceeded(
                f"a report budget of {self.max_evaluations} evaluations is above the ceiling of "
                f"{MAX_REPORT_EVALUATIONS}; refused"
            )


class CallBudget:
    """Evaluations and `predict` calls of one explanation, against a hard limit."""

    def __init__(self, max_evaluations: int, *, what: str = "explanation") -> None:
        if max_evaluations < 1:
            raise ValueError("max_evaluations must be positive")
        if max_evaluations > MAX_REPORT_EVALUATIONS:
            raise BudgetExceeded(
                f"{max_evaluations} evaluations is above the ceiling of {MAX_REPORT_EVALUATIONS}"
            )
        self.max_evaluations = max_evaluations
        self.what = what
        self.evaluations = 0
        self.batches = 0

    @property
    def remaining(self) -> int:
        return self.max_evaluations - self.evaluations

    def require(self, n: int, detail: str = "") -> None:
        """Refuse (before any call) when `n` more evaluations would exceed the limit."""
        if n > self.remaining:
            extra = f" ({detail})" if detail else ""
            raise BudgetExceeded(
                f"{self.what} needs {self.evaluations + n} predictor evaluations{extra}, more than the "
                f"budget of {self.max_evaluations}; refused (nothing is truncated)"
            )


def field_score(name: str) -> ScoreFn:
    """Score = a numeric output field (e.g. anomaly `anomaly_score`)."""

    def score(output: Mapping[str, Any]) -> float:
        value = output.get(name)
        if isinstance(value, bool) or not isinstance(value, int | float | np.integer | np.floating):
            raise ExplanationError(f"predictor output field {name!r} is not a number")
        v = float(value)
        if not math.isfinite(v):
            raise ExplanationError(f"predictor output field {name!r} is not finite")
        return v

    return score


def json_copy(value: Any) -> Any:
    """A deep copy of a request: dicts and lists are rebuilt recursively, `None`, str, int, float and
    bool are returned as they are (immutable), anything else (a tuple, a numpy value) goes through
    `copy.deepcopy`. Equal to `copy.deepcopy` for JSON values; replaces it in the Evaluator because it
    is several times faster on long histories (E02: forecast's 336 entries per request)."""
    if isinstance(value, dict):
        return {k: json_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_copy(v) for v in value]
    if value is None or isinstance(value, str | int | float | bool):
        return value
    return copy.deepcopy(value)


def max_batch_of(predictor: Predictor) -> int:
    mb = predictor.info.max_batch
    if isinstance(mb, bool) or not isinstance(mb, int) or mb < 1:
        raise ExplanationError(f"predictor max_batch must be a positive integer, got {mb!r}")
    return mb


def check_inputs(predictor: Predictor, records: Sequence[Mapping[str, Any]]) -> None:
    """Run the candidate's `validate` on the trusted records, in chunks of `max_batch`, for its verdict
    only: `InvalidInput` propagates (indexes relative to the whole input), and a validate that does not
    return one record per input is refused. The returned rows are discarded, never explained."""
    mb = max_batch_of(predictor)
    for start in range(0, len(records), mb):
        chunk = [json_copy(r) for r in records[start : start + mb]]
        try:
            got = predictor.validate(chunk)
        except InvalidInput as exc:
            if start == 0:
                raise
            shifted = [
                {**e, "index": e["index"] + start}
                if isinstance(e.get("index"), int) and e["index"] >= 0
                else e
                for e in exc.errors
            ]
            raise InvalidInput(shifted) from exc
        if not isinstance(got, Sequence) or len(got) != len(chunk):
            n = len(got) if isinstance(got, Sequence) else type(got).__name__
            raise ExplanationError(
                f"predictor validate returned {n} records for {len(chunk)} inputs; refused (the explainer "
                "explains exactly the records it was given)"
            )


class Evaluator:
    """Scores requests with one predictor; chunks of at most `max_batch`; counted against a budget."""

    def __init__(self, predictor: Predictor, score: ScoreFn, budget: CallBudget) -> None:
        self.predictor = predictor
        self.score = score
        self.budget = budget
        self.max_batch = max_batch_of(predictor)

    def outputs(self, requests: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        n = len(requests)
        self.budget.require(n)
        out: list[dict[str, Any]] = []
        for start in range(0, n, self.max_batch):
            # the predictor cannot edit ours
            chunk = [json_copy(r) for r in requests[start : start + self.max_batch]]
            got = self.predictor.predict(chunk)
            self.budget.batches += 1
            self.budget.evaluations += len(chunk)
            if not isinstance(got, Sequence) or len(got) != len(chunk):
                n_got = len(got) if isinstance(got, Sequence) else type(got).__name__
                raise ExplanationError(
                    f"predictor returned {n_got} outputs for {len(chunk)} requests; refused (one output per "
                    "request, in order, is required)"
                )
            if not all(isinstance(o, Mapping) for o in got):
                raise ExplanationError("predictor returned an output that is not an object")
            out.extend(dict(o) for o in got)
        return out

    def scores(self, requests: Sequence[Mapping[str, Any]]) -> np.ndarray:
        return np.array([self.score(o) for o in self.outputs(requests)], dtype=np.float64)


# ----------------------------------------------------------------------------- control predictors


def hash_uniform(seed: int, record: Mapping[str, Any]) -> float:
    """A deterministic value in [0, 1) from the seed and the record's canonical JSON."""
    h = hashlib.sha256(seed.to_bytes(8, "big", signed=False) + canonical_bytes(dict(record))).digest()
    return int.from_bytes(h[:8], "big") / 2.0**64


def _control_info(info: PredictorInfo, kind: str) -> PredictorInfo:
    return dataclasses.replace(info, model_id=f"{info.model_id}+{kind}-control")


class ScrambledPredictor:
    """Model-randomization control: real outputs, score fields replaced by a seeded hash of the request
    mapped to `[low, high]`. Deterministic per request, unrelated to the model."""

    def __init__(
        self,
        predictor: Predictor,
        fields: Sequence[str],
        *,
        seed: int,
        low: float,
        high: float,
        scramble: Scramble | None = None,
    ) -> None:
        if not fields:
            raise ValueError("name at least one output field to scramble")
        if not (math.isfinite(low) and math.isfinite(high)) or high < low:
            raise ValueError("scramble range must be finite with low <= high")
        self._inner = predictor
        self._fields = tuple(fields)
        self._seed = seed
        self._low = low
        self._span = (high - low) if high > low else 1.0
        self._scramble = scramble
        self._info = _control_info(predictor.info, "scrambled")

    @property
    def info(self) -> PredictorInfo:
        return self._info

    def validate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return self._inner.validate(records)

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        # the control's values come from a snapshot taken before the candidate sees anything, and the
        # candidate gets its own copies: a candidate that edits its inputs cannot steer the control
        snapshot = [json_copy(dict(r)) for r in records]
        outs = self._inner.predict([json_copy(dict(r)) for r in records])
        if len(outs) != len(records):
            raise ExplanationError(f"predictor returned {len(outs)} outputs for {len(records)} requests")
        scrambled = []
        for record, out in zip(snapshot, outs, strict=True):
            if self._scramble is not None:
                scrambled.append(self._scramble(record, dict(out), self._seed))
                continue
            new = dict(out)
            for j, f in enumerate(self._fields):
                new[f] = self._low + self._span * hash_uniform(self._seed + 7919 * j, record)
            scrambled.append(new)
        return scrambled

    def warmup(self) -> None:
        self._inner.warmup()


class ConstantPredictor:
    """Dummy control: one fixed output (e.g. the wrapped predictor's output for the reference request,
    scored by the caller through its budget) for every request the wrapped predictor accepts."""

    def __init__(self, predictor: Predictor, output: Mapping[str, Any]) -> None:
        self._inner = predictor
        self._output = dict(output)
        self._info = _control_info(predictor.info, "constant")

    @property
    def info(self) -> PredictorInfo:
        return self._info

    def validate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return self._inner.validate(records)

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        check_inputs(self._inner, records)  # the same input checks as the wrapped predictor
        return [dict(self._output) for _ in records]

    def warmup(self) -> None:
        return None
