"""Response models of one experiment loop's screen (Y34, ADR-0077, design 17 section 8.4). Read-only.

What a string in these responses can be: a word of a closed vocabulary (a `Literal`), a shaped identifier (a
loop id, a workflow id), the path of a tunable parameter and
one of its owner's choices, a metric name of the evaluator's registry, a model name of the six cases, or the
marker `text-sha256:<16 hex>` of what is not shown.

A hypothesis is free text written by an agent or a person and may hold values of the data, so NO sentence of
it is a field of any model here: `observation`, `change`, `mechanism`, `refute_if` and the proposer's note are
answered as the marker of their bytes and their length. Of the machine-readable part of a hypothesis, a value
is shown only inside the bounds its owner defines (`loops.experiment.scope.TUNABLES`): anything else is
`withheld`, with the reason and without the value. The detail of a refusal, the proposer's claim, an actor,
a process id, a log path and the proposed file paths are not fields of any model here either.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field

from ..schemas import ConsoleResponse
from . import vocab
from .evaluations_models import METRIC_NAMES
from .models import BareHeader, CaseName, Measure
from .wf_models import (
    Direction,
    Integrity,
    LoopItem,
    LoopStopState,
    MarkerRef,
    Optimism,
    ParamPath,
    ParamValue,
    SearchItem,
    SearchWithheld,
    TemporalRunRef,
    TrialReason,
    TrialStatus,
    WorkflowRef,
)

_MARK = r"text-sha256:[0-9a-f]{16}"
MAX_LOOP_ID = 96
LOOP_ID_PATTERN = r"exploop-[a-z0-9]+(?:-[a-z0-9]+){0,7}-[0-9]{1,4}"
# the model directory keys of each case (`cases.<case>.MODELS` and `BOOSTER_MODELS`); with the contract model
# ids (`vocab.CASE_MODELS`) these are the model names a loop may show. A test compares them with the cases.
CASE_MODEL_KEYS: dict[str, tuple[str, ...]] = {
    "anomaly_demo": ("baseline", "iforest"),
    "fraud_demo": ("baseline", "logreg", "hgb", "xgboost", "lightgbm"),
    "forecast_demo": ("baseline", "hgb", "xgboost", "lightgbm"),
    "recommendation_demo": ("baseline", "item-cosine", "svd-32"),
    "vision_demo": ("baseline", "cnn", "mobilenet"),
    "nlp_demo": ("tfidf", "minilm"),
}
MODEL_NAMES: tuple[str, ...] = tuple(
    sorted({*(k for keys in CASE_MODEL_KEYS.values() for k in keys), *vocab.ALL_MODELS})
)

LoopPageRef = Annotated[str, Field(pattern=rf"^{LOOP_ID_PATTERN}$", max_length=MAX_LOOP_ID)]
LoopModelName = Annotated[str, Field(pattern="^(?:" + "|".join((*MODEL_NAMES, _MARK)) + ")$")]
LoopMetricName = Annotated[str, Field(pattern="^(?:" + "|".join((*METRIC_NAMES, _MARK)) + ")$")]

# -- closed vocabularies (copied from their owners where they have one; a test compares them)
LoopProposer = Literal["deterministic", "claude", "optuna", "other"]
LoopAction = Literal["propose", "stop", "invalid", "other"]
# what the ledger records became of one proposal. `open`: a trial was admitted and no outcome is recorded;
# `not_checked`: nothing was recorded after the proposal; `unknown`: events that cannot be read may hold it
LoopProgress = Literal[
    "adopted",
    "kept",
    "failed",
    "refused",
    "range_admitted",
    "proposer_stop",
    "open",
    "not_checked",
    "unknown",
]
LoopVerdict = Literal["supported", "refuted", "inconclusive"]
LoopRefusalCode = Literal[
    # `loops.experiment.scope.check`
    "wrong_case",
    "unknown_model",
    "wrong_metric",
    "not_an_improvement",
    "evaluation_contract",
    "acceptance_data",
    "protected_path",
    "code_change",
    "no_change",
    "forbidden_change",
    "seed_not_in_contract",
    "not_tunable",
    "not_in_contract",
    "wrong_model",
    "tuning_not_enabled",
    "range_and_value",
    "out_of_range",
    "wrong_type",
    # `tuning.space`
    "human_owned",
    "not_selected",
    "empty_range",
    "bad_narrowing",
    "empty_space",
    "missing_param",
    "not_in_space",
    "forged_space",
    # the controller (`loops.experiment.controller`)
    "invalid_answer",
    "not_falsifiable",
    "already_tested",
    "other",
]
LoopOutcome = Literal["incumbent_kept", "candidate_frozen", "acceptance_cap", "test_hook_not_frozen", "other"]
LoopSentencePart = Literal["observation", "change", "mechanism", "refute_if", "proposer_note"]
# `invalid`: the proposal was read and holds there a value that a hypothesis may not hold
LoopSentenceState = Literal["marked", "not_recorded", "invalid", "unreadable"]
LoopWithheld = SearchWithheld  # the same reasons as in the search's card
# the facts that are stored with a value that cannot be read (present, and not what the owner writes)
LoopField = Literal[
    "case",
    "model_name",
    "proposer",
    "primary_metric",
    "metric_direction",
    "search_setting",
    "stop_reason",
    "outcome",
    "best_trial",
]
LoopIterationField = Literal[
    "proposer",
    "action",
    "refusal_codes",
    "verdict",
    "metric_name",
    "incumbent_trial",
    "failure_class",
    "range_point",
    "study_trial",
    "study_status",
    "workflow",
]
LoopHypothesisField = Literal[
    "model_name",
    "expected_metric",
    "expected_direction",
    "params",
    "ranges",
    "scope_paths",
    "min_effect",
]
LoopStartField = Literal["metric_name"]
LoopHypothesisState = Literal["read", "not_recorded", "invalid", "unreadable"]
LoopStartState = Literal["recorded", "not_recorded", "unreadable"]
LoopSearchState = Literal["not_a_search", "read", "incomplete", "unreadable", "unknown"]


class LoopSentence(ConsoleResponse):
    """A sentence of a hypothesis: never its words. `marked` gives the marker of its bytes and its length."""

    part: LoopSentencePart
    availability: LoopSentenceState
    text_digest: MarkerRef | None = None
    text_length: int | None = None


class LoopParamItem(ConsoleResponse):
    """A fixed value a hypothesis proposed. `setting` is null exactly when it is `withheld`."""

    path: ParamPath
    setting: ParamValue | None = None
    withheld: LoopWithheld | None = None


class LoopRangeItem(ConsoleResponse):
    """A search range a hypothesis proposed. A bound that was not given is null (the owner's bound applies);
    when `withheld` is set, nothing of the range is shown."""

    path: ParamPath
    low: int | float | None = None
    high: int | float | None = None
    choices: list[ParamValue] = []
    withheld: LoopWithheld | None = None
    choices_not_listed: int = 0


class LoopHypothesis(ConsoleResponse):
    """The machine-readable part of a stored hypothesis. `scope_paths` counts the files it named (they are
    never shown; the loop refuses every one). `invalid`: a part is not what a hypothesis may hold; it is not
    shown (`invalid_fields` names such parts here, a sentence says it itself). `unreadable`: the proposal's
    record cannot be read (`unreadable_fields`). `min_effect_withheld`: the predicted effect is a number
    beyond what the console shows."""

    availability: LoopHypothesisState
    unreadable_fields: list[LoopHypothesisField] = []
    invalid_fields: list[LoopHypothesisField] = []
    min_effect_withheld: bool = False
    model_name: LoopModelName | None = None
    expected_metric: LoopMetricName | None = None
    expected_direction: Literal["increase", "decrease"] | None = None
    min_effect: Measure
    params: list[LoopParamItem] = []
    params_not_listed: int = 0
    ranges: list[LoopRangeItem] = []
    ranges_not_listed: int = 0
    scope_paths: int | None = None


class LoopIteration(ConsoleResponse):
    """One proposal of the loop, in the order it was stored, and what the ledger records became of it. Every
    value is a value of the dev split: optimistic once the loop selected from it, never an acceptance result.
    `delta` is oriented by the loop (positive is better than the incumbent of that time). A null
    `claim_differs`, `range_points` or `range_closed` is not known (never false or 0)."""

    proposal: int
    integrity: Integrity = "ok"
    unreadable_fields: list[LoopIterationField] = []
    proposer: LoopProposer | None = None
    action: LoopAction | None = None
    progress: LoopProgress
    refusal_codes: list[LoopRefusalCode] = []
    claim_differs: bool | None = None  # null: an event that cannot be read may hold it
    hypothesis: LoopHypothesis | None = None
    sentences: list[LoopSentence] = []
    loop_trial: int | None = None
    attempt_count: Measure
    verdict: LoopVerdict | None = None
    failure_class: TrialReason | None = None
    metric_name: LoopMetricName | None = None
    dev_value: Measure
    dev_lower: Measure
    dev_upper: Measure
    incumbent_value: Measure
    delta: Measure
    delta_lower: Measure
    delta_upper: Measure
    threshold: Measure
    incumbent_trial: int | None = None
    range_proposal: int | None = None
    range_points: int | None = None
    range_closed: bool | None = None
    study_trial: int | None = None
    study_status: TrialStatus | None = None
    workflow_id: WorkflowRef | None = None
    # the Temporal run the trial's workflow link names (Y42); null when none is recorded or it is not a run id
    workflow_run_id: TemporalRunRef | None = None
    workflow_recorded: bool = False


class LoopStart(ConsoleResponse):
    """Trial 0: the dev measurement of the parameters the loop started from."""

    availability: LoopStartState
    unreadable_fields: list[LoopStartField] = []
    metric_name: LoopMetricName | None = None
    dev_value: Measure
    dev_lower: Measure
    dev_upper: Measure
    row_count: Measure


class LoopDetailResponse(BareHeader):
    """One experiment loop by its id. `summary` is its line of the loops list, read from the same events.
    `iterations` holds the newest proposals (`iterations_not_listed` older ones are left out).
    `events_truncated` says the loop has more events than were read: counts that depend on the rest are not
    measured. `unreadable_events` counts the events that cannot be read, wholly or in a part; the facts that
    are stored but cannot be read are named in `unreadable_fields` (here and in a proposal), so that they are
    never taken for "not recorded". `search` is the loop's parameter search as the Search screen shows it,
    with every value outside the owner's bounds listed as withheld (`withheld_values` counts them among the
    listed trials and ranges; `not_listed_values` the parameters and dimensions cut off by the list bounds);
    its state and stop reason are the loop's. It is null unless `search_state` is `read`."""

    loop_id: LoopPageRef
    integrity: Integrity = "ok"
    unreadable_fields: list[LoopField] = []
    summary: LoopItem
    case: CaseName | None = None
    model_name: LoopModelName | None = None
    proposer: LoopProposer | None = None
    primary_metric: LoopMetricName | None = None
    metric_direction: Direction | None = None
    stop_state: LoopStopState
    outcome: LoopOutcome | None = None
    best_trial: int | None = None
    time_refused: bool = False
    unreadable_events: Measure
    events_truncated: bool = False
    start: LoopStart
    iteration_count: Measure
    iterations: list[LoopIteration]
    iterations_not_listed: int = 0
    search_state: LoopSearchState
    search: SearchItem | None = None
    withheld_values: Measure
    not_listed_values: Measure
    optimism_notice: Optimism


__all__ = [
    "CASE_MODEL_KEYS",
    "LOOP_ID_PATTERN",
    "MAX_LOOP_ID",
    "MODEL_NAMES",
    "LoopDetailResponse",
    "LoopHypothesis",
    "LoopIteration",
    "LoopParamItem",
    "LoopRangeItem",
    "LoopSentence",
    "LoopStart",
]
