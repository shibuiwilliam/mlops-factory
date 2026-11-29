"""Response models of the Evaluations screens and of a candidate's recorded dev metrics (Y33, ADR-0077,
design 17 section 8.3). Read-only.

What a string in these responses can be: a word of a closed vocabulary (a `Literal`: the evaluator's three
verdict words, the reason codes of the gate and the report, the refusal codes of the intake, the isolation
modes, the interval methods, the states and problems of the stores), a shaped identifier (a digest, an intake
id, a permit id, an MLflow run id), the name of a metric of the evaluator's registry or of a slice of the case
contracts, a candidate's model id of the closed set, or the marker `text-sha256:<16 hex>` of what could not be
shown. The text of a report's reasons, a slice's values, the digest of the saved predictions, a request id,
the detail of a refusal, an approver and every input, label, row and prediction are not fields of any model
here.
The answers hold no more than the owner's development view (`evaluation.report.development_view`) shows of a
report, and the digests that identify its evidence.

The vocabularies are copied from their owners (`evaluation.metrics`, `evaluation.gate`, `evaluation.report`,
`evaluation.intake`, `evaluation.acceptance`, the case contracts); a test compares each with the owner.
"""

from __future__ import annotations

import datetime as dt
from typing import Annotated, Literal

from pydantic import Field

from ..schemas import ConsoleResponse
from . import vocab
from .models import (
    BareHeader,
    CaseName,
    Digest,
    DigestOrMarker,
    Header,
    Measure,
    Paged,
    PageQuery,
    Refusals,
    Scanned,
    SourceId,
)
from .tracking_models import MetricRecorded, MetricShown, TrackingProblem

_MARK = r"text-sha256:[0-9a-f]{16}"

# -- closed vocabularies (copied from their owners; a test compares them)
EvaluationVerdict = Literal["pass", "fail", "inconclusive"]
EvaluationIsolation = Literal["native_logical", "isolated_vm"]
EvaluationReasonCode = Literal[
    "threshold_pending",
    "class_missing",
    "min_samples",
    "evidence_missing",
    "metric_undefined",
    "ci_too_wide",
    "slice_too_small",
    "slice_undefined",
    "slice_inconclusive",
    "slice_regression",
    "improved",
    "regressed",
    "no_clear_difference",
    "floor_met",
    "below_floor",
    "floor_uncertain",
    "secondary_skipped",
    "note",
    "recomputed",
    "isolation",
    "holdout_reuse",
    "test_hook",
    "other",
]
EvaluationRefusalCode = Literal[
    "acceptance_data",
    "attempts_exhausted",
    "baseline_changed",
    "baseline_code_changed",
    "baseline_invalid",
    "baseline_unverified",
    "candidate_changed",
    "candidate_code_changed",
    "candidate_mismatch",
    "candidate_unverified",
    "case_not_supported",
    "conflict",
    "contract_changed",
    "contract_mismatch",
    "contract_unreadable",
    "coverage",
    "evaluator_bundle",
    "evaluator_changed",
    "frozen_config",
    "gate_error",
    "holdout_changed",
    "holdout_limit",
    "holdout_mismatch",
    "in_progress",
    "invalid_request_id",
    "lease_lost",
    "not_a_digest",
    "output_schema",
    "predictor_error",
    "predictor_load",
    "repin_denied",
    "report_unavailable",
    "request_limit",
    "request_mismatch",
    "request_state",
    "request_tainted",
    "other",
]
EvaluationIntakeState = Literal["admitted", "running", "completed", "refused", "other"]
# what stands behind a verified report: completed intake rows that all agree with it and no test hook
# (`ledger_backed`), no such rows (`not_backed`), or a recorded test hook (`test_hook`)
EvaluationProvenance = Literal["ledger_backed", "not_backed", "test_hook"]
EvaluationCiMethod = Literal["paired_bootstrap", "cluster_bootstrap", "block_bootstrap"]
EvaluationMetricRole = Literal["candidate", "baseline", "delta"]
# the metrics of the evaluator's registry
METRIC_NAMES: tuple[str, ...] = (
    "average_precision",
    "recall_at_alert_rate",
    "recall_at_daily_review_cap",
    "ham_false_positive_rate",
    "mae",
    "rmse",
    "macro_f1",
    "accuracy",
    "recall_at_10",
    "ndcg_at_10",
    "catalog_coverage",
)
# the slice names of the case contracts (the current files and their history)
SLICE_NAMES: tuple[str, ...] = (
    "class_0",
    "class_1",
    "class_2",
    "class_3",
    "class_4",
    "class_5",
    "class_6",
    "class_7",
    "class_8",
    "class_9",
    "cold_start",
    "daytime",
    "evening_peak",
    "high_amount",
    "known_customers",
    "late",
    "long",
    "medium",
    "morning_peak",
    "new_customers",
    "night",
    "short",
    "type_h",
    "type_l",
    "type_m",
    "weekend",
)

# -- the states of the stores and of one report
# why one report is not shown: what the file is, or what its bytes are (`missing`: named by the ledger only)
EvaluationReportProblem = Literal[
    "symlink_in_path",
    "not_a_file",
    "too_large",
    "unreadable",
    "schema_mismatch",
    "digest_mismatch",
    "missing",
]
EvaluationStoreState = Literal["present", "missing", "refused", "unreadable"]
EvaluationStoreProblem = Literal["symlink_in_path", "not_a_directory", "not_a_file", "unreadable"]
EvaluationCandidateState = Literal["verified", "digest_mismatch", "unreadable", "not_found", "not_read"]
# whether every intake row that names this report is completed and records what the report says
EvaluationLedgerMatch = Literal["matches", "differs", "not_named", "unavailable"]
EvaluationContractState = Literal["found", "not_found", "unreadable"]
EvaluationIntakeField = Literal[
    "intake_id",
    "candidate",
    "case",
    "intake_state",
    "verdict",
    "refusal",
    "report",
    "baseline",
    "evaluator",
    "evaluation_contract",
    "holdout_seq",
    "request_seq",
    "attempts",
    "admitted_at",
    "updated_at",
]

# -- scalar types
EvaluationMetricName = Annotated[str, Field(pattern="^(?:" + "|".join((*METRIC_NAMES, _MARK)) + ")$")]
EvaluationSliceName = Annotated[str, Field(pattern="^(?:" + "|".join((*SLICE_NAMES, _MARK)) + ")$")]
EvaluationModelName = Annotated[
    str, Field(pattern="^(?:" + "|".join((*sorted(vocab.ALL_MODELS, key=len, reverse=True), _MARK)) + ")$")
]
IntakeIdShown = Annotated[str, Field(pattern=rf"^(?:eval-[0-9a-f]{{16}}|{_MARK})$")]
PermitIdShown = Annotated[str, Field(pattern=rf"^(?:permit-[0-9a-f]{{16}}|{_MARK})$")]
EvaluationRunRef = Annotated[str, Field(pattern=r"^[0-9a-f]{32}$")]
SourceIdList = Annotated[list[SourceId], Field(min_length=1, max_length=16)]


# ----------------------------------------------------------------------------- the reports


class EvaluationMetricItem(ConsoleResponse):
    """One recorded metric of a report. Whether it can be said to be the evaluator's computation on the
    acceptance split is the report's `provenance`. `delta` is the candidate minus the baseline, oriented so
    that positive means better. A value or bound the report does not hold is `not_measured`, never 0.
    `primary` is null when the evaluation contract of the report is not found here (then the primary metric
    is not known)."""

    metric_name: EvaluationMetricName
    metric_role: EvaluationMetricRole
    primary: bool | None = None
    estimate: Measure
    lower_bound: Measure
    upper_bound: Measure
    sample_count: int | None = None


class EvaluationReportItem(ConsoleResponse):
    """One report of the store, verified as its owner verifies it (the canonical digest of its content equals
    its name). That check is about the content only: it does not say who made the file (`provenance` says
    whether the ledger backs it). `reason_codes` holds each code once, in the order of its first occurrence,
    as the owner's development view does. A refused report shows its digest and why, and nothing else of
    it."""

    report: Digest
    integrity: Literal["verified", "refused"]
    problem: EvaluationReportProblem | None = None
    candidate: Digest | None = None
    candidate_state: EvaluationCandidateState | None = None
    case: CaseName | None = None
    model_id: EvaluationModelName | None = None
    baseline: Digest | None = None
    verdict: EvaluationVerdict | None = None
    reason_codes: list[EvaluationReasonCode] | None = None
    isolation: EvaluationIsolation | None = None
    contract_state: EvaluationContractState | None = None
    primary_metric: EvaluationMetricName | None = None
    primary_value: EvaluationMetricItem | None = None
    created_at: dt.datetime | None = None
    ledger_match: EvaluationLedgerMatch | None = None
    provenance: EvaluationProvenance | None = None
    source_ids: SourceIdList


class EvaluationReportsResponse(Header, Paged, Refusals, Scanned):
    """The evaluation reports of `.factory/reports/evaluation/reports` (newest first). `total` is the number
    of report files (of the Project, when one is selected); one that cannot be read is a refused item and
    never hides the others. `items` is null when the store cannot be listed (`store` says why). Only the
    newest files are read: `not_listed` is how many are not (null when the store cannot be listed), and
    `beyond_window` says that this page starts after the last report that can be listed while files were not
    read (its empty list does not say that no report exists)."""

    store: EvaluationStoreState
    problem: EvaluationStoreProblem | None = None
    items: list[EvaluationReportItem] | None
    not_listed: int | None = None
    beyond_window: bool = False


class EvaluationsQuery(PageQuery):
    """A page, with the `project` and `model` filter; nothing else."""


# ----------------------------------------------------------------------------- the intake ledger


class EvaluationIntakeItem(ConsoleResponse):
    """One admitted acceptance evaluation of the ledger (`evaluation_intake`), as recorded: its state, the
    verdict or the refusal code, and the digests. A field that cannot be read (too long, not text, an unknown
    word or shape) is null and named in `refused_fields`; a field with nothing recorded is null and not named.
    The request id, the refusal's detail and the inputs are not read."""

    intake_id: IntakeIdShown | None = None
    candidate: DigestOrMarker | None = None
    case: CaseName | None = None
    intake_state: EvaluationIntakeState | None = None
    verdict: EvaluationVerdict | None = None
    refusal: EvaluationRefusalCode | None = None
    report: DigestOrMarker | None = None
    baseline: DigestOrMarker | None = None
    evaluator: DigestOrMarker | None = None
    evaluation_contract: DigestOrMarker | None = None
    holdout_seq: int | None = None
    request_seq: int | None = None
    attempts: int | None = None
    admitted_at: dt.datetime | None = None
    updated_at: dt.datetime | None = None
    refused_fields: list[EvaluationIntakeField]
    source_ids: SourceIdList


class EvaluationIntakesResponse(Header, Paged, Refusals):
    """The acceptance intake rows of the control ledger (newest admission first), also the refused ones that
    have no report. `items` is null when the ledger cannot be read (`store` says why). A row with a field that
    cannot be read is counted in `refused`."""

    store: EvaluationStoreState
    problem: EvaluationStoreProblem | None = None
    items: list[EvaluationIntakeItem] | None


# ----------------------------------------------------------------------------- one report


class EvaluationContractRef(ConsoleResponse):
    """The evaluation contract a report names by its digest, when a contract file of the project (current or
    history) has that digest: its version, interval method and primary metric. The thresholds are not
    shown."""

    contract_digest: Digest
    contract_state: EvaluationContractState
    contract_version: int | None = None
    ci_method: EvaluationCiMethod | None = None
    primary_metric: EvaluationMetricName | None = None


class EvaluationSliceItem(ConsoleResponse):
    """A slice's recorded verdict. Its values are not shown (the owner's development view shows none)."""

    slice_name: EvaluationSliceName
    verdict: EvaluationVerdict


class EvaluationPermitRef(ConsoleResponse):
    """A release permit of the ledger that names this report. Shown, never issued or revoked here. A value
    that cannot be read is null and named in `refused_fields`."""

    permit_id: PermitIdShown
    case: CaseName | None = None
    candidate: DigestOrMarker | None = None
    issued_at: dt.datetime | None = None
    refused_fields: list[Literal["case", "candidate", "issued_at"]]


class EvaluationReportResponse(BareHeader):
    """One evaluation report by its digest. Addressed by id: no `scope`. For a refused report the report's own
    parts are null; the intake rows and permits that name the digest are listed when the ledger can be read
    (null: nothing is known)."""

    item: EvaluationReportItem
    contract: EvaluationContractRef | None = None
    evaluator: Digest | None = None
    data_manifest_digest: Digest | None = None
    metrics: list[EvaluationMetricItem] | None = None
    metrics_more: bool = False
    slices: list[EvaluationSliceItem] | None = None
    slices_more: bool = False
    intakes: list[EvaluationIntakeItem] | None
    intakes_more: bool
    permits: list[EvaluationPermitRef] | None
    permits_more: bool


# ----------------------------------------------------------------------------- a candidate's dev metrics

DevMetricsState = Literal[
    "recorded",
    "none_recorded",
    "candidate_not_verified",
    "no_run_recorded",
    "run_id_unusable",
    "store_missing",
    "store_refused",
    "store_unreadable",
    "run_not_found",
]


class CandidateDevMetricItem(ConsoleResponse):
    """One dev (or valid) metric of the candidate's tracking run, at its latest recorded value. Always
    optimistic: not an acceptance value."""

    metric_name: MetricShown
    optimistic: Literal[True] = True
    recorded: MetricRecorded
    reading: Measure


class CandidateDevMetricsResponse(BareHeader):
    """The dev metrics recorded in the tracking store for the MLflow run a verified candidate document names.
    The store is not bound by the candidate's digest. `items` is null unless the run could be read
    (`dev_state` says why); an empty list (`none_recorded`) means the run holds no dev metric of a known
    name."""

    candidate: Digest
    dev_state: DevMetricsState
    problem: TrackingProblem | None = None
    run_id: EvaluationRunRef | None = None
    run_deleted: bool | None = None
    items: list[CandidateDevMetricItem] | None
    items_more: bool
    hidden_metrics: Measure


__all__ = [
    "METRIC_NAMES",
    "SLICE_NAMES",
    "CandidateDevMetricItem",
    "CandidateDevMetricsResponse",
    "DevMetricsState",
    "EvaluationCiMethod",
    "EvaluationContractRef",
    "EvaluationIntakeField",
    "EvaluationIntakeItem",
    "EvaluationIntakeState",
    "EvaluationIntakesResponse",
    "EvaluationIsolation",
    "EvaluationMetricItem",
    "EvaluationMetricRole",
    "EvaluationPermitRef",
    "EvaluationProvenance",
    "EvaluationReasonCode",
    "EvaluationRefusalCode",
    "EvaluationReportItem",
    "EvaluationReportProblem",
    "EvaluationReportResponse",
    "EvaluationReportsResponse",
    "EvaluationSliceItem",
    "EvaluationVerdict",
    "EvaluationsQuery",
]
