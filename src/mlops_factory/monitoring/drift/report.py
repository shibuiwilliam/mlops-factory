"""`DriftReport`: an immutable, aggregate-only record of one drift check (O02).

Reference direction (no circular digest): MonitoringConfig, Baseline, the window's sources
(PredictionEvent export files or the batch input/output/manifest), the candidate and the release
<- DriftReport. The report stores none of its own digest.

Six signals are kept apart, each with its own verdict:

| signal | verdicts | compares |
|---|---|---|
| quality | ok, failed, inconclusive | schema, invalid values, missing, unknown categories, ranges, rejects |
| input | no_drift, drift, inconclusive | input fields: baseline vs window |
| prediction | no_drift, drift, inconclusive | output fields |
| label_prior | no_drift, drift, inconclusive | matured labels |
| concept | no_drift, drift, inconclusive | primary metric on the mature cohort vs the reference |
| operational | ok, failed, inconclusive | error rate, p95 latency (online records) |

A quality failure can never be a `drift` verdict (X13): the quality signal has no such verdict; a field
that fails a quality check, or whose quality cannot be decided, is excluded from the drift tests of that
window (`inconclusive`); and when quality fails, the prediction, label-prior and concept signals of that
window are `inconclusive` (the outputs and labels may reflect the broken inputs) and the report's
verdict is `quality_failure`, never `drift`.
`effect` is always `diagnostic_only`: a report never retrains, promotes or rolls back anything.

Reports hold aggregates only: statistics, counts, field keys from the config and digests. No row,
identifier, text, image, category value seen in the window or label is part of a report
(`assert_aggregate_only`). Stored content-addressed under `.factory/reports/drift/<hex>.json`
(write-once, read-only, `sha256(file) == name`).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, model_validator

from mlops_factory.canonical import canonical_bytes, digest_bytes, digest_file, is_digest, loads_strict
from mlops_factory.contracts.base import (
    Digest,
    FactoryModel,
    Identifier,
    NonEmptyStr,
    NonNegInt,
    PosInt,
    RecordCaseId,
    RelPath,
    UtcDateTime,
)
from mlops_factory.lineage.docs import doc_bytes, write_once
from mlops_factory.paths import FactoryPaths

REPORT_SCHEMA = "factory.drift/v1"
SignalKind = Literal["quality", "input", "prediction", "label_prior", "concept", "operational"]
SIGNAL_KINDS: tuple[SignalKind, ...] = (
    "quality",
    "input",
    "prediction",
    "label_prior",
    "concept",
    "operational",
)
DRIFT_KINDS = ("input", "prediction", "label_prior", "concept")
HEALTH_KINDS = ("quality", "operational")
DriftVerdict = Literal["no_drift", "drift", "inconclusive"]
ReportVerdict = Literal["no_drift", "drift", "inconclusive", "quality_failure"]
Verdict = Literal["no_drift", "drift", "inconclusive", "ok", "failed"]
Statistic = Literal[
    "psi",
    "ks",
    "js",
    "chi2",
    "present",
    "invalid_rate",
    "missing_rate",
    "missing_rate_increase",
    "unknown_rate",
    "out_of_range_rate",
    "rejected_rate",
    "error_rate",
    "latency_p50_ms",
    "latency_p95_ms",
    "failed_row_rate",
    "metric",
    "metric_delta",
    "rows",
]
Diagnosis = Literal[
    "continue_monitoring",
    "calibrate_thresholds",
    "quarantine_inputs",
    "review_input_drift",
    "review_prediction_drift",
    "review_label_prior",
    "confirm_with_mature_labels",
    "wait_for_labels",
    "propose_improvement_case",
    "investigate_operations",
    "collect_more_records",
]


class StatValue(FactoryModel):
    name: Statistic
    value: float | None
    p_value: float | None = None
    p_adjusted: float | None = None
    threshold: float | None = None
    """The decided/calibrated threshold the value was compared with; None while unknown."""


class FieldResult(FactoryModel):
    field: Identifier
    kind: Literal["numeric", "categorical", "text", "image", "items", "label", "metric", "service"]
    verdict: Verdict
    n_reference: NonNegInt | None = None
    n_current: NonNegInt
    stats: list[StatValue] = []
    reason: NonEmptyStr | None = None


class SignalResult(FactoryModel):
    kind: SignalKind
    verdict: Verdict
    n_current: NonNegInt
    fields: list[FieldResult] = []
    multiplicity: Literal["holm", "bonferroni", "benjamini_hochberg"] | None = None
    reasons: Annotated[list[NonEmptyStr], Field(min_length=1)]

    @model_validator(mode="after")
    def _vocabulary(self) -> SignalResult:
        allowed = (
            ("ok", "failed", "inconclusive")
            if self.kind in HEALTH_KINDS
            else ("no_drift", "drift", "inconclusive")
        )
        if self.verdict not in allowed:
            raise ValueError(f"a {self.kind} signal cannot have the verdict {self.verdict!r}")
        for f in self.fields:
            if f.verdict not in allowed:
                raise ValueError(f"a {self.kind} field cannot have the verdict {f.verdict!r}")
        return self


class WindowSourceRef(FactoryModel):
    kind: Literal[
        "prediction_events", "batch_input", "batch_output", "batch_manifest", "batch_failed_rows", "frame"
    ]
    digest: Digest
    path: RelPath | None = None
    """Project-relative path of the source file; None = no file to re-check (an in-memory frame)."""


class WindowRef(FactoryModel):
    source: Literal["online", "batch", "frame"]
    digest: Digest
    rows: NonNegInt
    start: UtcDateTime | None = None
    end: UtcDateTime | None = None
    split: Literal["train", "dev", "replay", "serving"]
    refs: list[WindowSourceRef] = []


class LabelRef(FactoryModel):
    digest: Digest
    window: Digest
    """The window the cohort was built for (always this report's window)."""
    mature: NonNegInt
    immature: NonNegInt
    unmatched: NonNegInt = 0
    as_of: UtcDateTime | None = None


class DriftReport(FactoryModel):
    schema_version: Literal["factory.drift/v1"]
    case: RecordCaseId
    candidate: Digest | None
    release_id: Identifier | None
    monitoring_config: Digest
    config_version: PosInt
    config_status: Literal["default", "calibrated", "decided"]
    baseline: Digest
    baseline_split: Literal["train", "dev", "train+dev", "replay"]
    baseline_mode: Literal["global", "seasonal"]
    window: WindowRef
    labels: LabelRef | None = None
    signals: Annotated[list[SignalResult], Field(min_length=6, max_length=6)]
    verdict: ReportVerdict
    """quality_failure when quality failed; else drift if any drift signal says drift; no_drift only if
    all four say no_drift; else inconclusive."""
    quality: Literal["ok", "failed", "inconclusive"]
    diagnoses: Annotated[list[Diagnosis], Field(min_length=1)]
    effect: Literal["diagnostic_only"] = "diagnostic_only"
    simulated: bool = False
    created_at: UtcDateTime

    @model_validator(mode="after")
    def _signals(self) -> DriftReport:
        kinds = [s.kind for s in self.signals]
        if kinds != list(SIGNAL_KINDS):
            raise ValueError(f"a report carries the six signals in order {SIGNAL_KINDS}, got {kinds}")
        if self.quality != self.signals[0].verdict:
            raise ValueError("the report's quality must be the quality signal's verdict")
        if (self.quality == "failed") != (self.verdict == "quality_failure"):
            raise ValueError("a failed quality signal makes the verdict quality_failure, and only then")
        if self.labels is not None and self.labels.window != self.window.digest:
            raise ValueError("the label cohort belongs to another window")
        return self

    def signal(self, kind: SignalKind) -> SignalResult:
        return next(s for s in self.signals if s.kind == kind)


# ---------------------------------------------------------------- aggregate-only guard

_SAFE_STRING = re.compile(r"^[A-Za-z0-9_.:\-+/ =<>()%,;'\[\]]*$")
_FREE_TEXT_KEYS = {"reasons", "reason"}


def assert_aggregate_only(report: DriftReport) -> None:
    """Refuse a report that could carry raw content: every string is a digest, an enum, a field key
    from the config, a timestamp, a relative path of a source file, or a generated reason made of
    those (ASCII, no free text from the data). Category values and identifiers from the window are
    never used to build any of them."""
    data = loads_strict(canonical_bytes(report).decode("utf-8"))

    def walk(value: Any, key: str) -> None:
        if isinstance(value, dict):
            for k, v in value.items():
                walk(v, k)
        elif isinstance(value, list):
            for v in value:
                walk(v, key)
        elif isinstance(value, str):
            if is_digest(value):
                return
            if len(value) > 400 or not _SAFE_STRING.fullmatch(value):
                raise ValueError(f"report field {key!r} holds a string that is not an aggregate")

    walk(data, "$")


# ---------------------------------------------------------------- storage


def reports_dir(paths: FactoryPaths) -> Path:
    return paths.reports / "drift"


def store_report(paths: FactoryPaths, report: DriftReport) -> tuple[str, Path]:
    """Write the report once, content-addressed; the same report stored again is the same file."""
    assert_aggregate_only(report)
    digest = report.content_digest()
    path = reports_dir(paths) / f"{digest.removeprefix('sha256:')}.json"
    write_once(path, doc_bytes(report))
    return digest, path


class ReportError(ValueError):
    pass


def load_report(paths: FactoryPaths, digest: str) -> DriftReport:
    path = reports_dir(paths) / f"{digest.removeprefix('sha256:')}.json"
    if not path.is_file():
        raise ReportError(f"drift report {digest} is not stored")
    data = path.read_bytes()
    if digest_bytes(data) != digest:
        raise ReportError(f"{path.name}: content does not match its digest")
    report = DriftReport.model_validate(loads_strict(data.decode("utf-8")))
    if report.content_digest() != digest:
        raise ReportError(f"{path.name}: parsed report has another digest")
    return report


def verify_sources(paths: FactoryPaths, report: DriftReport) -> list[str]:
    """Problems with the sources a report names: missing or changed files, and sources that cannot be
    re-checked at all (an in-memory frame, no recorded source). Empty only when every source is a file
    that still has its recorded digest."""
    problems: list[str] = []
    if not report.window.refs:
        problems.append("unverifiable source: the report records no source of its window")
    for ref in report.window.refs:
        if ref.path is None:
            problems.append(f"unverifiable source: {ref.kind} {ref.digest} has no file to re-check")
            continue
        p = paths.root / ref.path
        if not p.is_file():
            problems.append(f"{ref.kind} {ref.path}: missing")
        elif digest_file(p) != ref.digest:
            problems.append(f"{ref.kind} {ref.path}: changed since the report")
    return problems
