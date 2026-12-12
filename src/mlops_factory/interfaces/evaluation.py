"""Evaluation interface shared by the case adapters (U01–U06) and the evaluation library (G01/G02).

Fixed by the orchestrator before U01 and G01 were developed in parallel (ADR-0014).

Prediction files (dev: `.factory/work/<case>/predictions/<model>/dev.parquet`, one directory per
trained model such as `baseline` and `iforest`; acceptance: produced by the G02 evaluator) are
Parquet tables keyed by `row_id` (str). Labels are never stored next to the predictions: the
evaluator joins them from the split/operator area. Column conventions:

| task kind | columns |
|---|---|
| binary score (anomaly, fraud, nlp) | `score` (float, larger = more likely positive) |
| regression (forecast) | `prediction` (float) |
| multiclass (vision) | `label` (int) and optional `score_<k>` (float) |
| ranking (recommendation) | `items` (list[str], best first) |
"""

from __future__ import annotations

import os
import threading
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Protocol

import numpy as np

from mlops_factory.canonical import canonical_bytes, is_digest, loads_strict
from mlops_factory.caseids import CaseTable
from mlops_factory.contracts.manifests import EvaluationReport
from mlops_factory.paths import FactoryPaths

Verdict = Literal["pass", "fail", "inconclusive"]
TaskKind = Literal["binary", "regression", "multiclass", "ranking"]

PREDICTION_COLUMNS: dict[TaskKind, tuple[str, ...]] = {
    "binary": ("row_id", "score"),
    "regression": ("row_id", "prediction"),
    "multiclass": ("row_id", "label"),
    "ranking": ("row_id", "items"),
}
_CASE_KIND_ROWS: dict[str, TaskKind] = {
    "anomaly_demo": "binary",
    "fraud_demo": "binary",
    "nlp_demo": "binary",
    "forecast_demo": "regression",
    "vision_demo": "multiclass",
    "recommendation_demo": "ranking",
}
# the other name of a built-in case answers too (V16, `caseids.CaseTable`)
CASE_KIND: dict[str, TaskKind] = CaseTable(_CASE_KIND_ROWS)


class MetricFn(Protocol):
    """`y_true`, `y_pred` aligned by row. Returns None when the metric is undefined for the data
    (e.g. a single class for average precision): undefined is never reported as 0."""

    def __call__(self, y_true: np.ndarray, y_pred: np.ndarray, /, **params: float) -> float | None: ...


@dataclass(frozen=True)
class Estimate:
    value: float | None
    ci_low: float | None = None
    ci_high: float | None = None
    n: int = 0
    n_positive: int | None = None
    n_negative: int | None = None
    method: str = "point"


@dataclass(frozen=True)
class Comparison:
    """`delta` is oriented so that positive means *better* for the metric's direction."""

    metric: str
    direction: Literal["maximize", "minimize"]
    candidate: Estimate
    baseline: Estimate
    delta: Estimate


@dataclass(frozen=True)
class GateResult:
    verdict: Verdict
    reasons: tuple[str, ...]
    comparisons: tuple[Comparison, ...] = ()
    slices: dict[str, Verdict] = field(default_factory=dict)


# ------------------------------------------------------------------ evaluation report store
# Fixed by the orchestrator before G02 (writer) and G03 (reader) were developed in parallel.
# A report is stored once, content-addressed: `.factory/reports/evaluation/reports/<hex>.json`
# holds the canonical JSON of the `EvaluationReport` whose `content_digest()` is `sha256:<hex>`.
# Loading re-checks the digest, so a changed file is refused rather than trusted.


class ReportStoreError(RuntimeError):
    """A report is missing, unreadable, or its content no longer matches its digest."""


def report_path(paths: FactoryPaths, digest: str) -> Path:
    if not is_digest(digest):
        raise ReportStoreError(f"not a digest: {digest!r}")
    return paths.reports / "evaluation" / "reports" / f"{digest.removeprefix('sha256:')}.json"


def save_report(paths: FactoryPaths, report: EvaluationReport) -> str:
    """Write the report (idempotent: the same content yields the same file) and return its digest."""
    digest = report.content_digest()
    dest = report_path(paths, digest)
    data = canonical_bytes(report.model_dump(mode="python", by_alias=True))
    if dest.exists():
        if dest.read_bytes() != data:
            raise ReportStoreError(f"{dest.name} exists with different content")
        return digest
    dest.parent.mkdir(parents=True, exist_ok=True)
    # unique per call (two threads of one process must not share a temp file; review of G02)
    tmp = dest.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex}")
    try:
        tmp.write_bytes(data)
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)
    return digest


def load_report(paths: FactoryPaths, digest: str) -> EvaluationReport:
    try:
        raw = report_path(paths, digest).read_text()
        report = EvaluationReport.model_validate(loads_strict(raw))
    except (OSError, ValueError) as exc:
        raise ReportStoreError(f"evaluation report {digest} cannot be loaded: {exc}") from exc
    if report.content_digest() != digest:
        raise ReportStoreError(f"evaluation report {digest} does not match its content")
    return report
