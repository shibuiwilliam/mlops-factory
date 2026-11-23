"""EvaluationReport construction and the development-loop view (G02, ADR-0024).

`build_report` turns a gate result on recomputed acceptance predictions into the
`EvaluationReport` document (manifests.py): the verdict and reasons of the gate, plus reasons that
state how the evidence was produced and where it stops:

- `evidence_missing:` a metric of the evaluation contract (primary or secondary) has no computed
  value; a `pass` is then demoted to `inconclusive` (missing evidence never passes);
- `recomputed:` the metrics come from the evaluator's own run of the frozen candidate on the
  acceptance inputs and the stored predictions; values a candidate reports about itself are not
  evidence;
- `isolation:` the mode (`native_logical`: same OS user and process, labels withheld by the
  evaluator's code only; `isolated_vm`: not available yet);
- `holdout_reuse:` how many candidate evaluations this holdout has served (k of at most 10) and the
  limit of a public holdout under repeated fitting.

`development_view` is what the development loop may see: the verdict, reason *codes* and aggregate
metric values with their CIs. It carries no reason text, no slice values, no predictions digest,
no row ids, no labels and no per-row results.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

from mlops_factory.contracts.contracts import EvaluationContract
from mlops_factory.contracts.manifests import EvaluationReport, MetricResult, SliceResult
from mlops_factory.interfaces.evaluation import Estimate, GateResult, Verdict

SCHEMA_VERSION = "factory.evaluation/v1"
DEV_VIEW_SCHEMA = "factory.evaluation.dev-view/v1"
Isolation = Literal["native_logical", "isolated_vm"]
ISOLATION_NOTES: dict[str, str] = {
    "native_logical": (
        "isolation: native_logical: the candidate ran inside the evaluator process as the same OS user; "
        "labels were withheld by the evaluator's code (inputs only, labels read after scoring), not by "
        "OS permissions, so a hostile candidate on this host is not contained (docs/design/10-security.md)"
    ),
    "isolated_vm": (
        "isolation: isolated_vm: the candidate ran in a restricted VM without labels, network or host home"
    ),
}


@dataclass(frozen=True)
class HoldoutUse:
    holdout: str  # holdout identity (its rows)
    seq: int  # this evaluation's ordinal on the holdout
    limit: int
    public: bool = True


def reason_code(reason: str) -> str:
    head, sep, _rest = reason.partition(":")
    return head.strip() if sep and head.strip() and " " not in head.strip() else "other"


def reason_codes(reasons: Sequence[str]) -> list[str]:
    seen: list[str] = []
    for r in reasons:
        code = reason_code(r)
        if code not in seen:
            seen.append(code)
    return seen


def _result(name: str, est: Estimate) -> MetricResult:
    return MetricResult(name=name, value=est.value, ci_low=est.ci_low, ci_high=est.ci_high, n=est.n)


def metric_results(gate: GateResult, *, update: bool) -> list[MetricResult]:
    """Candidate estimates (name = metric), and for an update the baseline and the oriented delta."""
    out: list[MetricResult] = []
    for c in gate.comparisons:
        out.append(_result(c.metric, c.candidate))
        if update:
            out.append(_result(f"{c.metric}.baseline", c.baseline))
            out.append(_result(f"{c.metric}.delta", c.delta))
    return out


def missing_metrics(contract: EvaluationContract, metrics: Sequence[MetricResult]) -> list[str]:
    have = {m.name for m in metrics if m.value is not None}
    wanted = [contract.primary_metric.name, *(m.name for m in contract.secondary_metrics)]
    return [name for name in wanted if name not in have]


def build_report(
    *,
    contract: EvaluationContract,
    contract_digest: str,
    gate: GateResult,
    candidate: str,
    baseline: str | None,
    evaluator: str,
    data_manifest: str,
    predictions: str,
    rows: int,
    slices: Sequence[SliceResult] = (),
    isolation: Isolation = "native_logical",
    holdout: HoldoutUse,
    created_at: datetime,
    notes: Sequence[str] = (),
) -> EvaluationReport:
    metrics = metric_results(gate, update=baseline is not None)
    verdict: Verdict = gate.verdict
    reasons: list[str] = []
    missing = missing_metrics(contract, metrics)
    for name in missing:
        reasons.append(
            f"evidence_missing: metric {name} of the evaluation contract has no computed value; "
            "missing evidence never passes"
        )
    if missing and verdict == "pass":
        verdict = "inconclusive"
    reasons += list(gate.reasons)
    reasons.append(
        f"recomputed: metrics were computed by the evaluator from its own run of the frozen candidate on "
        f"{rows} acceptance rows (stored predictions {predictions}); values the candidate reports about "
        "itself (its decisions, its threshold, training metrics) are not evidence"
    )
    reasons.append(ISOLATION_NOTES[isolation])
    public = (
        "this holdout comes from a public dataset, so its rows may be known outside the factory; "
        if holdout.public
        else ""
    )
    reasons.append(
        f"holdout_reuse: evaluation {holdout.seq} of at most {holdout.limit} on holdout {holdout.holdout}; "
        f"{public}repeated candidates fitted against the same holdout can overfit it even without label "
        "access, so this verdict is evidence about this holdout only and not proof of generalisation or "
        "of business effect"
    )
    reasons += list(notes)
    return EvaluationReport(
        schema_version=SCHEMA_VERSION,
        candidate=candidate,
        evaluation_contract=contract_digest,
        evaluator=evaluator,
        data_manifest=data_manifest,
        predictions=predictions,
        baseline_candidate=baseline,
        metrics=metrics,
        slices=list(slices),
        verdict=verdict,
        reasons=reasons,
        isolation=isolation,
        created_at=created_at,
    )


def development_view(
    report: EvaluationReport, *, report_digest: str, evidence_problems: Sequence[str] = ()
) -> dict[str, Any]:
    """Aggregates only: verdict, reason codes, overall metric values/CIs, slice verdicts."""
    return {
        "schema_version": DEV_VIEW_SCHEMA,
        "state": "completed",
        "report": report_digest,
        "candidate": report.candidate,
        "baseline_candidate": report.baseline_candidate,
        "verdict": report.verdict,
        "reason_codes": reason_codes(report.reasons),
        "metrics": [
            {"name": m.name, "value": m.value, "ci_low": m.ci_low, "ci_high": m.ci_high, "n": m.n}
            for m in report.metrics
        ],
        "slices": [{"name": s.name, "verdict": s.verdict} for s in report.slices],
        "isolation": report.isolation,
        "evidence_current": not evidence_problems,
        "evidence_problems": [reason_code(p) for p in evidence_problems],
    }


def refusal_view(reason: str, *, candidate: str | None = None) -> dict[str, Any]:
    """What the development loop sees for a refused admission or evaluation: the code only."""
    return {
        "schema_version": DEV_VIEW_SCHEMA,
        "state": "refused",
        "report": None,
        "candidate": candidate,
        "verdict": None,
        "reason_codes": [reason],
        "metrics": [],
        "slices": [],
        "evidence_current": False,
        "evidence_problems": [],
    }
