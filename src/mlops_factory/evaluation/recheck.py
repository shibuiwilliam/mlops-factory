"""The independent check of an evaluator version: recompute stored reports from their saved predictions (V11).

    recheck_report(paths, report_digest)  -> Recheck   (one completed acceptance report)
    recheck_holdout(paths, holdout)       -> [Recheck] (every completed report on a holdout)

A protected change to the evaluator is a new version with an independent acceptance check (CLAUDE.md §2,
the policy's `change_evaluator`). This is that check for a holdout's existing evidence: the live evaluator
(whatever version made the report, e.g. `bundle.LAYOUT_V1`) recomputes each completed report from what was
saved when it was made, and says whether it obtains the same metrics:

1. the report must be the recorded outcome of its admitted evaluation (the intake row names it), and the
   protected contracts must still be the admitted ones (another contract would compute other metrics);
2. the acceptance file and the history files are read once and must have the admitted digests; the
   inputs, the frozen parameters and the labels are derived from them by the same adapter code as the
   acceptance run (`acceptance._run`);
3. the candidate's (and the baseline's) predictions are read from the stored files the report names
   (`saved.saved_values`, digests re-checked, rows aligned); no candidate code is loaded or run;
4. `acceptance.judge` computes the gate and the slice estimates, and `report.build_report` rebuilds the
   report with the original evaluator digest, holdout use and time.

The result compares the recomputed metric estimates (value, CI, n), slice estimates and verdict with the
report's, exactly (no tolerance: equal code on equal inputs gives equal floats), and says whether the whole
rebuilt report has the stored report's digest. It names metrics and fields only, never rows, labels or
values of single rows.

The check writes nothing: no report, no prediction file, no ledger row, no holdout slot (it is a
recomputation of evidence that exists, not a new query). The evaluation_owner runs it before re-pinning a
holdout to a new evaluator version (`acceptance.repin_evaluator`); `repin_evaluator` does not run it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from mlops_factory.contracts.contracts import DataContract
from mlops_factory.contracts.manifests import EvaluationReport, MetricResult
from mlops_factory.control.ledger import Ledger
from mlops_factory.evaluation import acceptance as ac
from mlops_factory.evaluation import bundle as eb
from mlops_factory.evaluation import saved as sv
from mlops_factory.evaluation.case_adapters import adapter_for
from mlops_factory.evaluation.cases import AcceptanceDataError, CaseNotSupported
from mlops_factory.evaluation.gate import GateError
from mlops_factory.evaluation.intake import EvaluationRefused, Intake, IntakeRecord, holdout_identity
from mlops_factory.evaluation.metrics import MetricParamError
from mlops_factory.evaluation.report import HoldoutUse, build_report
from mlops_factory.interfaces.evaluation import ReportStoreError, load_report
from mlops_factory.paths import FactoryPaths


@dataclass(frozen=True)
class Recheck:
    report: str  # the stored report's digest
    case: str
    report_evaluator: str  # the evaluator digest the report names
    report_version: str | None  # its bundle version (None: the bundle is not in this object store)
    evaluator: str  # the live evaluator that recomputed it
    metrics: tuple[MetricResult, ...]  # the recomputed metric estimates
    same_metrics: bool  # metric and slice estimates equal to the report's
    same_verdict: bool
    same_report: bool  # the rebuilt report has the stored report's digest
    differences: tuple[str, ...]  # names of the metrics, slices or fields that differ


def _refused(reason: str, detail: str) -> EvaluationRefused:
    return EvaluationRefused(reason, detail)


def _record(paths: FactoryPaths, report: EvaluationReport, digest: str) -> IntakeRecord:
    with Ledger(paths.control_db) as led:
        rec = Intake(led).find(report.candidate, report.evaluation_contract)
    if rec is None or rec.state != "completed" or rec.report != digest:
        raise _refused("not_from_intake", "the report is not the recorded outcome of an admitted evaluation")
    return rec


def _differences(report: EvaluationReport, rebuilt: EvaluationReport) -> tuple[list[str], bool]:
    """(names that differ, whether the metric and slice estimates are equal)."""
    out: list[str] = []
    mine = {m.name: m for m in report.metrics}
    theirs = {m.name: m for m in rebuilt.metrics}
    out += [f"metric {n}" for n in sorted(mine.keys() | theirs.keys()) if mine.get(n) != theirs.get(n)]
    if [m.name for m in report.metrics] != [m.name for m in rebuilt.metrics] and not out:
        out.append("metric order")
    s_mine = {s.name: s for s in report.slices}
    s_theirs = {s.name: s for s in rebuilt.slices}
    out += [f"slice {n}" for n in sorted(s_mine.keys() | s_theirs.keys()) if s_mine.get(n) != s_theirs.get(n)]
    same_metrics = not out
    if report.verdict != rebuilt.verdict:
        out.append("verdict")
    if report.reasons != rebuilt.reasons:
        out.append("reasons")
    for field in ("candidate", "baseline_candidate", "evaluation_contract", "data_manifest", "predictions"):
        if getattr(report, field) != getattr(rebuilt, field):
            out.append(field)
    return out, same_metrics


def recheck_report(paths: FactoryPaths, report_digest: str) -> Recheck:
    """Recompute one completed acceptance report from its saved predictions with the live evaluator.

    Raises EvaluationRefused (the codes of `acceptance`) when it cannot be recomputed: the report, its
    intake row or its stored predictions are missing or do not verify (`report_unavailable`,
    `not_from_intake`), a contract, the acceptance file or a history file changed, or the loaded
    evaluator is not its hashed source (`evaluator_changed`)."""
    ac._require_evaluator_runtime()
    try:
        report = load_report(paths, report_digest)
    except ReportStoreError as exc:
        raise _refused("report_unavailable", ac._short(exc)) from exc
    rec = _record(paths, report, report_digest)
    protected = ac.protected_digests(paths, rec.case)
    changed = sorted(k for k, v in rec.inputs["protected"].items() if protected.get(k) != v)
    if changed:
        raise _refused("contract_changed", f"protected contracts changed since the evaluation: {changed}")
    try:
        adapter = adapter_for(rec.case)
    except CaseNotSupported as exc:
        raise _refused("case_not_supported", str(exc)) from exc
    evaluation = ac.evaluation_contract(paths, rec.case)
    data = ac._contract(paths, rec.case, "data", DataContract)
    man = ac._intact(paths, rec.candidate, reason="candidate_changed")
    base_man = None
    if rec.baseline is not None:
        base_man = ac._intact(paths, rec.baseline, reason="baseline_changed")
    rows = ac._read_rows(paths, adapter, str(rec.inputs["acceptance_file"]))
    history = ac._read_history(paths, ac._history_entries(paths, man, adapter, base_man))
    try:
        inputs = adapter.inputs(rows, data, evaluation, history)
        if holdout_identity(rec.case, inputs.row_ids) != rec.holdout:
            raise _refused("holdout_changed", "the acceptance rows differ from the admitted holdout")
        cand_params = adapter.metric_params(man, inputs)
        base_params = adapter.metric_params(base_man, inputs) if base_man is not None else None
        frozen_notes = adapter.frozen_notes(man, inputs)
    except AcceptanceDataError as exc:
        raise _refused("acceptance_data", str(exc)) from exc
    column = adapter.prediction_column
    try:
        cand = sv.saved_values(paths, rec.case, report.predictions, inputs.row_ids, column)
        base_digest = sv.baseline_predictions(report.reasons)
        if (base_digest is None) != (rec.baseline is None):
            raise sv.SavedPredictionsError("the report's notes do not name the baseline's stored predictions")
        base = (
            None
            if base_digest is None
            else sv.saved_values(paths, rec.case, base_digest, inputs.row_ids, column)
        )
    except sv.SavedPredictionsError as exc:
        raise _refused("report_unavailable", f"the report's stored predictions: {exc}") from exc
    outcome = rec.outcome or {}
    hooks = ac._Hooks(
        loader=ac.load_predictor,  # not called: only the default flags make the notes
        loader_default=outcome.get("loader_default") is True,
        evaluator_root=None,
        evaluator_root_default=outcome.get("evaluator_root_default") is True,
    )
    notes = [*hooks.notes(), *inputs.notes, *frozen_notes]
    if base_digest is not None:
        notes.append(sv.baseline_note(base_digest))
    try:
        y_true = adapter.labels(rows, data, inputs.row_ids)
        masks = {**inputs.slices, **adapter.label_slices(evaluation, y_true, inputs)}
        notes += adapter.label_notes(y_true, inputs)
    except AcceptanceDataError as exc:
        raise _refused("acceptance_data", str(exc)) from exc
    try:
        gate, slices = ac.judge(
            evaluation,
            y_true=y_true,
            candidate=cand,
            baseline=base,
            masks=masks,
            inputs=inputs,
            candidate_params=cand_params,
            baseline_params=base_params,
        )
    except (GateError, MetricParamError) as exc:
        raise _refused("gate_error", ac._short(exc)) from exc
    rebuilt = build_report(
        contract=evaluation,
        contract_digest=rec.evaluation_contract,
        gate=gate,
        candidate=rec.candidate,
        baseline=rec.baseline,
        evaluator=report.evaluator,
        data_manifest=man.split_manifest,
        predictions=report.predictions,
        rows=len(inputs.row_ids),
        slices=slices,
        isolation=ac.ISOLATION,
        holdout=HoldoutUse(
            holdout=rec.holdout, seq=rec.holdout_seq, limit=int(rec.inputs["max_per_holdout"])
        ),
        created_at=datetime.fromisoformat(rec.admitted_at.replace("Z", "+00:00")),
        notes=notes,
    )
    differences, same_metrics = _differences(report, rebuilt)
    return Recheck(
        report=report_digest,
        case=rec.case,
        report_evaluator=report.evaluator,
        report_version=eb.bundle_layout(paths, report.evaluator),
        evaluator=eb.evaluator_digest(),
        metrics=tuple(rebuilt.metrics),
        same_metrics=same_metrics,
        same_verdict=report.verdict == rebuilt.verdict,
        same_report=rebuilt.content_digest() == report_digest,
        differences=tuple(differences),
    )


def recheck_holdout(paths: FactoryPaths, holdout: str) -> list[Recheck]:
    """`recheck_report` for every completed evaluation on `holdout`, in admission order."""
    with Ledger(paths.control_db) as led:
        records = Intake(led).records(holdout=holdout)
    return [recheck_report(paths, r.report) for r in records if r.state == "completed" and r.report]


__all__ = ["Recheck", "recheck_holdout", "recheck_report"]
