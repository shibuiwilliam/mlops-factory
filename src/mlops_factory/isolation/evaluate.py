"""The trusted evaluator of the `isolated` profile (Q02, X16, ADR-0062).

    evaluate_isolated(paths, candidate, request_id=..., image_ref=...) -> IsolatedEvaluation

1. Admission goes through the acceptance intake (`acceptance.submit`): the same checks (bundle,
   code, contracts, holdout pin) and the same slots (2 per request, 10 per holdout). A resend of the
   same candidate under the same contract is the same logical evaluation, so this profile is not an
   extra oracle on the holdout.
2. The acceptance file is read once; its digest must be the admitted one. The trusted adapter
   builds the requests (feature columns only) from those bytes.
3. The candidate runs in the container (`sandbox.run_candidate`); its outputs are checked against
   the frozen output schema there.
4. After the run: the bundle verifies again and the acceptance file still has the admitted digest.
5. The predictions are stored in the operator area (row id + score, no label); only then are the
   labels decoded from the same bytes and joined by row id, and the G01 gate recomputes the metrics
   with the candidate's frozen parameters.
6. The run is noted on the intake record (`isolated_profile_run`: verdict, predictions digest, the
   image and container facts). The result is not an `EvaluationReport`, is not published and is not
   current evidence for a permit: making the formal acceptance run in the container is a change of
   `evaluation/acceptance.py` (ADR-0062, requested).

Only the anomaly case has an isolated runner.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from mlops_factory.canonical import digest_bytes
from mlops_factory.contracts.contracts import DataContract
from mlops_factory.contracts.registry import DocumentError, load_document
from mlops_factory.control.ledger import Ledger
from mlops_factory.evaluation import acceptance
from mlops_factory.evaluation.case_adapters import adapter_for
from mlops_factory.evaluation.cases import AcceptanceDataError, CaseNotSupported, OutputSchemaError
from mlops_factory.evaluation.gate import GateError, GateInputs, evaluate_gate
from mlops_factory.evaluation.intake import EvaluationRefused, Intake, holdout_identity
from mlops_factory.evaluation.metrics import METRICS, MetricParamError
from mlops_factory.interfaces.evaluation import GateResult
from mlops_factory.lineage.docs import LineageError
from mlops_factory.lineage.freeze import require_intact
from mlops_factory.paths import FactoryPaths

from .native import isolated_report
from .sandbox import (
    SUPPORTED_CASES,
    CandidateRun,
    Limits,
    SandboxRefused,
    frozen_output_schema,
    run_candidate,
)

ISOLATION = "isolated_vm"
NOTE_KIND = "isolated_profile_run"


@dataclass(frozen=True)
class IsolatedEvaluation:
    intake_id: str
    candidate: str
    holdout: str
    rows: int
    predictions: str  # digest of the stored predictions (operator area)
    verdict: str
    reasons: tuple[str, ...]
    metrics: dict[str, float | None]
    run: CandidateRun
    isolation: str = ISOLATION
    profile: dict[str, object] = field(default_factory=isolated_report)
    evidence: bool = False  # never current evidence for a permit (see the module docstring)

    def summary(self) -> dict[str, Any]:
        """Counts, codes, digests and aggregate metrics only (no row id, label or output)."""
        return {
            "intake_id": self.intake_id,
            "candidate": self.candidate,
            "holdout": self.holdout,
            "rows": self.rows,
            "predictions": self.predictions,
            "verdict": self.verdict,
            "reason_codes": sorted({r.split(":", 1)[0] for r in self.reasons}),
            "metrics": self.metrics,
            "isolation": self.isolation,
            "evidence": self.evidence,
            "container": self.run.facts(),
        }


def _contracts(paths: FactoryPaths, case: str) -> tuple[DataContract, Any]:
    try:
        data = load_document(acceptance.contract_path(paths, case, "data"), expect=DataContract)
    except (OSError, DocumentError) as exc:
        raise EvaluationRefused(
            "contract_unreadable", f"data contract of {case} ({type(exc).__name__})"
        ) from exc
    assert isinstance(data, DataContract)
    return data, acceptance.evaluation_contract(paths, case)


def _point(name: str, y: np.ndarray, pred: np.ndarray, params: dict[str, float]) -> float | None:
    metric = METRICS.get(name)
    if metric is None:
        return None
    try:
        value = metric.fn(y, pred, **params)
    except (MetricParamError, ValueError):
        return None
    return None if value is None or not math.isfinite(value) else float(value)


def evaluate_isolated(
    paths: FactoryPaths,
    candidate: str,
    *,
    request_id: str,
    image_ref: str,
    limits: Limits | None = None,
    actor: str = "evaluator",
    workdir: Path | None = None,
) -> IsolatedEvaluation:
    """Evaluate `candidate` on the acceptance rows with its code in the container (see above).
    Raises `EvaluationRefused` (admission, data) or `SandboxRefused` (the container run)."""
    adm = acceptance.submit(paths, candidate, request_id=request_id, actor=actor)
    rec = adm.record
    if rec.case not in SUPPORTED_CASES:
        raise SandboxRefused("case_not_supported", f"case {rec.case} has no isolated runner")
    try:
        adapter = adapter_for(rec.case)
    except CaseNotSupported as exc:
        raise SandboxRefused("case_not_supported", str(exc)) from exc
    man = require_intact(paths, candidate)
    data, evaluation = _contracts(paths, rec.case)
    expected = str(rec.inputs["acceptance_file"])
    try:
        rows = adapter.read_rows(paths)  # read once: inputs and labels come from these bytes
    except AcceptanceDataError as exc:
        raise EvaluationRefused("holdout_changed", str(exc)) from exc
    if digest_bytes(rows) != expected:
        raise EvaluationRefused("holdout_changed", "the acceptance rows differ from the admitted ones")
    try:
        inputs = adapter.inputs(rows, data, evaluation)
    except AcceptanceDataError as exc:
        raise EvaluationRefused("acceptance_data", str(exc)) from exc
    if holdout_identity(rec.case, inputs.row_ids) != rec.holdout:
        raise EvaluationRefused("holdout_changed", "the acceptance rows differ from the admitted holdout")
    params = adapter.metric_params(man, inputs)

    run = run_candidate(
        paths,
        candidate,
        [dict(r) for r in inputs.records],
        image_ref=image_ref,
        limits=limits,
        workdir=workdir,
    )

    try:
        require_intact(paths, candidate)
    except (LineageError, OSError, ValueError) as exc:
        raise EvaluationRefused("candidate_changed", "the candidate bundle changed during the run") from exc
    path = adapter.acceptance_file(paths)
    if path.is_symlink() or not path.is_file() or digest_bytes(path.read_bytes()) != expected:
        raise EvaluationRefused("holdout_changed", "the acceptance file changed while the container ran")
    try:
        values = adapter.predictions(run.outputs, frozen_output_schema(paths, man), man, inputs)
    except (OutputSchemaError, ArithmeticError) as exc:
        raise SandboxRefused("output_schema", str(exc)) from exc
    if values.shape != (len(inputs.row_ids),) or not np.isfinite(values).all():
        raise SandboxRefused("coverage", "predictions do not cover every acceptance row with a finite value")
    predictions = acceptance.store_predictions(
        paths, rec.case, inputs.row_ids, values, adapter.prediction_column
    )

    # labels are decoded only now, outside the container, and joined by row id
    try:
        y_true = adapter.labels(rows, data, inputs.row_ids)
    except AcceptanceDataError as exc:
        raise EvaluationRefused("acceptance_data", str(exc)) from exc
    try:
        gate: GateResult = evaluate_gate(
            evaluation,
            GateInputs(y_true=y_true, candidate=values, baseline=None, slices=inputs.slices),
            candidate_params=params,
            baseline_params=None,
            seed=acceptance.SEED,
        )
    except (GateError, MetricParamError) as exc:
        raise EvaluationRefused("gate_error", type(exc).__name__) from exc
    names = [evaluation.primary_metric.name, *(m.name for m in evaluation.secondary_metrics)]
    metrics = {n: _point(n, y_true, values, params.get(n, {})) for n in names}
    with Ledger(paths.control_db) as led:
        Intake(led).note(
            rec.intake_id,
            NOTE_KIND,
            actor=actor,
            verdict=gate.verdict,
            predictions=predictions,
            isolation=ISOLATION,
            image=run.image,
            container=run.raw.facts(),
        )
    return IsolatedEvaluation(
        intake_id=rec.intake_id,
        candidate=candidate,
        holdout=rec.holdout,
        rows=len(inputs.row_ids),
        predictions=predictions,
        verdict=gate.verdict,
        reasons=tuple(gate.reasons),
        metrics=metrics,
        run=run,
    )
