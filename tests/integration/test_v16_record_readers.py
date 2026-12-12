"""V16 review fixes: records written before the `<case>_demo` switch are read as what they are, or refused.

Records of the old ids (`fraud`) stay in the ledger and the stores (ADR-0086 decision 3). The readers must
count them, map them, or refuse them with a proper error; none may silently skip a check, undercount a cap,
or fail with a bare `KeyError`.

* the holdout cap counts the evaluations of both names of a case on one holdout (it keeps its identity);
* the evaluator's readers refuse an old-id record with `EvaluationRefused` (`case_not_supported`), and the
  evidence check reports it as a problem instead of skipping the holdout and history checks;
* the tables keyed by case id answer for the old name of a built-in case (and nothing else).
"""

from __future__ import annotations

import dataclasses
import shutil
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from mlops_factory.abtest import plan as abplan
from mlops_factory.caseids import canonical, legacy_names, record_names
from mlops_factory.control.ledger import Ledger
from mlops_factory.evaluation import acceptance as ac
from mlops_factory.evaluation import bundle as eb
from mlops_factory.evaluation.intake import HOLDOUT_CAP, EvaluationRefused, Intake
from mlops_factory.evaluation.recheck import recheck_holdout, recheck_report
from mlops_factory.evaluation.report import HoldoutUse, build_report
from mlops_factory.interfaces.evaluation import CASE_KIND, Comparison, Estimate, GateResult, save_report
from mlops_factory.loops.experiment.controller import ExperimentLoop
from mlops_factory.loops.experiment.store import holdout_uses
from mlops_factory.paths import FactoryPaths
from mlops_factory.tuning.report import acceptance_use

ROOT = Path(__file__).resolve().parents[2]
HOLDOUT = "sha256:" + "a" * 64
CONTRACT = "sha256:" + "c" * 64
OLD, NEW = "fraud", "fraud_demo"


def _project(tmp_path: Path) -> FactoryPaths:
    shutil.copytree(ROOT / "contracts", tmp_path / "contracts")
    return FactoryPaths(tmp_path).ensure()


def _admit(
    led: Ledger,
    n: int,
    case: str,
    request: str,
    evaluator: str,
    inputs: dict[str, Any] | None = None,
    contract: str = CONTRACT,
) -> Any:
    return Intake(led).admit(
        candidate="sha256:" + f"{n:064x}",
        evaluation_contract=contract,
        case=case,
        request_id=request,
        holdout=HOLDOUT,
        baseline=None,
        evaluator=evaluator,
        inputs=inputs or {"note": "v16 test"},
        actor="v16-test",
    )


def _ledger_with_uses(tmp_path: Path, old: int, new: int, evaluator: str = "sha256:" + "e" * 64) -> Ledger:
    """A ledger holding `old` evaluations of the old id and `new` of the new id on one holdout."""
    paths = _project(tmp_path)
    led = Ledger(paths.control_db)
    n = 0
    for case, count in ((OLD, old), (NEW, new)):
        for i in range(count):
            n += 1
            _admit(led, n, case, f"req-{case}-{i // 2}", evaluator)  # two candidates per request
    return led


# --------------------------------------------------------------------------------------------- the cap


def test_the_holdout_cap_counts_the_old_and_the_new_name_together(tmp_path: Path) -> None:
    led = _ledger_with_uses(tmp_path, old=9, new=1)
    try:
        # the intake itself counts by holdout identity, which is the same for both names
        assert Intake(led).holdout_count(HOLDOUT) == 10 == HOLDOUT_CAP
        assert holdout_uses(led, NEW) == {HOLDOUT: 10}  # the loop of the new id sees all ten
        assert holdout_uses(led, OLD) == {HOLDOUT: 10}
        # `WHERE case_id = <new name>` alone would have said 1
        assert (
            led.conn.execute("SELECT COUNT(*) FROM evaluation_intake WHERE case_id=?", (NEW,)).fetchone()[0]
            == 1
        )

        contracts = SimpleNamespace(max_candidates_per_request=2, max_candidates_per_holdout=10)
        loop = SimpleNamespace(
            _contracts=lambda: (None, contracts, None),
            led=led,
            cfg=SimpleNamespace(case=NEW, request="req-fresh"),
        )
        slots = ExperimentLoop._acceptance_slots(loop)  # type: ignore[arg-type]  # a stand-in for the loop
        assert slots["holdout_used"] == 10 and slots["holdout_cap"] == 10 and slots["ok"] is False

        use = acceptance_use(led, SimpleNamespace(request="req-fresh", case=NEW, loop_id="none"))  # type: ignore[arg-type]
        assert use.holdout_uses == {HOLDOUT: 10}
        # one below the cap is still open: nine uses of both names together
    finally:
        led.close()


def test_nine_uses_under_both_names_leave_one_slot(tmp_path: Path) -> None:
    led = _ledger_with_uses(tmp_path, old=6, new=3)
    try:
        assert holdout_uses(led, NEW) == {HOLDOUT: 9}
        contracts = SimpleNamespace(max_candidates_per_request=2, max_candidates_per_holdout=10)
        loop = SimpleNamespace(
            _contracts=lambda: (None, contracts, None), led=led, cfg=SimpleNamespace(case=NEW, request="r")
        )
        assert ExperimentLoop._acceptance_slots(loop)["ok"] is True  # type: ignore[arg-type]
    finally:
        led.close()


def test_record_names_give_both_names_of_a_built_in_case_and_nothing_else() -> None:
    assert record_names("fraud") == record_names("fraud_demo") == ("fraud", "fraud_demo")
    assert record_names("toy_case") == ("toy_case",)
    assert record_names("") == ("",)


# ------------------------------------------------------------------------------- the evaluator readers


def _completed_old_record(led: Ledger, paths: FactoryPaths) -> Any:
    evaluator = eb.export_bundle(paths)
    protected = ac.protected_digests(paths, OLD)  # the v1 contracts of the old id: the files are still there
    admitted = _admit(led, 1, OLD, "req-old-0", evaluator, {"protected": protected, "note": "old record"})
    return admitted.record


def test_the_evaluator_refuses_an_admitted_evaluation_of_an_old_id(tmp_path: Path) -> None:
    paths = _project(tmp_path)
    with Ledger(paths.control_db) as led:
        rec = _completed_old_record(led, paths)
    with pytest.raises(EvaluationRefused) as refused:
        ac.evaluate(paths, rec.intake_id)
    assert refused.value.reason == "case_not_supported"  # not a bare CaseNotSupported
    assert "fraud_demo" in refused.value.detail  # the adapters it has are the ones of the new ids


def _stored_report(paths: FactoryPaths, case: str, candidate: str, evaluator: str) -> tuple[str, Any]:
    """A report as the evaluator builds it from the case's evaluation contract, saved in the report store."""
    spec = ac.evaluation_contract(paths, case)
    name = spec.primary_metric.name
    est = Estimate(1.0, 0.5, 1.5, n=100)
    gate = GateResult(
        verdict="inconclusive",
        reasons=("threshold_pending: absolute_floor is Unknown",),
        comparisons=(
            Comparison(
                metric=name, direction=spec.primary_metric.direction, candidate=est, baseline=est, delta=est
            ),
        ),
    )
    report = build_report(
        contract=spec,
        contract_digest=spec.content_digest(),
        gate=gate,
        candidate=candidate,
        baseline=None,
        evaluator=evaluator,
        data_manifest="sha256:" + "a" * 64,
        predictions="sha256:" + "d" * 64,
        rows=100,
        holdout=HoldoutUse(holdout=HOLDOUT, seq=1, limit=10),
        created_at=datetime(2026, 12, 12, tzinfo=UTC),
    )
    return save_report(paths, report), report


def test_a_recheck_of_an_old_record_is_refused_not_half_done(tmp_path: Path) -> None:
    paths = _project(tmp_path)
    evaluator = eb.export_bundle(paths)
    protected = ac.protected_digests(paths, OLD)
    with Ledger(paths.control_db) as led:
        contract = ac.evaluation_contract(
            paths, OLD
        ).content_digest()  # the report is judged under the v1 contract
        rec = _admit(led, 1, OLD, "req-old-0", evaluator, {"protected": protected}, contract).record
        digest = _stored_report(paths, OLD, rec.candidate, evaluator)[0]
        intake = Intake(led)
        intake.start(rec.intake_id, token="v16", actor="evaluator")
        intake.complete(
            rec.intake_id, token="v16", report=digest, verdict="inconclusive", outcome={}, actor="evaluator"
        )
    with pytest.raises(EvaluationRefused) as refused:
        recheck_report(paths, digest)
    assert refused.value.reason == "case_not_supported"  # refused as a whole, not rechecked half-way
    with pytest.raises(EvaluationRefused) as holdout:
        recheck_holdout(paths, HOLDOUT)
    assert holdout.value.reason == "case_not_supported"


def test_the_evidence_check_names_an_old_id_record_instead_of_skipping_its_holdout_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _project(tmp_path)
    with Ledger(paths.control_db) as led:
        old = _completed_old_record(led, paths)
        new = _admit(led, 2, NEW, "req-new-0", old.evaluator, {"note": "new record"}).record
    report_digest = "sha256:" + "d" * 64

    def problems_of(rec: Any) -> list[str]:
        done = dataclasses.replace(rec, state="completed", report=report_digest, outcome={})
        report = SimpleNamespace(
            candidate=rec.candidate,
            evaluation_contract=rec.evaluation_contract,
            evaluator=rec.evaluator,
            baseline_candidate=None,
        )
        monkeypatch.setattr(ac, "load_report", lambda *_args: report)
        monkeypatch.setattr(Intake, "find", lambda *_args: done)
        return ac.evidence_problems(paths, report_digest)

    old_problems = problems_of(old)
    assert any(p.startswith("case_not_supported:") for p in old_problems), old_problems
    assert not any(p.startswith("case_not_supported:") for p in problems_of(new))  # a case with an adapter


# --------------------------------------------------------------------------------- the keyed tables


def test_a_plan_record_of_an_old_id_is_read_through_the_table_not_a_bare_key_error() -> None:
    design = abplan.CASE_DESIGNS["fraud"]
    assert design is abplan.CASE_DESIGNS["fraud_demo"] and design.case == "fraud_demo"
    assert "fraud" in abplan.CASE_DESIGNS and abplan.CASE_DESIGNS.get("fraud") is design
    with pytest.raises(KeyError):
        abplan.CASE_DESIGNS["toy_case"]
    assert abplan.CASE_DESIGNS.get("toy_case") is None and "toy_case" not in abplan.CASE_DESIGNS
    assert abplan.CASE_DESIGNS.get("Fraud") is None  # no case folding, no trimming
    assert abplan.CASE_DESIGNS.get("fraud ") is None


@pytest.mark.parametrize("old", legacy_names())
def test_every_table_keyed_by_case_answers_for_the_old_name(old: str) -> None:
    from mlops_factory.feedback.cohorts import OUTPUT_FIELD
    from mlops_factory.feedback.rules import READINGS
    from mlops_factory.loops.experiment.scope import TUNABLES
    from mlops_factory.report.limits import CASE_LIMIT_IDS
    from mlops_factory.testing import m3

    new = canonical(old)
    for table in (
        CASE_KIND,
        OUTPUT_FIELD,
        READINGS,
        TUNABLES,
        CASE_LIMIT_IDS,
        m3.OUTPUT_FIELD,
        abplan.CASE_DESIGNS,
    ):
        assert (old in table) == (new in table), (old, type(table))
        if new in table:  # some tables list a case only when it has the row (m3 names all but anomaly)
            assert table[old] == table[new], (old, type(table))
            assert table.get(old) == table[new]
        else:
            with pytest.raises(KeyError):
                table[old]
        with pytest.raises(KeyError):
            table[f"{old}_extra"]


def test_a_plan_document_of_an_old_id_validates_or_fails_as_a_validation_error() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        abplan.ABPlan.model_validate({"schema_version": "factory.abtest.plan/v1", "case": "fraud_extra"})
