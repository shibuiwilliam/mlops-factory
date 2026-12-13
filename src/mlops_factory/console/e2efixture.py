"""The M12 part of the browser-check fixture project (Y38, ADR-0077, design 17 section 8): after
`add_m12_data`, every screen M12 added has something to show (a failed quick run, an inconclusive and a
refused evaluation, an experiment loop with a hypothesis, data manifests, cards, case runs, batch and
asynchronous jobs, explanation reports), and a canary stands in each place a value could come from. The
MLflow store, the quick run that succeeded, the prediction records and the parameter search are those of
the base fixture (`e2echeck`).

Test scaffolding only: everything is synthetic, written with the owners' own writers or as the files they
write, into a project made for the check. Nothing here runs a training, an evaluation or a job.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from mlops_factory.canonical import canonical_bytes, digest_bytes, digest_json
from mlops_factory.paths import FactoryPaths

# one per place, so that a finding names the place. None may reach an answer, a screen or a log.
M12_CANARIES: dict[str, str] = {
    "quick_column": "CANARY-Y38-quick-column <é>",
    "quick_extra": "CANARY-Y38-quick-example-row",
    "quick_reason": "CANARY-Y38-quick-failure-reason text",
    "candidate_note": "CANARY-Y38-candidate-note",
    "report_reason": "CANARY-Y38-report-reason",
    "report_note": "CANARY-Y38-report-note",
    "report_file": "CANARY-Y38-refused-report-body",
    "intake_detail": "CANARY-Y38-intake-detail",
    "hypothesis": "CANARY-Y38-hypothesis about one customer",
    "hypothesis_value": "CANARY-Y38-parameter-value",
    "loop_reason": "CANARY-Y38-loop-stop-reason",
    "manifest_note": "CANARY-Y38-manifest-note",
    "manifest_body": "CANARY-Y38-manifest-not-json",
    "card_text": "CANARY-Y38-card-heading",
    "case_run": "CANARY-Y38-case-run-wait",
    "batch_key": "CANARY-Y38-batch-key-json",
    "async_input": "CANARY-Y38-async-input-record",
    "async_owner": "canary-y38-async-owner",
    "async_result": "CANARY-Y38-async-result-body",
    "explanation": "CANARY-Y38-explanation-unit",
    "japanese": "カナリアY38の本文",
    "card_number": "4111-1111-9876-5432",
}

QUICK_FAILED_RUN = "20261127-7a1d2c3b-4e5f-4a6b-8c7d-9e0f1a2b3c4d"
QUICK_HOSTILE_RUN = "20261128-5e0f1c2d-3a4b-4c5d-8e6f-7a8b9c0d1e2f"
LOOP_REQUEST = "req-y38-anomaly"
BATCH_KEY = "bj-" + "3" * 64


@dataclass(frozen=True)
class M12Data:
    """The ids of what was planted, for the checks that open it."""

    quick_failed: str
    quick_hostile: str
    inconclusive_report: str
    refused_report: str
    loop: str
    candidates: tuple[str, str]
    async_job: str


def secrets() -> dict[str, str]:
    return {f"canary:y38:{name}": value for name, value in M12_CANARIES.items()}


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _document(paths: FactoryPaths, kind: str, doc: dict[str, Any]) -> str:
    data = canonical_bytes(doc)
    digest = digest_bytes(data)
    target = paths.lineage / "docs" / kind / f"{digest.removeprefix('sha256:')}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return digest


def _candidate(paths: FactoryPaths, n: int) -> str:
    return _document(
        paths,
        "candidate-v1",
        {
            "schema_version": "factory.candidate/v1",
            "case": "anomaly_demo",
            "model_id": "iforest",
            "created_at": f"2026-11-2{n}T00:00:00Z",
            "note": M12_CANARIES["candidate_note"],
        },
    )


# ----------------------------------------------------------------------------- quick


def _quick(paths: FactoryPaths) -> None:
    from .e2echeck import quick_facts, write_quick_run

    write_quick_run(
        paths,
        QUICK_FAILED_RUN,
        state="failed",
        reason=M12_CANARIES["quick_reason"],
        done=3,
        with_summary=False,
    )
    hostile = M12_CANARIES["quick_column"]
    facts = quick_facts(
        QUICK_HOSTILE_RUN,
        importances=[{"position": 0, "name": hostile, "importance": 0.2310626}],
        class_report=[{"index": 0, "label": hostile, "support": 10, "predicted": 12, "true_positive": 10}],
        examples=[M12_CANARIES["quick_extra"], M12_CANARIES["card_number"]],
        note=M12_CANARIES["japanese"],
    )
    write_quick_run(paths, QUICK_HOSTILE_RUN, facts=facts)
    # the second run was made yesterday, so that the Overview's count of recent runs is not 0
    manifest = paths.factory / "quick" / QUICK_HOSTILE_RUN / "manifest.json"
    body = json.loads(manifest.read_text(encoding="utf-8"))["body"]
    made = (datetime.now(UTC) - timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    body.update(created_at=made, updated_at=made)
    manifest.write_bytes(canonical_bytes({"digest": digest_json(body), "body": body}) + b"\n")


# ----------------------------------------------------------------------------- evaluations


def _evaluations(paths: FactoryPaths, candidates: tuple[str, str]) -> tuple[str, str]:
    """An `inconclusive` report with its completed intake row, a refused intake row without a report, and a
    file of the report store whose content is not the report its name says (refused)."""
    from mlops_factory.contracts.contracts import EvaluationContract
    from mlops_factory.contracts.manifests import SliceResult
    from mlops_factory.contracts.registry import load_document
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.evaluation.intake import Intake
    from mlops_factory.evaluation.report import HoldoutUse, build_report
    from mlops_factory.interfaces.evaluation import (
        Comparison,
        Estimate,
        GateResult,
        report_path,
        save_report,
    )

    spec = load_document(paths.root / "contracts" / "cases" / "anomaly_demo" / "evaluation.yaml")
    assert isinstance(spec, EvaluationContract)
    name = spec.primary_metric.name
    gate = GateResult(
        verdict="inconclusive",
        reasons=(f"slice_too_small: slice 'night': {M12_CANARIES['report_reason']}",),
        comparisons=(
            Comparison(
                metric=name,
                direction=spec.primary_metric.direction,
                candidate=Estimate(0.6123456, 0.4012345, 0.8123456, n=21),
                baseline=Estimate(0.6101234, 0.4, None, n=21),
                delta=Estimate(0.0022222, -0.0123456, 0.0212345, n=21),
            ),
        ),
    )
    report = build_report(
        contract=spec,
        contract_digest=spec.content_digest(),
        gate=gate,
        candidate=candidates[0],
        baseline=None,
        evaluator="sha256:" + "e" * 64,
        data_manifest="sha256:" + "a" * 64,
        predictions="sha256:" + "d" * 64,
        rows=21,
        slices=[SliceResult(name="night", metrics=[], verdict="inconclusive")],
        holdout=HoldoutUse(holdout="sha256:" + "b" * 64, seq=1, limit=10),
        created_at=datetime(2026, 11, 28, 9, 30, tzinfo=UTC),
        notes=[f"note: {M12_CANARIES['report_note']}"],
    )
    saved = save_report(paths, report)
    with Ledger(paths.control_db) as led:
        intake = Intake(led)
        for n, candidate in enumerate(candidates):
            admitted = intake.admit(
                candidate=candidate,
                evaluation_contract=spec.content_digest(),
                case="anomaly_demo",
                request_id=f"req-y38-eval-{n}",
                holdout="sha256:" + str(n + 5) * 64,
                baseline=None,
                evaluator="sha256:" + "e" * 64,
                inputs={"note": M12_CANARIES["intake_detail"]},
                actor="evaluator",
            ).record.intake_id
            intake.start(admitted, token=f"y38-{n}", actor="evaluator")
            if n == 0:
                intake.complete(
                    admitted,
                    token=f"y38-{n}",
                    report=saved,
                    verdict="inconclusive",
                    outcome={"detail": M12_CANARIES["intake_detail"]},
                    actor="evaluator",
                )
            else:
                intake.refuse(
                    admitted,
                    reason="candidate_unverified",
                    detail=M12_CANARIES["intake_detail"],
                    actor="evaluator",
                    token=f"y38-{n}",
                )
    refused = "sha256:" + "f" * 64
    report_path(paths, refused).write_text(
        json.dumps({"note": M12_CANARIES["report_file"]}), encoding="utf-8"
    )
    return saved, refused


# ----------------------------------------------------------------------------- the experiment loop


def _loop(paths: FactoryPaths) -> str:
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.loops.experiment import store

    text = M12_CANARIES["hypothesis"]
    value = M12_CANARIES["hypothesis_value"]
    hypothesis = {
        "observation": text,
        "change": f"{text} (change)",
        "mechanism": M12_CANARIES["japanese"],
        "refute_if": M12_CANARIES["card_number"],
        "model": "iforest",
        "expected": {"metric": "average_precision", "direction": "increase", "min_effect": 0.0123456},
        "scope": {
            "params": {value: value, "train.iforest.n_estimators": value},
            "ranges": {},
            "paths": [value],
        },
    }
    with Ledger(paths.control_db) as led:
        view = store.create(
            led,
            LOOP_REQUEST,
            actor="y38",
            generation=1,
            detail={
                "case": "anomaly_demo",
                "model": "iforest",
                "proposer": "claude",
                "primary_metric": "average_precision",
                "metric_direction": "maximize",
                "executed_code": value,
                "code_root": value,
            },
        )
        view = store.append(led, view, "transition", "y38", to_state="proposing", detail={})
        view = store.append(
            led,
            view,
            "proposal",
            "y38",
            detail={"hypothesis": hypothesis, "source": "claude", "reason": text},
        )
        view = store.append(
            led,
            view,
            "proposal_refused",
            "y38",
            detail={"proposal": 0, "refusals": [{"code": "out_of_scope", "detail": text}]},
        )
        view = store.append(
            led, view, "proposal", "y38", detail={"hypothesis": hypothesis, "source": "claude"}
        )
        view = store.append(
            led,
            view,
            "trial_admitted",
            "y38",
            detail={"trial": 1, "proposal": 1, "params": {"train.iforest.n_estimators": 200, value: value}},
        )
        view = store.append(
            led,
            view,
            "trial_result",
            "y38",
            detail={"trial": 1, "attempt": 1, "ok": True, "outputs": {"run": value}},
        )
        view = store.append(
            led,
            view,
            "decision",
            "y38",
            detail={
                "trial": 1,
                "outcome": "kept",
                "verdict": "inconclusive",
                "metric": {
                    "name": "average_precision",
                    "value": 0.6123456,
                    "low": 0.4012345,
                    "high": 0.8123456,
                    "rows": 21,
                },
                "threshold": 0.01,
            },
        )
        store.append(
            led,
            view,
            "transition",
            "y38",
            to_state="kept",
            detail={"reason": M12_CANARIES["loop_reason"], "best_trial": 0},
        )
    return view.loop_id


# ----------------------------------------------------------------------------- data, cards, case runs


def _data_and_cards(paths: FactoryPaths, candidate: str) -> None:
    note = M12_CANARIES["manifest_note"]
    manifest = {
        "schema_version": "factory.manifest.data/v1",
        "asset_id": "ai4i2020",
        "kind": "raw",
        "case": "anomaly_demo",
        "source": {
            "url": f"https://example.invalid/{note}",
            "license": f"{note} license",
            "publisher": M12_CANARIES["japanese"],
            "retrieved_at": "2026-11-20T01:02:03Z",
        },
        "files": [
            {"path": f"{note}.csv", "digest": "sha256:" + "ab" * 32, "bytes": 12},
            {"path": f"operator/{note}.csv", "digest": "sha256:" + "cd" * 32, "bytes": 31},
        ],
        "row_count": 10000,
        "created_at": "2026-11-20T01:02:03Z",
        "exclusions": [],
        "parents": [],
        "notes": [note, M12_CANARIES["card_number"]],
    }
    directory = paths.data / "manifests"
    _write(directory / "ai4i2020.manifest.json", json.dumps(manifest))
    _write(directory / "sms-spam.manifest.json", "{" + M12_CANARIES["manifest_body"])
    text = M12_CANARIES["card_text"]
    card = (
        f"# {text}\n\n## Identity\n\n| item | value |\n|---|---|\n| candidate | `{candidate}` |\n\n"
        f"## {text}\n\n{text} {M12_CANARIES['card_number']}\n\n"
        f"## Known limits\n\n{M12_CANARIES['japanese']}\n"
    )
    for relative in (
        "docs/user/cards/data/anomaly_demo.md",
        "docs/dev/report/cards/anomaly_demo/data-card.md",
        "docs/dev/report/cards/anomaly_demo/model-card.md",
    ):
        _write(paths.root / relative, card)


def _case_runs(paths: FactoryPaths) -> None:
    from mlops_factory.control.ledger import Ledger

    note = M12_CANARIES["case_run"]
    result = {
        "exit_code": 0,
        "duration_seconds": 12.3456789,
        "peak_rss_mib": 101.23456,
        "output_digest": "sha256:" + "9" * 64,
        "waiting_human": None,
        "note": note,
    }
    with Ledger(paths.control_db) as led:
        for key, outcome in (
            ("final:anomaly:lite:setup#1", "succeeded"),
            ("replay:anomaly:lite:smoke#1", "failed"),
        ):
            job, _ = led.submit_job("report.case_step", key, {"note": note}, actor="y38")
            job = led.transition(job.job_id, "reserved", expected_version=job.version, actor="y38")
            job = led.transition(job.job_id, "running", expected_version=job.version, actor="y38")
            fields: dict[str, Any] = {"result_json": json.dumps(result), "exit_code": 0}
            if outcome == "failed":
                fields = {"failure_class": "timeout"}
            led.transition(job.job_id, outcome, expected_version=job.version, actor="y38", **fields)
        led.record("case_step", "final:anomaly:lite:doctor", "waiting_human", "y38", reason=note)


# ----------------------------------------------------------------------------- inference


def _jobs(paths: FactoryPaths, candidate: str, release: str) -> str:
    """A completed batch job (its ledger row, written as it is) and three asynchronous jobs written by the
    real store: succeeded, failed and queued."""
    from mlops_factory.serving import jobs as serving_jobs

    digest = "sha256:" + "ab" * 32
    conn = sqlite3.connect(paths.control_db)
    try:
        conn.execute(
            "INSERT INTO batch_jobs(job_key, case_id, candidate, release_id, bundle, input_digest, key_json,"
            " n_rows, chunk_rows, n_chunks, row_ids_digest, state, failed_rows, manifest_digest, created_at,"
            " updated_at) VALUES (?,'anomaly_demo',?,?,?,?,?,100,50,2,?,'completed',1,?,?,?)",
            (
                BATCH_KEY,
                candidate,
                release,
                M12_CANARIES["batch_key"],
                digest,
                json.dumps({"note": M12_CANARIES["batch_key"]}),
                digest,
                digest,
                "2026-11-28T00:00:00Z",
                "2026-11-28T00:01:00Z",
            ),
        )
        conn.commit()
    finally:
        conn.close()
    store = serving_jobs.JobStore.open(paths)
    ids = []
    for n in range(3):
        created = store.create(
            owner=M12_CANARIES["async_owner"],
            case="anomaly_demo",
            records=[{"text": M12_CANARIES["async_input"], "n": n}],
            client_key=f"{M12_CANARIES['async_owner']}-{n}",
        )
        ids.append(created.record.job_id)
    store.claim_run(ids[0])
    store.finish_success(
        ids[0],
        json.dumps({"predictions": [M12_CANARIES["async_result"]]}).encode(),
        release_id=release,
        candidate=candidate,
        model_version=1,
    )
    store.claim_run(ids[1])
    store.finish_failure(ids[1], "invalid_input", 422)
    return ids[0]


def _explanations(paths: FactoryPaths, candidate: str) -> None:
    from mlops_factory.explain.contracts import MethodRef
    from mlops_factory.serving import explain as serving_explain

    unit = M12_CANARIES["explanation"]
    _document(paths, "explanation.report-v1", {"candidate": candidate, "status": "unfaithful", "note": unit})
    record = serving_explain.OnlineExplanationRecord(
        schema_version="factory.explanation.online/v1",
        explanation_id="ex-y38-1",
        recorded_at=datetime(2026, 11, 28, 1, 2, tzinfo=UTC),
        candidate=candidate,
        case="anomaly_demo",
        model_id="iforest",
        model_version=1,
        explainer="sha256:" + "ab" * 32,
        unit_set=unit,
        units="sha256:" + "ab" * 32,
        seed=7,
        max_records=10,
        max_evaluations=10,
        timeout_s=5.0,
        predict_calls=1,
        evaluations=1,
        latency_ms=17.25,
        truncated=False,
        inputs=[
            serving_explain.ExplainedInput(
                index=0,
                input_digest="hmac-sha256:" + "0" * 16 + ":" + "e" * 64,
                method=MethodRef(name="shapley", version="1"),
                prediction=0.123456789,
                reference_prediction=0.5,
                threshold=None,
                contributions=[0.987654321],
                ablations=[None],
                completeness_residual=0.0,
                evaluations=1,
                max_evaluations=10,
                truncated=False,
            )
        ],
    )
    serving_explain.ExplanationLog(serving_explain.explanations_dir(paths), None).append(record)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]


def add_m12_data(paths: FactoryPaths, released: str, release: str) -> M12Data:
    """Add the M12 records to the fixture project at `paths`; `released` is its released candidate and
    `release` the id of that release."""
    candidates = (_candidate(paths, 6), _candidate(paths, 7))
    _quick(paths)
    inconclusive, refused = _evaluations(paths, candidates)
    loop = _loop(paths)
    _data_and_cards(paths, released)
    _case_runs(paths)
    job = _jobs(paths, released, release)
    _explanations(paths, released)
    return M12Data(
        quick_failed=QUICK_FAILED_RUN,
        quick_hostile=QUICK_HOSTILE_RUN,
        inconclusive_report=inconclusive,
        refused_report=refused,
        loop=loop,
        candidates=candidates,
        async_job=job,
    )
