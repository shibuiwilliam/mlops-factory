"""G02: the fixed acceptance evaluator on a temporary anomaly project.

The project is built and trained once per worker from synthetic fixture readings (structure checks
only, never performance evidence); each test works on its own copy so the intake ledger, the holdout
count and the stored reports never leak between tests. Labels and per-row results are only ever
compared inside the test and reduced to scalars or booleans before an assertion, so no failure
message can print them.
"""

from __future__ import annotations

import inspect
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import average_precision_score

from mlops_factory.cases.anomaly_demo.candidate import freeze_candidate, load_frozen
from mlops_factory.contracts.base import Role
from mlops_factory.contracts.contracts import DataContract
from mlops_factory.contracts.registry import load_document
from mlops_factory.control.ledger import Ledger
from mlops_factory.evaluation import acceptance
from mlops_factory.evaluation import bundle as eb
from mlops_factory.evaluation.acceptance import (
    candidate_code_problems,
    evaluate,
    evidence_problems,
    read_predictions,
    repin_evaluator,
    run_acceptance,
    submit,
)
from mlops_factory.evaluation.intake import (
    MAX_ATTEMPTS,
    EvaluationRefused,
    Intake,
    IntakeConflict,
    IntakeRecord,
)
from mlops_factory.evaluation.report import DEV_VIEW_SCHEMA, refusal_view
from mlops_factory.interfaces.evaluation import GateResult, load_report, report_path
from mlops_factory.interfaces.predictor import InvalidInput, Predictor
from mlops_factory.lineage.freeze import bundle_object_digest, load_candidate
from mlops_factory.lineage.graph import build_graph, trace_to_raw
from mlops_factory.objects import object_dir
from mlops_factory.paths import FactoryPaths
from mlops_factory.policy.decide import ActorClaim, OperationRequest, PolicyContext, hash_token, load_policy
from mlops_factory.serving.loader import LoadedCandidate, load_predictor
from mlops_factory.testing import anomaly_demo as anomaly_project

CASE = "anomaly_demo"
REPO = Path(__file__).resolve().parents[2]
LENIENT = {"min_samples": {"positives": 5, "negatives": 5}}  # fixture-sized holdout (12 failures)
DEV_VIEW_KEYS = {
    "schema_version",
    "state",
    "report",
    "candidate",
    "baseline_candidate",
    "verdict",
    "reason_codes",
    "metrics",
    "slices",
    "isolation",
    "evidence_current",
    "evidence_problems",
}


# ----------------------------------------------------------------------------- project fixtures


@dataclass(frozen=True)
class Template:
    root: Path
    baseline: str
    iforest: str
    variants: tuple[str, ...]  # distinct iforest candidates (different source snapshots)


@dataclass(frozen=True)
class Project:
    root: Path
    paths: FactoryPaths
    baseline: str
    iforest: str
    variants: tuple[str, ...]

    @property
    def all(self) -> list[str]:
        return [self.baseline, self.iforest, *self.variants]


@pytest.fixture(scope="module")
def template(tmp_path_factory: pytest.TempPathFactory) -> Template:
    root = anomaly_project.make_project(tmp_path_factory.mktemp("g02"))
    anomaly_project.stage_inputs(root)
    store = anomaly_project.local_store(root)
    anomaly_project.train(root, store)
    kw = {"request_id": "req-freeze", "budget_reservation_id": "res-freeze"}
    baseline = freeze_candidate(root, "baseline", store, **kw).digest
    iforest = freeze_candidate(root, "iforest", store, **kw).digest
    variants = []
    for k in range(6):
        (root / "docs").mkdir(exist_ok=True)
        (root / "docs" / "variant.txt").write_text(f"source variant {k}\n")
        variants.append(freeze_candidate(root, "iforest", store, emit_lineage=False, **kw).digest)
    assert len({baseline, iforest, *variants}) == 8
    return Template(root, baseline, iforest, tuple(variants))


@pytest.fixture()
def project(template: Template, tmp_path: Path) -> Project:
    root = tmp_path / "proj"
    shutil.copytree(template.root, root, symlinks=True)
    with Ledger(FactoryPaths(root).control_db):
        pass  # migrate once before any concurrent writer
    return Project(root, FactoryPaths(root), template.baseline, template.iforest, template.variants)


# ----------------------------------------------------------------------------- helpers


def write_contract(root: Path, version: int, **changes: Any) -> str:
    """A new evaluation contract version in the temporary project (as the evaluation_owner would)."""
    p = root / "contracts" / "cases" / CASE / "evaluation.yaml"
    data = yaml.safe_load(p.read_text())
    data.update(changes, version=version)
    p.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    return load_document(p).content_digest()


def data_contract(root: Path) -> DataContract:
    doc = load_document(root / "contracts" / "cases" / CASE / "data.yaml", expect=DataContract)
    assert isinstance(doc, DataContract)
    return doc


def acceptance_file(paths: FactoryPaths) -> Path:
    return paths.operator / "acceptance" / CASE / "acceptance.parquet"


def record(paths: FactoryPaths, intake_id: str) -> IntakeRecord:
    with Ledger(paths.control_db) as led:
        return Intake(led).get(intake_id)


def intake_records(paths: FactoryPaths) -> list[IntakeRecord]:
    with Ledger(paths.control_db) as led:
        return Intake(led).records()


def stored_reports(paths: FactoryPaths) -> list[Path]:
    return sorted((paths.reports / "evaluation" / "reports").glob("*.json"))


def codes(reasons: Sequence[str]) -> set[str]:
    return {r.split(":", 1)[0] for r in reasons}


Transform = Callable[[list[dict[str, Any]], int], Any]


class Recording:
    """Wraps a real Predictor. Records the field names and batch sizes it receives (never values) and
    can rewrite its outputs to imitate a misbehaving candidate."""

    def __init__(self, inner: Predictor, *, max_batch: int | None = None, transform: Transform | None = None):
        self.inner = inner
        self._info = replace(inner.info, max_batch=max_batch) if max_batch else inner.info
        self.transform = transform
        self.fields: set[str] = set()
        self.batches: list[int] = []

    @property
    def info(self) -> Any:
        return self._info

    def validate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return self.inner.validate(records)

    def predict(self, records: Sequence[Mapping[str, Any]]) -> Any:
        for r in records:
            self.fields.update(r.keys())
        self.batches.append(len(records))
        out = self.inner.predict(records)
        return self.transform(out, len(self.batches) - 1) if self.transform else out

    def warmup(self) -> None:
        self.inner.warmup()


def recording_loader(seen: list[Recording], **kw: Any) -> Callable[[FactoryPaths, str], LoadedCandidate]:
    def load(paths: FactoryPaths, digest: str) -> LoadedCandidate:
        loaded = load_predictor(paths, digest)
        wrapper = Recording(loaded.predictor, **kw)
        seen.append(wrapper)
        return replace(loaded, predictor=wrapper)

    return load


def leaves(value: Any) -> Iterator[Any]:
    if isinstance(value, Mapping):
        for v in value.values():
            yield from leaves(v)
    elif isinstance(value, list | tuple):
        for v in value:
            yield from leaves(v)
    else:
        yield value


def max_list_length(value: Any) -> int:
    if isinstance(value, Mapping):
        return max((max_list_length(v) for v in value.values()), default=0)
    if isinstance(value, list | tuple):
        return max([len(value), *(max_list_length(v) for v in value)])
    return 0


def tamper_bundle(paths: FactoryPaths, digest: str) -> None:
    man = load_candidate(paths, digest)
    model = next(a for a in man.artifacts if a.path.startswith("model/"))
    p = object_dir(paths.objects, bundle_object_digest(man)) / "artifacts" / model.path
    p.chmod(0o644)
    with p.open("ab") as fh:
        fh.write(b"\0swapped")


# ----------------------------------------------------------------------------- G02-S1


def test_metrics_are_recomputed_and_self_reported_scores_are_ignored(project: Project) -> None:
    paths = project.paths

    def claims_every_row(out: list[dict[str, Any]], _batch: int) -> list[dict[str, Any]]:
        # the candidate reports its own decision for every row and a threshold of its choosing
        return [{**o, "review_recommended": True, "threshold": 0.0} for o in out]

    seen: list[Recording] = []
    res = run_acceptance(
        paths,
        project.iforest,
        request_id="req-s1",
        _loader=recording_loader(seen, transform=claims_every_row),
    )
    report = res.report
    metrics = {m.name: m for m in report.metrics}

    # independent recomputation from the stored predictions and the operator's labels
    preds = read_predictions(paths, CASE, report.predictions)
    assert list(preds.columns) == ["row_id", "score"]
    label = data_contract(project.root).label.column
    truth = pd.read_parquet(acceptance_file(paths), columns=["row_id", label])
    truth["row_id"] = truth["row_id"].astype(str)
    joined = preds.astype({"row_id": str}).merge(truth, on="row_id", how="inner", validate="one_to_one")
    covered = len(joined) == len(truth) == len(preds)
    assert covered
    y = joined[label].to_numpy(dtype=int)
    s = joined["score"].to_numpy(dtype=float)
    threshold = float(load_candidate(paths, project.iforest).inference_config["threshold"])
    expected_ap = float(average_precision_score(y, s))
    expected_recall = float(y[s >= threshold].sum() / y.sum())
    assert metrics["average_precision"].value == pytest.approx(expected_ap, abs=1e-12)
    assert metrics["recall_at_alert_rate"].value == pytest.approx(expected_recall, abs=1e-12)
    assert metrics["average_precision"].n == len(truth)
    # had the candidate's own decision been used, every failure would count as caught
    assert expected_recall < 1.0
    assert any(f"frozen threshold {threshold:.4f}" in r for r in report.reasons)
    assert "recomputed" in codes(report.reasons)

    # the stored scores are the frozen model's own scores, not anything the wrapper changed
    feats = [c.name for c in data_contract(project.root).columns if c.role == "feature"]
    frame = pd.read_parquet(acceptance_file(paths), columns=["row_id", *feats])
    records = [
        {c: (str(v) if c == "Type" else float(v)) for c, v in r.items()}
        for r in frame.loc[:, feats].to_dict(orient="records")
    ]
    direct = np.array([o["anomaly_score"] for o in load_frozen(paths, project.iforest).predict(records)])
    order = preds.set_index(preds["row_id"].astype(str)).loc[frame["row_id"].astype(str), "score"].to_numpy()
    same_scores = bool(np.allclose(direct, order, rtol=0, atol=0))
    assert same_scores


# ----------------------------------------------------------------------------- G02-S2


def test_labels_never_reach_the_candidate(project: Project) -> None:
    paths = project.paths
    contract = data_contract(project.root)
    features = {c.name for c in contract.columns if c.role == "feature"}
    hidden = {contract.label.column, contract.row_id, "row_id", *contract.forbidden_features}
    n_rows = len(pd.read_parquet(acceptance_file(paths), columns=["row_id"]))

    seen: list[Recording] = []
    res = run_acceptance(
        paths,
        project.variants[0],
        request_id="req-s2",
        baseline=project.baseline,
        _loader=recording_loader(seen, max_batch=32),
    )
    assert res.report.baseline_candidate == project.baseline
    assert len(seen) == 2  # the candidate and the baseline, each run once
    for wrapper in seen:
        assert wrapper.fields == features
        assert not (wrapper.fields & hidden)
        assert sum(wrapper.batches) == n_rows
        assert max(wrapper.batches) <= 32
        assert len(wrapper.batches) == math.ceil(n_rows / 32)
    # nothing label-like is stored with the predictions
    preds = read_predictions(paths, CASE, res.report.predictions)
    assert set(preds.columns) == {"row_id", "score"}
    assert acceptance.predictions_path(paths, CASE, res.report.predictions).is_relative_to(paths.operator)


def test_missing_rows_or_schema_mismatch_are_refused(project: Project) -> None:
    paths = project.paths

    def drop_last(out: list[dict[str, Any]], _b: int) -> list[dict[str, Any]]:
        return out[:-1]

    def first(change: Callable[[dict[str, Any]], dict[str, Any]]) -> Transform:
        return lambda out, _b: [change(o) if i == 0 else o for i, o in enumerate(out)]

    def rejects(out: list[dict[str, Any]], _b: int) -> Any:
        raise InvalidInput([{"index": 3, "field": "Type", "error": "unknown category"}])

    cases: list[tuple[str, Transform, str]] = [
        ("missing row", drop_last, "coverage"),
        ("rows rejected", rejects, "coverage"),
        ("non-finite score", first(lambda o: {**o, "anomaly_score": float("nan")}), "output_schema"),
        ("score as text", first(lambda o: {**o, "anomaly_score": str(o["anomaly_score"])}), "output_schema"),
        ("field missing", first(lambda o: {k: v for k, v in o.items() if k != "threshold"}), "output_schema"),
        ("self-reported metric", first(lambda o: {**o, "average_precision": 0.99}), "output_schema"),
    ]
    for i, (name, transform, reason) in enumerate(cases):
        candidate = project.variants[i]
        seen: list[Recording] = []
        loader = recording_loader(seen, transform=transform)
        with pytest.raises(EvaluationRefused) as refused:
            run_acceptance(paths, candidate, request_id=f"req-s2b-{i}", _loader=loader)
        assert refused.value.reason == reason, name
        assert len(seen) == 1, name
        rec = next(r for r in intake_records(paths) if r.candidate == candidate)
        assert (rec.state, rec.refusal, rec.report) == ("refused", reason, None), name
        # a resend returns the same refusal and does not query the holdout again
        with pytest.raises(EvaluationRefused) as again:
            run_acceptance(paths, candidate, request_id=f"req-s2b-{i}", _loader=loader)
        assert again.value.reason == reason and len(seen) == 1, name
        view = refusal_view(again.value.reason, candidate=candidate)
        assert view["metrics"] == [] and view["reason_codes"] == [reason]
    assert stored_reports(paths) == []  # never a partial metric

    # a metric of the contract that cannot be computed never lets the candidate pass
    spec = {"name": "ham_false_positive_rate", "direction": "minimize", "unit": "ratio", "definition": "FPR"}
    write_contract(project.root, 3, secondary_metrics=[*_secondaries(project.root), spec], **LENIENT)
    res = run_acceptance(paths, project.iforest, request_id="req-s2c")
    reason_set = codes(res.report.reasons)
    assert "floor_met" in reason_set  # the primary metric alone would have passed
    assert "evidence_missing" in reason_set
    assert res.report.verdict == "inconclusive"
    assert "ham_false_positive_rate" not in {m.name for m in res.report.metrics}


def _secondaries(root: Path) -> list[dict[str, Any]]:
    data = yaml.safe_load((root / "contracts" / "cases" / CASE / "evaluation.yaml").read_text())
    return list(data.get("secondary_metrics", []))


# ----------------------------------------------------------------------------- G02-S3


def test_one_logical_evaluation_per_candidate_and_contract(project: Project) -> None:
    paths = project.paths
    seen: list[Recording] = []
    first = run_acceptance(paths, project.iforest, request_id="req-s3", _loader=recording_loader(seen))
    assert not first.resent and first.attempts == 1
    assert report_path(paths, first.report_digest).is_file()
    assert load_report(paths, first.report_digest) == first.report

    again = run_acceptance(paths, project.iforest, request_id="req-s3", _loader=recording_loader(seen))
    other = run_acceptance(paths, project.iforest, request_id="req-s3-other", _loader=recording_loader(seen))
    for res in (again, other):
        assert res.resent and res.report_digest == first.report_digest and res.intake_id == first.intake_id
    assert len(seen) == 1  # the candidate ran on the holdout once
    assert len(stored_reports(paths)) == 1

    # the report is also in the lineage store, once, and traces through its candidate to raw data
    graph = build_graph(paths)
    assert [n.id for n in graph.find(kind="evaluation")] == [first.report_digest]
    assert first.report.candidate in {n.id for n in graph.parents(first.report_digest)}
    provenance = trace_to_raw(graph, first.report_digest)
    assert provenance.complete
    assert any(first.report.candidate in [n.id for n in path] for path in provenance.paths)

    # the same pair under other terms is a conflict, not a second evaluation
    with pytest.raises(IntakeConflict):
        submit(paths, project.iforest, request_id="req-s3", baseline=project.baseline)

    # concurrent resends of a new pair admit one logical evaluation
    admissions: list[Any] = []
    errors: list[Exception] = []

    def send() -> None:
        try:
            admissions.append(submit(paths, project.variants[0], request_id="req-s3-c"))
        except Exception as exc:  # noqa: BLE001 - surfaced by the assertion below
            errors.append(exc)

    threads = [threading.Thread(target=send) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert sum(a.created for a in admissions) == 1
    assert len({a.record.intake_id for a in admissions}) == 1
    recs = intake_records(paths)
    assert len(recs) == 2
    assert sorted(r.holdout_seq for r in recs) == [1, 2]


# ----------------------------------------------------------------------------- G02-S4


def test_request_and_holdout_limits_survive_recreation(project: Project) -> None:
    paths = project.paths
    a, b, c, d, e, f, g, h = project.all

    def refused(candidate: str, request_id: str) -> str:
        with pytest.raises(EvaluationRefused) as exc:
            submit(paths, candidate, request_id=request_id)
        return exc.value.reason

    first = submit(paths, a, request_id="req-r1")
    submit(paths, b, request_id="req-r1")
    assert refused(c, "req-r1") == "request_limit"

    # concurrent submissions to one request cannot exceed its limit
    results: list[str] = []
    lock = threading.Lock()

    def send(candidate: str) -> None:
        try:
            submit(paths, candidate, request_id="req-r2")
            outcome = "admitted"
        except EvaluationRefused as exc:
            outcome = exc.reason
        with lock:
            results.append(outcome)

    threads = [threading.Thread(target=send, args=(x,)) for x in (c, d, e, f)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results) == ["admitted", "admitted", "request_limit", "request_limit"]

    # recreating the request gives it its own 2, but the holdout keeps counting
    submit(paths, g, request_id="req-r1-recreated")
    submit(paths, h, request_id="req-r1-recreated")
    holdout = first.record.holdout
    assert len([r for r in intake_records(paths) if r.holdout == holdout]) == 6

    # recreating the contract resets neither the request's count nor the holdout's
    write_contract(project.root, 3)
    assert refused(a, "req-r1") == "request_limit"
    submit(paths, a, request_id="req-r3")
    submit(paths, b, request_id="req-r3")  # the same candidates under a new contract are new queries
    submit(paths, c, request_id="req-r4")
    tenth = submit(paths, d, request_id="req-r4")
    assert tenth.record.holdout_seq == 10 and tenth.record.holdout == holdout
    assert refused(e, "req-r5") == "holdout_limit"
    write_contract(project.root, 4)
    assert refused(f, "req-r6") == "holdout_limit"

    recs = intake_records(paths)
    assert len(recs) == 10
    assert sorted(r.holdout_seq for r in recs) == list(range(1, 11))
    per_request: dict[str, int] = {}
    for r in recs:
        per_request[r.request_id] = per_request.get(r.request_id, 0) + 1
    assert max(per_request.values()) == 2
    # an admitted pair is still a resend after the holdout is exhausted (no new query)
    write_contract(project.root, 3)
    assert not submit(paths, a, request_id="req-r3").created
    # the database itself refuses an 11th ordinal even if the application check were bypassed
    with Ledger(paths.control_db) as led, pytest.raises(sqlite3.IntegrityError):
        led.conn.execute(
            "INSERT INTO evaluation_intake(intake_id, candidate, evaluation_contract, case_id, request_id,"
            " holdout, holdout_seq, request_seq, evaluator, inputs_json, state, admitted_at, updated_at)"
            " VALUES ('x', 'c', 'k', 'anomaly_demo', 'req-x', ?, 11, 1, 'e', '{}', 'admitted', 't', 't')",
            (holdout,),
        )


# ----------------------------------------------------------------------------- G02-S5


def test_swapped_candidate_or_changed_contract_is_refused(project: Project) -> None:
    paths = project.paths
    seen: list[Recording] = []
    loader = recording_loader(seen)

    # another digest presented for an admitted evaluation: refused, the admission stays intact
    adm = submit(paths, project.iforest, request_id="req-s5a")
    with pytest.raises(EvaluationRefused) as exc:
        evaluate(paths, adm.record.intake_id, candidate=project.baseline, _loader=loader)
    assert exc.value.reason == "candidate_mismatch"
    assert record(paths, adm.record.intake_id).state == "admitted"

    # the admitted candidate's bundle swapped after intake: refused before it runs
    tamper_bundle(paths, project.iforest)
    with pytest.raises(EvaluationRefused) as exc:
        evaluate(paths, adm.record.intake_id, _loader=loader)
    assert exc.value.reason == "candidate_changed"
    assert record(paths, adm.record.intake_id).state == "refused"
    assert seen == []

    # the bundle swapped while the candidate runs: refused after the run, nothing stored
    def swap_during_run(out: list[dict[str, Any]], _b: int) -> list[dict[str, Any]]:
        tamper_bundle(paths, project.variants[0])
        return out

    with pytest.raises(EvaluationRefused) as exc:
        run_acceptance(
            paths,
            project.variants[0],
            request_id="req-s5b",
            _loader=recording_loader(seen, transform=swap_during_run),
        )
    assert exc.value.reason == "candidate_changed"

    # the evaluation contract changed after intake
    adm = submit(paths, project.variants[1], request_id="req-s5c")
    write_contract(project.root, 3)
    with pytest.raises(EvaluationRefused) as exc:
        evaluate(paths, adm.record.intake_id, _loader=loader)
    assert exc.value.reason == "contract_changed"

    # a protected data contract changed after intake
    adm = submit(paths, project.variants[2], request_id="req-s5d")
    p = project.root / "contracts" / "cases" / CASE / "data.yaml"
    data = yaml.safe_load(p.read_text())
    data["known_limits"] = [*data.get("known_limits", []), "added after intake"]
    p.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    with pytest.raises(EvaluationRefused) as exc:
        evaluate(paths, adm.record.intake_id, _loader=loader)
    assert exc.value.reason == "contract_changed"

    # a candidate frozen under other protected contracts is not admitted at all
    before = len(intake_records(paths))
    with pytest.raises(EvaluationRefused) as exc:
        submit(paths, project.variants[3], request_id="req-s5e")
    assert exc.value.reason == "contract_mismatch"
    assert len(intake_records(paths)) == before
    assert stored_reports(paths) == []
    assert len(seen) == 1  # only the run that was swapped mid-way reached the candidate


# ----------------------------------------------------------------------------- G02-S7


def test_report_states_verdict_isolation_and_holdout_limits(project: Project) -> None:
    paths = project.paths
    # the decided v2 contract: the fixture holdout has fewer failures than its minimum
    inconclusive = run_acceptance(paths, project.iforest, request_id="req-s7a").report
    assert inconclusive.verdict == "inconclusive"
    assert "min_samples" in codes(inconclusive.reasons)
    ap = next(m for m in inconclusive.metrics if m.name == "average_precision")
    assert ap.ci_low is not None and ap.ci_high is not None and ap.ci_high < 1.0

    # contract versions sized for the fixture holdout: one floor below the CI, one above it
    write_contract(project.root, 3, absolute_floor=round(ap.ci_low / 2, 4), **LENIENT)
    passed = run_acceptance(paths, project.iforest, request_id="req-s7b").report
    write_contract(project.root, 4, absolute_floor=round((ap.ci_high + 1.0) / 2, 4), **LENIENT)
    failed = run_acceptance(paths, project.iforest, request_id="req-s7c").report
    assert (passed.verdict, failed.verdict) == ("pass", "fail")
    assert "floor_met" in codes(passed.reasons) and "below_floor" in codes(failed.reasons)

    for k, report in enumerate((inconclusive, passed, failed), start=1):
        assert report.isolation == "native_logical"
        isolation = next(r for r in report.reasons if r.startswith("isolation:"))
        assert "same OS user" in isolation and "not contained" in isolation
        holdout = next(r for r in report.reasons if r.startswith("holdout_reuse:"))
        assert f"evaluation {k} of at most 10" in holdout
        assert "public dataset" in holdout and "overfit" in holdout
        assert report.evaluator.startswith("sha256:") and report.data_manifest.startswith("sha256:")
        assert {s.name for s in report.slices} == {"type_l", "type_m", "type_h"}


# ----------------------------------------------------------------------------- G02-S8


def test_development_view_has_no_row_level_results(project: Project) -> None:
    paths = project.paths
    res = run_acceptance(paths, project.iforest, request_id="req-s8", baseline=project.baseline)
    view = res.development_view(evidence_problems(paths, res.report_digest))
    assert set(view) == DEV_VIEW_KEYS
    assert view["schema_version"] == DEV_VIEW_SCHEMA and view["evidence_current"] is True
    assert view["verdict"] == res.report.verdict
    assert all(re.fullmatch(r"[a-z_]+", c) for c in view["reason_codes"])
    assert all(set(m) == {"name", "value", "ci_low", "ci_high", "n"} for m in view["metrics"])
    assert all(set(s) == {"name", "verdict"} for s in view["slices"])

    frame = pd.read_parquet(acceptance_file(paths), columns=["row_id"])
    row_ids = set(frame["row_id"].astype(str))
    values = list(leaves(view))
    strings = {v for v in values if isinstance(v, str)}
    leaked = len(strings & row_ids)  # a count, so a failure message cannot list row ids
    assert leaked == 0
    assert len(values) < len(row_ids)  # aggregates only: nothing grows with the holdout
    text = json.dumps(view)
    label = data_contract(project.root).label.column
    assert label not in text and res.report.predictions not in text and "reasons" not in view

    # the stored report is aggregate as well: slices carry counts, never rows
    report_doc = json.loads(report_path(paths, res.report_digest).read_text())
    report_strings = {v for v in leaves(report_doc) if isinstance(v, str)}
    leaked = len(report_strings & row_ids)
    assert leaked == 0
    assert max_list_length(report_doc) < 32 and max_list_length(view) < 32  # holdout has 120 rows

    refusal = refusal_view("holdout_limit", candidate=project.iforest)
    assert set(refusal) <= DEV_VIEW_KEYS and refusal["metrics"] == [] and refusal["verdict"] is None


# ----------------------------------------------------------------------------- G02-S9


def _crash_evaluate(root: Path, intake_id: str, point: str) -> int:
    """Run `evaluate` in a child process that dies abruptly (os._exit, no cleanup) at `point`."""
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from mlops_factory.evaluation.acceptance import evaluate\n"
        "from mlops_factory.paths import FactoryPaths\n"
        "evaluate(FactoryPaths(Path(sys.argv[1])), sys.argv[2])\n"
    )
    env = {**os.environ, "FACTORY_CRASH_AT": point, "FACTORY_PROJECT_ROOT": str(root)}
    proc = subprocess.run(
        [sys.executable, "-c", code, str(root), intake_id], env=env, capture_output=True, timeout=300
    )
    return proc.returncode


def test_recovery_rerun_is_not_a_new_query(project: Project) -> None:
    paths = project.paths
    adm = submit(paths, project.iforest, request_id="req-s9")

    # the evaluator process dies after writing the operator copy of the report, before the ledger
    assert _crash_evaluate(project.root, adm.record.intake_id, acceptance.CRASH_BEFORE_COMPLETE) == 137
    crashed = record(paths, adm.record.intake_id)
    assert (crashed.state, crashed.attempts, crashed.report) == ("running", 1, None)
    assert stored_reports(paths) == []  # nothing reached the store the development side reads
    pending = sorted((paths.operator / "evaluations" / CASE / "reports").glob("*.json"))
    assert len(pending) == 1

    # the resend takes over the dead process's lease and recovers the same row: not a new query
    recovered = run_acceptance(paths, project.iforest, request_id="req-s9")
    assert recovered.intake_id == adm.record.intake_id
    assert (recovered.attempts, recovered.resent, recovered.holdout_seq) == (2, False, 1)
    assert recovered.report_digest == "sha256:" + pending[0].stem  # the identical report
    assert [p.name for p in stored_reports(paths)] == [pending[0].name]

    # the process dies after the ledger recorded the report, before it was published
    adm2 = submit(paths, project.variants[0], request_id="req-s9")
    assert _crash_evaluate(project.root, adm2.record.intake_id, acceptance.CRASH_BEFORE_PUBLISH) == 137
    done = record(paths, adm2.record.intake_id)
    assert done.state == "completed" and done.report is not None
    assert not report_path(paths, done.report).exists()
    again = run_acceptance(paths, project.variants[0], request_id="req-s9")  # publishes it
    assert again.resent and again.report_digest == done.report and again.attempts == 1
    assert report_path(paths, done.report).is_file()
    assert evidence_problems(paths, done.report) == []

    recs = intake_records(paths)
    assert [r.holdout_seq for r in recs] == [1, 2]
    assert all(r.state == "completed" for r in recs)
    # each report is in the lineage store once
    evaluations = sorted(n.id for n in build_graph(paths).find(kind="evaluation"))
    assert evaluations == sorted(r.report for r in recs if r.report)
    with Ledger(paths.control_db) as led:
        kinds = [e["kind"] for e in led.events(adm.record.intake_id)]
        assert kinds.count("admitted") == 1 and kinds.count("recovery_rerun") == 1
        assert led.verify_chain() == []


# ----------------------------------------------------------------------------- review regressions
# Independent review of G02 (ADR-0024, the additions at integration): each test reproduces one probe.


def _copy_evaluator(dest: Path) -> Path:
    src = eb.package_root()
    for rel in eb.REQUIRED_MEMBERS:
        (dest / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src / rel, dest / rel)
    return dest


def test_unhashed_or_patched_code_is_refused(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = project.paths
    import mlops_factory.cases.anomaly_demo.predictor as predictor_module

    # P6: a function of the evaluator replaced inside the running process (as an edited, unhashed
    # module imported in the evaluator could do)
    real_gate = acceptance.evaluate_gate

    def relaxed_gate(contract: Any, inputs: Any, **kw: Any) -> GateResult:
        g = real_gate(contract, inputs, **kw)
        return GateResult("pass", ("floor_met: patched",), g.comparisons, g.slices)

    monkeypatch.setattr(acceptance, "evaluate_gate", relaxed_gate)
    with pytest.raises(EvaluationRefused) as exc:
        run_acceptance(paths, project.iforest, request_id="req-p6")
    assert exc.value.reason == "evaluator_changed"
    monkeypatch.undo()

    # P4: the case predictor's code replaced inside the running process
    original = predictor_module.AnomalyPredictor.predict

    def other_scores(self: Any, records: Any) -> Any:
        return original(self, records)

    monkeypatch.setattr(predictor_module.AnomalyPredictor, "predict", other_scores)
    with pytest.raises(EvaluationRefused) as exc:
        run_acceptance(paths, project.iforest, request_id="req-p4")
    assert exc.value.reason == "candidate_code_changed"
    monkeypatch.undo()
    # ... also when the change happens after admission: refused at evaluation, nothing reported
    adm = submit(paths, project.variants[0], request_id="req-p4b")
    monkeypatch.setattr(predictor_module.AnomalyPredictor, "predict", other_scores)
    with pytest.raises(EvaluationRefused) as exc:
        evaluate(paths, adm.record.intake_id)
    assert exc.value.reason == "candidate_code_changed"
    monkeypatch.undo()

    # a candidate whose source snapshot recorded other case code than the code that runs here
    edited = project.root / "src" / "mlops_factory" / "cases" / CASE / "predictor.py"
    edited.write_text(edited.read_text() + "\n# edited before this candidate was frozen\n")
    store = anomaly_project.local_store(project.root)
    other = freeze_candidate(
        project.root,
        "iforest",
        store,
        request_id="req-freeze",
        budget_reservation_id="res",
        emit_lineage=False,
    ).digest
    assert any("predictor.py" in p for p in candidate_code_problems(paths, load_candidate(paths, other)))
    with pytest.raises(EvaluationRefused) as exc:
        submit(paths, other, request_id="req-p4c")
    assert exc.value.reason == "candidate_code_changed"

    assert stored_reports(paths) == []
    assert [r.state for r in intake_records(paths)] == ["refused"]  # only req-p4b was admitted


def test_acceptance_file_changed_while_the_candidate_runs_is_refused(project: Project) -> None:
    paths = project.paths
    current = run_acceptance(paths, project.iforest, request_id="req-p5a")
    assert evidence_problems(paths, current.report_digest) == []

    # every contract the candidate references is re-checked, not only the evaluation contract
    business = project.root / "contracts" / "cases" / CASE / "business.yaml"
    text = business.read_text()
    data = yaml.safe_load(text)
    data["current_method"] = str(data["current_method"]) + " (revised)"
    business.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
    assert codes(evidence_problems(paths, current.report_digest)) == {"contract_changed"}
    business.write_text(text)
    assert evidence_problems(paths, current.report_digest) == []

    # P5: the candidate rewrites the operator's label column while it runs
    label = data_contract(project.root).label.column
    f = acceptance_file(paths)

    def relabel(out: list[dict[str, Any]], _b: int) -> list[dict[str, Any]]:
        frame = pd.read_parquet(f)
        frame[label] = 0
        f.chmod(0o644)
        frame.to_parquet(f, index=False)
        return out

    with pytest.raises(EvaluationRefused) as exc:
        run_acceptance(
            paths, project.variants[0], request_id="req-p5b", _loader=recording_loader([], transform=relabel)
        )
    assert exc.value.reason == "holdout_changed"
    assert len(stored_reports(paths)) == 1
    # the earlier report was not computed on the acceptance file that is there now
    assert "holdout_changed" in codes(evidence_problems(paths, current.report_digest))


def test_test_hooks_never_yield_current_evidence(project: Project, tmp_path: Path) -> None:
    paths = project.paths
    assert "loader" not in inspect.signature(run_acceptance).parameters  # a private test hook now
    hooked = run_acceptance(paths, project.iforest, request_id="req-h1", _loader=recording_loader([]))
    assert "test_hook" in codes(hooked.report.reasons)
    assert "non_default_loader" in codes(evidence_problems(paths, hooked.report_digest))

    pkg = _copy_evaluator(tmp_path / "pkg")  # identical content: same digest, another root
    assert eb.evaluator_digest(pkg) == eb.evaluator_digest()
    copied = run_acceptance(paths, project.variants[0], request_id="req-h2", evaluator_root=pkg)
    assert "test_hook" in codes(copied.report.reasons)
    assert "non_default_evaluator" in codes(evidence_problems(paths, copied.report_digest))

    plain = run_acceptance(paths, project.variants[1], request_id="req-h3")
    assert "test_hook" not in codes(plain.report.reasons)
    assert evidence_problems(paths, plain.report_digest) == []
    assert "non_default_evaluator" in codes(evidence_problems(paths, plain.report_digest, evaluator_root=pkg))


def test_request_ids_and_the_holdout_evaluator_pin(project: Project, tmp_path: Path) -> None:
    paths = project.paths
    for rid in ("REQ-V", "req-v ", " req-v", "req v", ""):
        with pytest.raises(EvaluationRefused) as exc:
            submit(paths, project.iforest, request_id=rid)
        assert exc.value.reason == "invalid_request_id", repr(rid)
    assert intake_records(paths) == []

    # a request the W01 ledger knows must be for this case and frozen
    with Ledger(paths.control_db) as led:
        led.create_request("req-w01", CASE, actor="operator")
        led.create_request("req-other-case", "fraud_demo", actor="operator")
    for rid, reason in (("req-w01", "request_state"), ("req-other-case", "request_mismatch")):
        with pytest.raises(EvaluationRefused) as exc:
            submit(paths, project.iforest, request_id=rid)
        assert exc.value.reason == reason
    with Ledger(paths.control_db) as led:
        v = led.request_state("req-w01")[1]
        v = led.transition_request("req-w01", "Exploring", expected_version=v, actor="controller", reason="t")
        led.transition_request("req-w01", "Frozen", expected_version=v, actor="controller", reason="t")
    first = run_acceptance(paths, project.iforest, request_id="req-w01")
    rec = record(paths, first.intake_id)
    assert rec.inputs["request_registered"] is True
    with Ledger(paths.control_db) as led:
        pin = Intake(led).pin(rec.holdout)
    assert pin is not None and pin.evaluator == first.report.evaluator

    # P3: an edited evaluator under a fresh request id is refused (the pin is per holdout)
    pkg = _copy_evaluator(tmp_path / "pkg")
    gate = pkg / "evaluation" / "gate.py"
    gate.write_text(gate.read_text().replace("if rel.low >= 0:", "if True:"))
    edited = eb.export_bundle(paths, pkg)
    with pytest.raises(EvaluationRefused) as exc:
        submit(paths, project.variants[0], request_id="req-fresh", evaluator_root=pkg)
    assert exc.value.reason == "evaluator_changed"

    # re-pinning is the evaluation_owner's change_evaluator decision, never the agent's
    tokens = {
        "claude": (hash_token("agent-token"), Role.agent),
        "owner": (hash_token("owner-token"), Role.evaluation_owner),
    }
    ctx = PolicyContext(policy=load_policy(REPO), autonomy=None, now=datetime.now(UTC), token_hashes=tokens)
    evidence = {"holdout": rec.holdout, "evaluator": edited, "new_version_and_acceptance": True}
    owner = ActorClaim("owner", Role.evaluation_owner, "owner-token")
    denied = [
        OperationRequest(
            "change_evaluator", ActorClaim("claude", Role.agent, "agent-token"), CASE, evidence=evidence
        ),
        OperationRequest(
            "change_evaluator", owner, CASE, evidence={**evidence, "new_version_and_acceptance": None}
        ),
        OperationRequest(
            "change_evaluator", ActorClaim("owner", Role.evaluation_owner, "wrong"), CASE, evidence=evidence
        ),
        OperationRequest(
            "change_evaluator", owner, CASE, evidence={**evidence, "holdout": "sha256:" + "0" * 64}
        ),
    ]
    for req in denied:
        with pytest.raises(EvaluationRefused) as exc:
            repin_evaluator(paths, holdout=rec.holdout, evaluator=edited, request=req, context=ctx)
        assert exc.value.reason == "repin_denied"
    with Ledger(paths.control_db) as led:
        assert Intake(led).pin(rec.holdout) == pin
    allowed = OperationRequest("change_evaluator", owner, CASE, evidence=evidence)
    assert (
        repin_evaluator(paths, holdout=rec.holdout, evaluator=edited, request=allowed, context=ctx).evaluator
        == edited
    )
    assert submit(paths, project.variants[0], request_id="req-fresh", evaluator_root=pkg).created
    # the report judged under the previous pin is no longer current evidence
    assert "evaluator_changed" in codes(evidence_problems(paths, first.report_digest))
    with Ledger(paths.control_db) as led:
        kinds = [e["kind"] for e in led.events(rec.holdout)]
        assert led.verify_chain() == []
    assert kinds.count("evaluator_pinned") == 1 and kinds.count("evaluator_repinned") == 1
    assert kinds.count("evaluator_repin_denied") == len(denied)


def test_concurrent_evaluations_run_the_candidate_once(project: Project) -> None:
    paths = project.paths
    adm = submit(paths, project.iforest, request_id="req-c")
    seen: list[Recording] = []
    running = threading.Event()

    def slow(out: list[dict[str, Any]], _b: int) -> list[dict[str, Any]]:
        running.set()
        time.sleep(1.0)
        return out

    results: list[Any] = []
    refusals: list[str] = []

    def go() -> None:
        try:
            results.append(
                evaluate(paths, adm.record.intake_id, _loader=recording_loader(seen, transform=slow))
            )
        except EvaluationRefused as exc:
            refusals.append(exc.reason)

    first = threading.Thread(target=go)
    first.start()
    assert running.wait(120)
    second = threading.Thread(target=go)
    second.start()
    second.join()
    first.join()
    assert refusals == ["in_progress"] and len(results) == 1 and len(seen) == 1
    done = record(paths, adm.record.intake_id)
    assert (done.state, done.attempts) == ("completed", 1)
    with Ledger(paths.control_db) as led:
        assert "recovery_rerun" not in [e["kind"] for e in led.events(adm.record.intake_id)]

    # a failure of the evaluator itself (the operator area is not writable) leaves the evaluation
    # running and recoverable, but at most MAX_ATTEMPTS times
    adm2 = submit(paths, project.baseline, request_id="req-c")
    reports_dir = paths.operator / "evaluations" / CASE / "reports"
    reports_dir.chmod(0o500)
    try:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            with pytest.raises(PermissionError):
                evaluate(paths, adm2.record.intake_id)
            rec = record(paths, adm2.record.intake_id)
            assert (rec.state, rec.attempts) == ("running", attempt)
    finally:
        reports_dir.chmod(0o755)
    with pytest.raises(EvaluationRefused) as exc:
        evaluate(paths, adm2.record.intake_id)
    assert exc.value.reason == "attempts_exhausted"
    assert record(paths, adm2.record.intake_id).state == "refused"
