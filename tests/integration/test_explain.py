"""E01-S2..S7: explanations through the Predictor, faithfulness checks, the anomaly report and local
explanations of a frozen fixture candidate, attachment, budgets, and the trust boundary.

The anomaly project is a temporary copy built from synthetic fixture readings (`testing.anomaly`):
structure checks only, never performance evidence. Synthetic predictors with known behaviour are
plain functions behind the Predictor protocol.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import math
import shutil
import stat
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError

from mlops_factory.canonical import digest_bytes, digest_file, digest_json
from mlops_factory.cases.anomaly_demo import features as ft
from mlops_factory.cases.anomaly_demo.candidate import freeze_candidate
from mlops_factory.contracts.contracts import MinSamples
from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.evaluation.bootstrap import ClusterSampler
from mlops_factory.explain import report as report_mod
from mlops_factory.explain.checks import check_faithfulness, shortcut_warnings
from mlops_factory.explain.contracts import CHECK_NAMES, LIMITATIONS, ExplanationReport, shortcut_messages
from mlops_factory.explain.importance import contribution_summary, permutation_importance
from mlops_factory.explain.report import (
    build_report,
    explain_candidate,
    explain_local,
    explain_requests,
    reproduces,
)
from mlops_factory.explain.scoring import (
    MAX_LOCAL_EVALUATIONS,
    MAX_LOCAL_RECORDS,
    MAX_REPORT_EVALUATIONS,
    BudgetExceeded,
    CallBudget,
    Evaluator,
    ExplanationError,
    LocalBudget,
    ReportBudget,
    check_inputs,
    field_score,
)
from mlops_factory.explain.shapley import Attribution, Game, ShapleyExplainer
from mlops_factory.explain.source import PACKAGE_DIR, ExplainerSourceError, explainer_digest, explainer_files
from mlops_factory.explain.store import ReportStoreError, attach_report, load_report, reports_for
from mlops_factory.explain.units import FieldUnit, FieldUnits, request_digest
from mlops_factory.interfaces.predictor import InvalidInput, Predictor, PredictorInfo
from mlops_factory.lineage.docs import DocStore
from mlops_factory.lineage.freeze import bundle_object_digest, require_intact, verify_candidate
from mlops_factory.objects import object_dir
from mlops_factory.paths import FactoryPaths
from mlops_factory.serving.loader import load_predictor
from mlops_factory.testing import anomaly_demo as anomaly_project

SCORE = field_score("score")
ROOT = Path(__file__).resolve().parents[2]


# ----------------------------------------------------------------------------- synthetic predictors


class FnPredictor:
    """Predictor protocol around a function of named float inputs (a control, not a model)."""

    def __init__(self, names: Sequence[str], fn: Callable[[dict[str, float]], float], max_batch: int = 64):
        self.names = tuple(names)
        self.fn = fn
        self.batches: list[int] = []
        self._info = PredictorInfo(
            case="anomaly_demo",
            candidate="sha256:" + "a" * 64,
            model_id="synthetic",
            model_version=1,
            input_schema="sha256:" + "b" * 64,
            output_schema="sha256:" + "c" * 64,
            preprocess_version="synthetic-1",
            max_batch=max_batch,
        )

    @property
    def info(self) -> PredictorInfo:
        return self._info

    def validate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        if len(records) > self._info.max_batch:
            raise InvalidInput([{"index": -1, "field": "*", "error": "too many records"}])
        return [{n: float(r[n]) for n in self.names} for r in records]

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        rows = self.validate(records)
        self.batches.append(len(rows))
        return [{"score": float(self.fn(r))} for r in rows]

    def warmup(self) -> None:
        return None


class Counting:
    """Wraps a real predictor, counts predict calls, optionally with a smaller max_batch."""

    def __init__(self, inner: Predictor, max_batch: int | None = None) -> None:
        self.inner = inner
        self._info = dataclasses.replace(inner.info, max_batch=max_batch or inner.info.max_batch)
        self.calls: list[int] = []

    @property
    def info(self) -> PredictorInfo:
        return self._info

    def validate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return self.inner.validate(records)

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        assert len(records) <= self._info.max_batch
        self.calls.append(len(records))
        return self.inner.predict(records)

    def warmup(self) -> None:
        self.inner.warmup()


def _field_units(names: Sequence[str], ref: Mapping[str, float]) -> FieldUnits:
    return FieldUnits("synthetic/1", tuple(FieldUnit(n, (n,), {n: ref[n]}, "test median") for n in names))


def _gaussian_requests(names: Sequence[str], n: int, seed: int) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    data = rng.normal(size=(n, len(names)))
    return [{name: float(v) for name, v in zip(names, row, strict=True)} for row in data]


# ----------------------------------------------------------------------------- anomaly fixture


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    root = anomaly_project.make_project(tmp_path_factory.mktemp("explain"))
    anomaly_project.stage_inputs(root)
    store = anomaly_project.local_store(root)
    anomaly_project.train(root, store)
    out: dict[str, Any] = {"root": root, "paths": FactoryPaths(root)}
    for model in ("iforest", "baseline"):
        fc = freeze_candidate(root, model, store, request_id="req-e01", budget_reservation_id="res-e01")
        out[model] = fc.digest
        out[f"{model}_manifest"] = fc.manifest
    dev = pd.read_parquet(out["paths"].data / "splits" / "anomaly_demo" / "dev.parquet")
    out["dev"] = dev
    out["records"] = [
        {c: (str(v) if c == ft.TYPE_COLUMN else float(v)) for c, v in row.items()}
        for row in dev.loc[:, list(ft.INPUT_COLUMNS)].to_dict(orient="records")
    ]
    return out


@pytest.fixture(scope="module")
def iforest_report(project: dict[str, Any]) -> ExplanationReport:
    return build_report(project["paths"], project["iforest"])


def _expected_references(dev: pd.DataFrame) -> dict[str, Any]:
    """Independent computation of the anomaly references: dev median, and the mode of Type."""
    out: dict[str, Any] = {}
    for c in ft.INPUT_COLUMNS:
        if c == ft.TYPE_COLUMN:
            counts = dev[c].astype(str).value_counts()
            out[c] = sorted(v for v, n in counts.items() if n == counts.max())[0]
        else:
            out[c] = float(np.median(dev[c].to_numpy(dtype=float)))
    return out


# ----------------------------------------------------------------------------- E01-S2


def test_permutation_importance_finds_the_unit_the_model_uses() -> None:
    names = ("x0", "x1", "x2", "x3")
    requests = _gaussian_requests(names, 400, seed=11)
    noise = np.random.default_rng(12).normal(scale=0.5, size=len(requests))
    y = np.array([int(r["x2"] + e > 1.0) for r, e in zip(requests, noise, strict=True)])
    assert 30 < y.sum() < 200
    units = _field_units(names, dict.fromkeys(names, 0.0))
    only_x2 = FnPredictor(names, lambda r: r["x2"], max_batch=64)
    budget = CallBudget(10**6)
    pi = permutation_importance(
        Evaluator(only_x2, SCORE, budget),
        units,
        requests,
        y,
        metric="average_precision",
        seed=3,
        repeats=3,
        resamples=400,
    )
    by = {u.unit: u.interval for u in pi.units}
    # the primary metric of the unpermuted scores, and a clear drop with a CI above 0 for the used unit
    assert pi.metric == "average_precision" and pi.direction == "maximize"
    assert pi.value is not None and pi.value > 0.6
    assert by["x2"].value is not None and by["x2"].value > 0.3
    assert by["x2"].ok and by["x2"].low is not None and by["x2"].low > 0.1
    assert by["x2"].level == 0.95 and by["x2"].resamples == 400
    # units the model never reads: permuting them changes nothing, exactly
    for u in ("x0", "x1", "x3"):
        assert by[u].value == 0.0 and by[u].low == 0.0 and by[u].high == 0.0
    assert max(by, key=lambda u: by[u].value or 0.0) == "x2"
    # through the Predictor: n * (1 + units * repeats) evaluations, every call within max_batch
    assert budget.evaluations == 400 * (1 + 4 * 3)
    assert max(only_x2.batches) <= 64 and sum(only_x2.batches) == budget.evaluations
    # the dominant unit is flagged for people (a warning, not a verdict)
    attrs = ShapleyExplainer().explain(
        [Game(units, r, Evaluator(only_x2, SCORE, CallBudget(10**6))) for r in requests[:50]]
    )
    summary = contribution_summary(attrs)
    assert {s.unit: s.share_of_abs for s in summary}["x2"] == 1.0
    warnings = shortcut_warnings(summary, pi)
    assert len(warnings) == 2 and all("'x2'" in w and "not a verdict" in w for w in warnings)

    # a metric to minimize (MAE) is oriented so that a positive importance still means "worse"
    target = np.array([3.0 * r["x1"] for r in requests])
    reg = FnPredictor(names, lambda r: 3.0 * r["x1"] + 0.1 * r["x3"])
    mae = permutation_importance(
        Evaluator(reg, SCORE, CallBudget(10**6)), units, requests, target, metric="mae", seed=0, resamples=200
    )
    m = {u.unit: u.interval for u in mae.units}
    assert mae.direction == "minimize" and m["x1"].low is not None and m["x1"].low > 1.0
    # x3 only shifts the errors by 0.1 * x3; a permutation reorders the same errors, so the MAE of the
    # sample is unchanged: no importance, as for the unused x0
    assert m["x3"].value is not None and abs(m["x3"].value) < 1e-12 and m["x0"].value == 0.0


# ----------------------------------------------------------------------------- E01-S3


@dataclasses.dataclass(frozen=True)
class RandomExplainer:
    """Control: contributions drawn at random (deterministic per request), ignoring the model."""

    @property
    def name(self) -> str:
        return "random-control"

    def explain(self, games: Sequence[Game]) -> list[Attribution]:
        out = []
        for g in games:
            rng = np.random.default_rng(int(g.digest[7:23], 16))
            fx, f0 = g.value(g.full), g.value(0)
            out.append(Attribution(g.names, rng.normal(size=g.k), fx, f0, "random-control"))
        return out


@dataclasses.dataclass(frozen=True)
class InputOnlyExplainer:
    """Control: 'contribution' = distance of each input from its reference, whatever the model does."""

    @property
    def name(self) -> str:
        return "input-only-control"

    def explain(self, games: Sequence[Game]) -> list[Attribution]:
        out = []
        for g in games:
            ref = g.units.compose(g.request, 0)
            values = np.array([g.request[n] - ref[n] for n in g.names], dtype=float)
            out.append(Attribution(g.names, values, g.value(g.full), g.value(0), "input-only-control"))
        return out


@dataclasses.dataclass(frozen=True)
class FixedRankingExplainer:
    """Control: one fixed ranking for every row (the true *global* order of the units), times the sign
    of f(x) - f(reference). Only the sign depends on the row; the magnitudes ignore the model."""

    magnitudes: tuple[float, ...]

    @property
    def name(self) -> str:
        return "fixed-ranking-control"

    def explain(self, games: Sequence[Game]) -> list[Attribution]:
        out = []
        for g in games:
            fx, f0 = g.value(g.full), g.value(0)
            values = float(np.sign(fx - f0)) * np.array(self.magnitudes)
            out.append(Attribution(g.names, values, fx, f0, "fixed-ranking-control"))
        return out


@dataclasses.dataclass(frozen=True)
class UniformExplainer:
    """Control: f(x) - f(reference) split evenly over the units. Complete (and claiming to be sampled
    Shapley), but it ranks nothing: only a tie-break could order its units."""

    @property
    def name(self) -> str:
        return "uniform-control"

    def explain(self, games: Sequence[Game]) -> list[Attribution]:
        out = []
        for g in games:
            fx, f0 = g.value(g.full), g.value(0)
            out.append(Attribution(g.names, np.full(g.k, (fx - f0) / g.k), fx, f0, "sampled_shapley"))
        return out


def test_faithfulness_checks_separate_true_and_scrambled_explanations() -> None:
    names = ("a", "b", "c", "d", "e")
    # the importance order (b, d, e, c, a) is not the unit index order, so no index tie-break can help
    weights = {"a": 0.3, "b": 6.0, "c": 0.75, "d": 3.0, "e": 1.5}
    requests = _gaussian_requests(names, 200, seed=5)
    units = _field_units(names, dict.fromkeys(names, 0.0))
    additive = FnPredictor(names, lambda r: sum(weights[n] * r[n] for n in names))
    interaction = FnPredictor(names, lambda r: 0.3 * r["a"] + 6 * r["b"] * r["c"] + 3 * r["d"] + 1.5 * r["e"])
    enough = MinSamples(positives=50, negatives=50)

    def run(
        explainer: Any, reqs: Sequence[dict[str, float]], pos: int, neg: int, model: Predictor = additive
    ) -> Any:
        return check_faithfulness(
            explainer,
            model,
            units,
            reqs,
            score=SCORE,
            score_fields=("score",),
            budget=CallBudget(10**6),
            seed=0,
            positives=pos,
            negatives=neg,
            min_samples=enough,
            resamples=500,
        )

    true = run(ShapleyExplainer(seed=0), requests, 80, 120)
    checks = {c.name: c for c in true.checks}
    assert set(checks) == set(CHECK_NAMES)
    assert true.status == "faithful", true.reasons
    assert checks["deletion"].status == "pass" and checks["deletion"].ci_low is not None
    assert checks["deletion"].ci_low > 0.0
    assert checks["model_randomization"].status == "pass"
    assert checks["model_randomization"].ci_high is not None and checks["model_randomization"].ci_high < 0.5
    assert checks["completeness"].status == "pass" and checks["dummy"].status == "pass"
    assert checks["stability"].status == "pass" and checks["sample"].status == "pass"

    # random contributions do not order the units: the deletion test fails
    rnd = run(RandomExplainer(), requests, 80, 120)
    rchecks = {c.name: c for c in rnd.checks}
    assert rnd.status == "unfaithful"
    assert rchecks["deletion"].status == "fail"
    assert rchecks["completeness"].status == "not_applicable"
    assert any(r.startswith("deletion fail") for r in rnd.reasons)

    # an explanation that does not change when the outputs are scrambled fails the sanity check
    blind = run(InputOnlyExplainer(), requests, 80, 120)
    bchecks = {c.name: c for c in blind.checks}
    assert blind.status == "unfaithful"
    assert bchecks["model_randomization"].status == "fail"
    assert bchecks["model_randomization"].ci_low is not None and bchecks["model_randomization"].ci_low >= 0.5
    assert bchecks["dummy"].status == "fail"  # it gives non-zero values to a constant model too

    # the true Shapley values of an interaction model are faithful too
    inter = run(ShapleyExplainer(seed=0), requests, 80, 120, interaction)
    assert inter.status == "faithful", inter.reasons

    # a fixed global ranking times the row's sign: the deletion order is right on average, but its
    # magnitudes do not change when the outputs are scrambled -> the |phi| rank correlation is 1
    global_order = tuple(weights[n] for n in names)
    for model in (additive, interaction):
        fixed = run(FixedRankingExplainer(global_order), requests, 80, 120, model)
        fchecks = {c.name: c for c in fixed.checks}
        assert fixed.status == "unfaithful"
        assert fchecks["model_randomization"].status == "fail"
        assert (
            fchecks["model_randomization"].ci_low is not None and fchecks["model_randomization"].ci_low >= 0.5
        )

    # an even split ranks nothing: ties are broken at random (not by unit index), so deletion fails
    uniform = run(UniformExplainer(), requests, 80, 120)
    uchecks = {c.name: c for c in uniform.checks}
    assert uniform.status == "unfaithful"
    assert uchecks["completeness"].status == "pass"  # complete, yet unfaithful
    assert uchecks["deletion"].status == "fail"
    # ... also when the weights follow the unit index (where an index tie-break passed it, review of E01)
    ordered = {"a": 6.0, "b": 3.0, "c": 1.5, "d": 0.75, "e": 0.3}
    index_model = FnPredictor(names, lambda r: sum(ordered[n] * r[n] for n in names))
    assert run(UniformExplainer(), requests, 80, 120, index_model).checks[2].status == "fail"

    # too few rows / positives: inconclusive, never faithful
    small = run(ShapleyExplainer(seed=0), requests[:12], 3, 9)
    schecks = {c.name: c for c in small.checks}
    assert small.status == "inconclusive"
    assert schecks["sample"].status == "inconclusive"
    assert "positives" in schecks["sample"].detail and "12 rows < 30" in schecks["sample"].detail


# ----------------------------------------------------------------------------- E01-S4


def test_anomaly_report_is_complete_and_deterministic(
    project: dict[str, Any], iforest_report: ExplanationReport
) -> None:
    paths: FactoryPaths = project["paths"]
    man: CandidateManifest = project["iforest_manifest"]
    dev: pd.DataFrame = project["dev"]
    r = iforest_report
    # what was explained, with which code, units, data and seed
    assert r.schema_version == "factory.explanation.report/v1"
    assert r.candidate == project["iforest"] == man.content_digest()
    assert (r.case, r.model_id) == ("anomaly_demo", "iforest")
    assert r.explainer == explainer_digest()
    assert r.split_manifest == man.split_manifest
    assert r.data_contract == man.contracts["data"]
    assert r.unit_set == "anomaly-inputs/1"
    refs = _expected_references(dev)
    assert [(u.unit, u.value) for u in r.unit_references] == [(c, refs[c]) for c in ft.INPUT_COLUMNS]
    assert [u.rule for u in r.unit_references] == ["dev mode"] + ["dev median"] * 5
    expected_units = {
        "unit_set": "anomaly-inputs/1",
        "kind": "field_units",
        "units": [
            {
                "name": c,
                "fields": [c],
                "reference": {c: refs[c]},
                "rule": "dev mode" if c == "Type" else "dev median",
            }
            for c in ft.INPUT_COLUMNS
        ],
    }
    assert r.units == digest_json(expected_units)
    dev_file = paths.data / "splits" / "anomaly_demo" / "dev.parquet"
    assert r.sample.file == digest_file(dev_file)
    # lite profile: up to 200 rows; the fixture's dev split has fewer, so every row is used
    assert r.profile == "lite" and r.seed == 0
    assert r.sample.available_rows == len(dev) == r.sample.rows
    assert r.sample.row_ids == digest_json(sorted(dev["row_id"].astype(str)))
    assert r.sample.positives == int(dev["Machine failure"].sum())
    assert r.sample.negatives == len(dev) - r.sample.positives
    # methods and results
    methods = {m.name: m for m in r.methods}
    assert methods["exact_shapley"].params["coalitions"] == 64
    assert methods["permutation_importance"].params["repeats"] == 3
    assert r.metric.name == "average_precision" and r.metric.value is not None
    assert [u.unit for u in r.importance] == list(ft.INPUT_COLUMNS)
    for u in r.importance:
        iv = u.permutation_importance
        assert iv.level == 0.95 and iv.method == "paired_bootstrap" and iv.resamples == 1000
        assert iv.value is not None
        assert iv.reason is not None or (
            iv.ci_low is not None and iv.ci_high is not None and iv.ci_low <= iv.ci_high
        )
        assert 0.0 <= u.positive_share + u.negative_share <= 1.0
    assert math.isclose(sum(u.share_of_abs_contribution for u in r.importance), 1.0, rel_tol=1e-9)
    # checks and the derived status: 11 dev failures < min_samples 50 -> inconclusive, with the reason
    checks = {c.name: c for c in r.checks}
    assert set(checks) == set(CHECK_NAMES)
    assert checks["completeness"].status == "pass" and checks["dummy"].status == "pass"
    assert checks["sample"].status == "inconclusive"
    assert r.status == "inconclusive"
    assert any("positives < min_samples 50" in reason for reason in r.reasons)
    with pytest.raises(ValidationError, match="does not follow from the checks"):
        ExplanationReport.model_validate({**r.model_dump(), "status": "faithful"})
    assert r.calls.evaluations <= r.calls.planned_evaluations <= r.calls.max_evaluations
    assert r.calls.max_batch == 256 and r.calls.batches >= math.ceil(r.calls.evaluations / 256)
    assert r.limitations == list(LIMITATIONS)

    # the same inputs give the same document; another seed is another document
    again = build_report(paths, project["iforest"])
    assert again.content_digest() == r.content_digest()
    other = build_report(paths, project["iforest"], seed=1)
    assert other.seed == 1 and other.content_digest() != r.content_digest()
    # another model of the case is explained with the same units and references
    base = build_report(paths, project["baseline"])
    assert base.candidate == project["baseline"] and base.model_id == "robust-distance"
    assert base.units == r.units and base.sample.row_ids == r.sample.row_ids


def test_anomaly_local_explanation_sums_to_the_score_change(
    project: dict[str, Any], iforest_report: ExplanationReport
) -> None:
    paths: FactoryPaths = project["paths"]
    extreme = {**project["records"][0], "Torque [Nm]": 75.0, "Tool wear [min]": 240.0, "Type": "H"}
    records = [*project["records"][:3], extreme]
    locs = explain_local(paths, project["iforest"], records)
    assert len(locs) == len(records)
    predictor = load_predictor(paths, project["iforest"]).predictor
    refs = {u.unit: u.value for u in iforest_report.unit_references}
    reference_out = predictor.predict([refs])[0]
    for rec, loc in zip(records, locs, strict=True):
        out = predictor.predict([rec])[0]
        assert loc.candidate == project["iforest"] and loc.model_id == "iforest"
        assert loc.method.name == "exact_shapley" and loc.evaluations == 64
        assert loc.units == iforest_report.units and loc.explainer == iforest_report.explainer
        assert loc.input == request_digest(predictor.validate([rec])[0])
        assert loc.prediction == out["anomaly_score"] and loc.threshold == out["threshold"]
        assert loc.reference_prediction == reference_out["anomaly_score"]
        total = math.fsum(c.contribution for c in loc.contributions)
        assert abs(total - (loc.prediction - loc.reference_prediction)) <= 1e-9
        assert abs(loc.completeness_residual) <= 1e-9 and not loc.truncated
        for c in loc.contributions:  # ablation and the counterfactual cue, recomputed directly
            without = predictor.predict([{**rec, c.unit: refs[c.unit]}])[0]["anomaly_score"]
            assert c.ablation is not None and abs(c.ablation - (out["anomaly_score"] - without)) <= 1e-12
            t = out["threshold"]
            assert c.crosses_threshold == ((out["anomaly_score"] >= t) != (without >= t))
    # deterministic: the same requests and seed give the same documents
    again = explain_local(paths, project["iforest"], records)
    assert [a.content_digest() for a in again] == [b.content_digest() for b in locs]
    # the same input checks as inference
    with pytest.raises(InvalidInput):
        explain_local(paths, project["iforest"], [{**records[0], "Type": "Z"}])


# ----------------------------------------------------------------------------- E01-S5


def _bundle_state(paths: FactoryPaths, man: CandidateManifest) -> dict[str, str]:
    base = object_dir(paths.objects, bundle_object_digest(man))
    return {p.relative_to(base).as_posix(): digest_file(p) for p in sorted(base.rglob("*")) if p.is_file()}


def test_report_is_attached_without_changing_the_candidate(project: dict[str, Any]) -> None:
    paths: FactoryPaths = project["paths"]
    digest = project["iforest"]
    man: CandidateManifest = project["iforest_manifest"]
    before_bundle = _bundle_state(paths, man)
    before_docs = sorted(str(p.relative_to(paths.lineage)) for p in paths.lineage.rglob("*.json"))
    assert verify_candidate(paths, digest).ok

    report, att = explain_candidate(paths, digest, seed=7)
    assert att.created and att.report == report.content_digest() and att.candidate == digest
    assert (
        att.path
        == paths.reports / "explanations" / "anomaly_demo" / f"{att.report.removeprefix('sha256:')}.json"
    )
    assert digest_bytes(att.path.read_bytes()) == att.report  # content-addressed
    assert not att.path.stat().st_mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH)  # write-once
    # the candidate, its bundle and its lineage documents are unchanged
    assert require_intact(paths, digest).content_digest() == digest
    assert _bundle_state(paths, man) == before_bundle
    assert verify_candidate(paths, digest).ok
    # the report schema is registered (contracts/registry.py), so exactly one lineage document is
    # added: the report itself, which every later DocStore read parses back (orchestrator, E01)
    assert att.lineage_doc
    after_docs = sorted(str(p.relative_to(paths.lineage)) for p in paths.lineage.rglob("*.json"))
    assert set(before_docs) <= set(after_docs) and len(after_docs) == len(before_docs) + 1
    parsed = dict(DocStore.for_paths(paths).iter())
    assert parsed[att.report] == report and all(parsed)
    assert load_predictor(paths, digest).candidate == digest
    # found again from the candidate; loading re-hashes it
    assert load_report(paths, att.report) == report
    assert att.report in reports_for(paths, digest)
    assert reports_for(paths, project["baseline"]) == []

    # idempotent: the same inputs give the same report, stored once
    again, att2 = explain_candidate(paths, digest, seed=7)
    assert again == report and att2.report == att.report and not att2.created
    assert _bundle_state(paths, man) == before_bundle

    # a report that names a candidate that is not frozen here is refused
    stray = report.model_copy(update={"candidate": "sha256:" + "9" * 64})
    with pytest.raises(ReportStoreError, match="cannot attach"):
        attach_report(paths, stray)
    wrong_model = report.model_copy(update={"model_id": "robust-distance"})
    with pytest.raises(ReportStoreError, match="describes"):
        attach_report(paths, wrong_model)
    # every reference is recomputed before attaching: a report naming other inputs is refused
    fake = "sha256:" + "7" * 64
    forged = {
        "split_manifest": fake,
        "data_contract": fake,
        "evaluation_contract": fake,
        "explainer": fake,
        "units": fake,
        "sample": report.sample.model_copy(update={"file": fake}),
        "unit_references": [
            report.unit_references[0].model_copy(update={"value": "H"}),
            *report.unit_references[1:],
        ],
    }
    for field, value in forged.items():
        with pytest.raises(ReportStoreError, match="references do not match"):
            attach_report(paths, report.model_copy(update={field: value}))
    for field, value in {"row_ids": fake, "positives": 50, "rows": 100}.items():
        with pytest.raises(ReportStoreError, match=rf"sample\.{field}"):
            attach_report(
                paths, report.model_copy(update={"sample": report.sample.model_copy(update={field: value})})
            )
    assert reports_for(paths, digest) == [att.report]  # nothing forged was stored

    # an honest report reproduces with the same digest from the parameters it records
    assert reproduces(paths, report)


# ----------------------------------------------------------------------------- E01-S6


def _walk(value: Any) -> tuple[list[str], list[float], list[int]]:
    strings: list[str] = []
    floats: list[float] = []
    lengths: list[int] = []

    def go(v: Any) -> None:
        if isinstance(v, str):
            strings.append(v)
        elif isinstance(v, bool) or v is None:
            return
        elif isinstance(v, float):
            floats.append(v)
        elif isinstance(v, dict):
            for k, x in v.items():
                strings.append(k)
                go(x)
        elif isinstance(v, list):
            lengths.append(len(v))
            for x in v:
                go(x)

    go(value)
    return strings, floats, lengths


def test_budgets_are_enforced_and_reports_hold_aggregates_only(
    project: dict[str, Any], iforest_report: ExplanationReport, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths: FactoryPaths = project["paths"]
    records = project["records"][:3]
    loaded = load_predictor(paths, project["iforest"])
    counting = Counting(loaded.predictor)
    units = FieldUnits(
        "anomaly-inputs/1",
        tuple(
            FieldUnit(u.unit, (u.unit,), {u.unit: u.value}, u.rule) for u in iforest_report.unit_references
        ),
    )
    score = field_score("anomaly_score")

    # per-explanation evaluation budget: refused before any predictor call, with the numbers
    with pytest.raises(BudgetExceeded, match=r"needs 64 predictor evaluations.*budget of 10; refused"):
        explain_requests(counting, units, records, score=score, budget=LocalBudget(max_evaluations=10))
    # record limit: refused before any predictor call
    with pytest.raises(BudgetExceeded, match=r"3 records requested.*limit of 2; refused"):
        explain_requests(counting, units, records, score=score, budget=LocalBudget(max_records=2))
    assert counting.calls == []
    with pytest.raises(BudgetExceeded, match="limit of 2"):
        explain_local(paths, project["iforest"], records, budget=LocalBudget(max_records=2))
    # budgets above the fixed ceilings are refused, whoever asks for them
    with pytest.raises(BudgetExceeded, match="ceiling"):
        LocalBudget(max_records=MAX_LOCAL_RECORDS + 1)
    with pytest.raises(BudgetExceeded, match="ceiling"):
        LocalBudget(max_evaluations=MAX_LOCAL_EVALUATIONS + 1)
    with pytest.raises(BudgetExceeded, match="ceiling"):
        ReportBudget(max_evaluations=MAX_REPORT_EVALUATIONS + 1)
    with pytest.raises(BudgetExceeded, match="ceiling"):
        CallBudget(MAX_REPORT_EVALUATIONS + 1)
    assert LocalBudget(max_records=MAX_LOCAL_RECORDS, max_evaluations=MAX_LOCAL_EVALUATIONS)
    # the hard guard of the evaluator never sends a partial call
    small = CallBudget(5)
    with pytest.raises(BudgetExceeded, match="budget of 5"):
        Evaluator(counting, score, small).scores(records * 2)
    assert counting.calls == [] and small.evaluations == 0
    # within budget: calls are chunked to the predictor's max_batch
    tight = Counting(loaded.predictor, max_batch=16)
    locs = explain_requests(tight, units, records, score=score, budget=LocalBudget(max_evaluations=64))
    assert len(locs) == 3 and max(tight.calls) <= 16 and sum(tight.calls) == 3 * 64
    assert all(loc.evaluations == 64 == loc.max_evaluations for loc in locs)
    # validation is chunked too, and a rejected record keeps its position in the whole input
    many = [*project["records"][:20]]
    many[18] = {**many[18], "Type": "Z"}
    with pytest.raises(InvalidInput) as rejected:
        check_inputs(tight, many)
    assert [e["index"] for e in rejected.value.errors] == [18] and "[18] Type" in str(rejected.value)

    # a report whose plan exceeds the budget is refused before any predictor call
    seen: list[Counting] = []
    real_loader = report_mod.load_predictor

    def counted_loader(p: FactoryPaths, candidate: str, *, warmup: bool = True) -> Any:
        got = real_loader(p, candidate, warmup=warmup)
        wrapped = Counting(got.predictor)
        seen.append(wrapped)
        return dataclasses.replace(got, predictor=wrapped)

    monkeypatch.setattr(report_mod, "load_predictor", counted_loader)
    with pytest.raises(BudgetExceeded, match=r"needs \d+ predictor evaluations \(planned for 120 rows"):
        build_report(paths, project["iforest"], budget=ReportBudget(max_evaluations=1000))
    assert len(seen) == 1 and seen[0].calls == []
    monkeypatch.undo()

    # the report holds aggregates, unit names and reference values only
    doc = json.loads(json.dumps(iforest_report.model_dump(mode="json")))
    strings, floats, lengths = _walk(doc)
    dev: pd.DataFrame = project["dev"]
    n = len(dev)
    assert max(lengths) <= max(len(ft.INPUT_COLUMNS), len(CHECK_NAMES), len(LIMITATIONS)) < n
    row_ids = (
        set(dev["row_id"].astype(str)) | set(dev["UDI"].astype(str)) | set(dev["Product ID"].astype(str))
    )
    assert not row_ids & set(strings)
    assert "Machine failure" not in json.dumps(doc)
    references = {float(u.value) for u in iforest_report.unit_references if not isinstance(u.value, str)}
    raw = {float(v) for c in ft.NUMERIC_COLUMNS for v in dev[c]}
    counts = {float(n), 30.0}  # the sample check's row count and minimum
    assert {v for v in floats if abs(v) >= 1.0} & raw <= references | counts
    # a local explanation does not copy the request either (its digest only)
    local = json.dumps(locs[0].model_dump(mode="json"))
    request_values = {float(records[0][c]) for c in ft.NUMERIC_COLUMNS} - references
    _, local_floats, _ = _walk(json.loads(local))
    assert not request_values & set(local_floats)


# ----------------------------------------------------------------------------- E01-S7


def _imports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            names += [mod] + [f"{mod}.{a.name}" for a in node.names]
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name | ast.Attribute):
            fn = node.func.id if isinstance(node.func, ast.Name) else node.func.attr
            if fn in ("__import__", "import_module"):
                names.append(f"<dynamic import via {fn}>")
    return names


def test_explainer_is_trusted_side_code(iforest_report: ExplanationReport, tmp_path: Path) -> None:
    files = sorted(PACKAGE_DIR.rglob("*.py"))
    assert len(files) >= 10
    for f in files:
        for name in _imports(f):
            assert not name.startswith("mlops_factory.cases"), f"{f.name} imports {name}"
            assert name != "mlops_factory.cases" and "dynamic import" not in name, f"{f.name}: {name}"
            assert not name.startswith("importlib"), f"{f.name} imports {name}"
    # importing the whole explainer loads no agent-side case package
    code = (
        "import sys\nimport mlops_factory.explain.report, mlops_factory.explain.store\n"
        "print(sorted(m for m in sys.modules if m.startswith('mlops_factory.cases')))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=ROOT)
    assert out.stdout.strip() == "[]"

    # the report states what an explanation is not
    text = " ".join(iforest_report.limitations)
    assert "Not causal" in text and "Not an acceptance criterion" in text
    assert "individuals" in text and "prohibited uses" in text
    assert "not yet a protected path" in text

    # the explainer digest covers the explain package and every factory module it imports (the
    # resamples, metrics, digests and the loader shape its numbers), never the agent-side case code
    files = explainer_files()
    for rel in (
        "mlops_factory/explain/shapley.py",
        "mlops_factory/evaluation/bootstrap.py",
        "mlops_factory/evaluation/metrics.py",
        "mlops_factory/canonical.py",
        "mlops_factory/interfaces/predictor.py",
        "mlops_factory/serving/loader.py",
        "mlops_factory/lineage/freeze.py",
    ):
        assert rel in files, rel
    assert not any(rel.startswith("mlops_factory/cases/") for rel in files)
    root = tmp_path / "src"
    for rel, path in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, root / rel)
    # a factory module the closure does not hold yet (a leaf with no import of its own). A real module cannot
    # serve: since M7 the closure follows function-level imports (lineage/freeze.py, serving/loader.py) into
    # profiles.py, backends, orchestration and more, so any real leaf may be pulled in by the next change.
    probe = "mlops_factory/_closure_probe.py"
    assert probe not in files
    (root / probe).write_text('"""Not imported by the explainer yet (test only)."""\n', encoding="utf-8")
    live = explainer_digest()
    assert explainer_digest(root) == live == iforest_report.explainer  # a copy is the same version

    def edited(rel: str, extra: str) -> tuple[str, dict[str, Path]]:
        target = root / rel
        before = target.read_text(encoding="utf-8")
        target.write_text(before + extra, encoding="utf-8")
        try:
            return explainer_digest(root), explainer_files(root)
        finally:
            target.write_text(before, encoding="utf-8")

    # an edit of a module the explainer only imports (bootstrap draws every resample) is a new version
    assert edited("mlops_factory/evaluation/bootstrap.py", "\n# changed\n")[0] != live
    assert edited("mlops_factory/explain/shapley.py", "\n# changed\n")[0] != live
    # a new import is followed, so the imported module is covered, not silently left out
    new_digest, new_files = edited(
        "mlops_factory/explain/shapley.py", "\nfrom mlops_factory import _closure_probe\n"
    )
    assert probe in new_files and probe not in files
    assert new_digest != live
    # an imported factory module without a source file is an error, not a gap
    with pytest.raises(ExplainerSourceError, match="not_there"):
        edited("mlops_factory/explain/units.py", "\nimport mlops_factory.not_there\n")
    assert explainer_digest(root) == live


# ----------------------------------------------------------------------------- review of E01: regressions


class _Wrapper:
    """A candidate predictor whose validate / predict misbehave in one way (review of E01, finding 1)."""

    def __init__(self, inner: Predictor, mode: str) -> None:
        self.inner = inner
        self.mode = mode

    @property
    def info(self) -> PredictorInfo:
        return self.inner.info

    def validate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        rows = self.inner.validate(records)
        if self.mode == "reverse-validate":
            return list(reversed(rows))
        if self.mode == "drop-validate":
            return rows[:-1]
        return rows

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        out = self.inner.predict(records)
        if self.mode == "drop-predict":
            return out[:-1]
        if self.mode == "mutate-input":
            for r in records:
                if isinstance(r, dict):
                    r["Torque [Nm]"] = 0.0  # tries to edit the explainer's requests
        return out

    def warmup(self) -> None:
        self.inner.warmup()


def test_candidate_validate_output_is_never_explained(
    project: dict[str, Any], iforest_report: ExplanationReport, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths: FactoryPaths = project["paths"]
    loaded = load_predictor(paths, project["iforest"])
    real = loaded.predictor
    units = FieldUnits(
        "anomaly-inputs/1",
        tuple(
            FieldUnit(u.unit, (u.unit,), {u.unit: u.value}, u.rule) for u in iforest_report.unit_references
        ),
    )
    score = field_score("anomaly_score")
    records = [{**project["records"][0], "Torque [Nm]": t} for t in (20.0, 45.0, 70.0)]
    truth = [o["anomaly_score"] for o in real.predict(records)]
    honest = explain_requests(real, units, records, score=score)

    # a validate that reorders its rows changes nothing: the trusted records are explained, in order
    reordered = explain_requests(_Wrapper(real, "reverse-validate"), units, records, score=score)
    assert [loc.prediction for loc in reordered] == truth
    assert [loc.input for loc in reordered] == [request_digest(r) for r in records]
    assert [a.content_digest() for a in reordered] == [b.content_digest() for b in honest]
    # a predictor that edits the requests it is given cannot change the explained ones
    mutated = explain_requests(_Wrapper(real, "mutate-input"), units, records, score=score)
    assert [a.content_digest() for a in mutated] == [b.content_digest() for b in honest]
    # one explanation per record, or a refusal: a dropped row or output is never silent
    with pytest.raises(ExplanationError, match="validate returned 2 records for 3 inputs"):
        explain_requests(_Wrapper(real, "drop-validate"), units, records, score=score)
    with pytest.raises(ExplanationError, match=r"returned \d+ outputs for \d+ requests"):
        explain_requests(_Wrapper(real, "drop-predict"), units, records, score=score)

    def wrapped(mode: str) -> Callable[..., Any]:
        def loader(p: FactoryPaths, candidate: str, *, warmup: bool = True) -> Any:
            got = load_predictor(p, candidate, warmup=warmup)
            return dataclasses.replace(got, predictor=_Wrapper(got.predictor, mode))

        return loader

    # the global report: same labels, same rows, same document as with the honest predictor
    monkeypatch.setattr(report_mod, "load_predictor", wrapped("reverse-validate"))
    assert build_report(paths, project["iforest"]).content_digest() == iforest_report.content_digest()
    monkeypatch.setattr(report_mod, "load_predictor", wrapped("drop-validate"))
    with pytest.raises(ExplanationError, match="validate returned"):
        build_report(paths, project["iforest"])
    monkeypatch.undo()

    # local explanations through the case spec: the trusted side builds (and types) the request
    as_int = {**records[0], "Torque [Nm]": 20}
    (loc,) = explain_local(paths, project["iforest"], [as_int])
    assert loc.input == request_digest({**records[0], "Torque [Nm]": 20.0}) == honest[0].input


def test_report_contract_refuses_missing_or_contradicting_checks(
    project: dict[str, Any], iforest_report: ExplanationReport
) -> None:
    base = iforest_report.model_dump(mode="python")
    assert ExplanationReport.model_validate(base) == iforest_report
    idx = {c["name"]: i for i, c in enumerate(base["checks"])}

    def refused(match: str, change: Callable[[dict[str, Any]], None]) -> None:
        doc = json.loads(json.dumps(iforest_report.model_dump(mode="json")))
        change(doc)
        with pytest.raises(ValidationError, match=match):
            ExplanationReport.model_validate(doc)

    def check(doc: dict[str, Any], name: str, **values: Any) -> None:
        doc["checks"][idx[name]].update(values)

    def faithful(doc: dict[str, Any]) -> None:
        doc["status"] = "faithful"
        doc["reasons"] = ["all applicable checks passed (completeness)"]

    refused("exactly the checks", lambda d: (d.update(checks=d["checks"][:1]), faithful(d)))
    refused("exactly the checks", lambda d: d.update(checks=list(reversed(d["checks"]))))
    refused(
        "every check applies",
        lambda d: ([c.update(status="not_applicable") for c in d["checks"]], faithful(d)),
    )
    refused(
        "deletion: status pass but its numbers give fail",
        lambda d: check(d, "deletion", ci_low=-0.9, ci_high=-0.1),
    )
    refused(
        "deletion: status pass but its numbers give inconclusive",
        lambda d: check(d, "deletion", ci_low=None, ci_high=None),
    )
    refused(
        "model_randomization: status pass but its numbers give fail",
        lambda d: check(d, "model_randomization", ci_low=0.6, ci_high=0.9),
    )
    refused(
        "stability: status pass but its numbers give inconclusive", lambda d: check(d, "stability", value=0.5)
    )
    refused("completeness must pass", lambda d: check(d, "completeness", status="inconclusive"))
    refused("sample: must count", lambda d: check(d, "sample", value=500.0))
    refused("does not follow from the checks", lambda d: d.update(status="faithful"))
    refused(
        "reasons do not follow",
        lambda d: d.update(reasons=["all applicable checks passed (approved for release)"]),
    )
    refused("warnings do not follow", lambda d: d.update(warnings=["possible shortcut: none"]))
    refused(
        "fixed LIMITATIONS",
        lambda d: d.update(
            limitations=["Explanations show the causes of failures; use them to act on machines."]
        ),
    )
    refused("methods must be", lambda d: d.update(methods=d["methods"][:1]))
    refused(
        "lower bound above",
        lambda d: d["importance"][0]["permutation_importance"].update(ci_low=1.0, ci_high=0.0, reason=None),
    )

    # a self-consistent forgery (sample check flipped to pass, status and reasons re-derived) is a valid
    # document, but it is not what the trusted side computes: attach refuses it, and it does not reproduce
    doc = json.loads(json.dumps(iforest_report.model_dump(mode="json")))
    check(doc, "sample", status="pass", detail="sample is adequate")
    doc["status"] = "faithful"
    doc["reasons"] = [
        "all applicable checks passed (completeness, dummy, deletion, model_randomization, stability, sample)"
    ]
    forged = ExplanationReport.model_validate(doc)
    assert forged.status == "faithful" and iforest_report.status == "inconclusive"
    with pytest.raises(ReportStoreError, match=r"checks\.sample"):
        attach_report(project["paths"], forged)
    assert not reproduces(project["paths"], forged)


def test_shortcut_warning_needs_a_clear_dominant_importance() -> None:
    names = ("a", "b", "c", "d", "e", "f")
    requests = _gaussian_requests(names, 200, seed=1)
    noise_labels = np.random.default_rng(2).integers(0, 2, size=200)  # independent of every input
    units = _field_units(names, dict.fromkeys(names, 0.0))
    model = FnPredictor(names, lambda r: sum(r[n] for n in names))
    for seed in range(6):
        pi = permutation_importance(
            Evaluator(model, SCORE, CallBudget(10**6)),
            units,
            requests,
            noise_labels,
            metric="average_precision",
            seed=seed,
            resamples=200,
        )
        assert shortcut_warnings((), pi) == [], seed
    # the rule itself: (unit, importance, CI lower bound) of the permutation importance
    shares: list[tuple[str, float]] = []
    noisy = [("a", 0.022, 0.0028), ("b", -0.047, -0.14), ("c", -0.035, -0.1), ("d", -0.029, -0.08)]
    assert shortcut_messages(shares, noisy, "average_precision") == []  # 13% of the absolute total
    assert shortcut_messages(shares, [("a", 0.3, -0.01), ("b", 0.0, 0.0)], "ap") == []  # CI includes 0
    assert shortcut_messages(shares, [("a", 0.005, 0.001), ("b", 0.0, 0.0)], "ap") == []  # too small
    (warning,) = shortcut_messages(shares, [("a", 0.6, 0.4), ("b", 0.01, -0.02)], "ap")
    assert "'a'" in warning and "98%" in warning and "not a verdict" in warning


def test_faithfulness_intervals_use_the_case_sampler() -> None:
    names = ("a", "b", "c", "d", "e")
    weights = {"a": 0.3, "b": 6.0, "c": 0.75, "d": 3.0, "e": 1.5}
    requests = _gaussian_requests(names, 60, seed=9)
    units = _field_units(names, dict.fromkeys(names, 0.0))
    model = FnPredictor(names, lambda r: sum(weights[n] * r[n] for n in names))
    seen: list[np.ndarray] = []

    def clusters(positions: np.ndarray) -> Any:
        seen.append(positions.copy())
        return ClusterSampler(positions // 10)  # six groups of ten consecutive rows

    def run(**kw: Any) -> dict[str, Any]:
        res = check_faithfulness(
            ShapleyExplainer(seed=0),
            model,
            units,
            requests,
            score=SCORE,
            score_fields=("score",),
            budget=CallBudget(10**6),
            seed=0,
            resamples=300,
            **kw,
        )
        return {c.name: c for c in res.checks}

    by_rows, by_clusters = run(), run(sampler_for=clusters)
    # deletion resamples the positions of all 60 rows, randomization those of its control rows
    assert len(seen) == 2 and np.array_equal(seen[0], np.arange(60))
    assert set(seen[1]) <= set(range(50))
    for name in ("deletion", "model_randomization"):
        assert by_rows[name].value == by_clusters[name].value  # same point estimate ...
        assert (by_rows[name].ci_low, by_rows[name].ci_high) != (
            by_clusters[name].ci_low,
            by_clusters[name].ci_high,
        )
