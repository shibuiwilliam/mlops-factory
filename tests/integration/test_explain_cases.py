"""E02: explanation units of fraud, forecast, recommendation, vision and nlp (ADR-0044).

Every case uses the M3 fixture project of `testing.m3.shared_trained` (one trained project per case and
test session, real frozen candidates; structure checks only, the fixture numbers are no performance
evidence). Replaced requests are checked against the request rules with this file's own implementation
of the rules *and* with the candidate's own `validate` (which refuses a rule violation). Assertion
messages carry field names, unit names and counts only, never texts, pixels, histories or labels; pytest's
assertion rewriting is switched off for this module (PYTEST_DONT_REWRITE), so a failing assertion never
prints the values it compared.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.evaluation import builders as bd
from mlops_factory.explain.cases import forecast as fc
from mlops_factory.explain.cases import fraud as fr
from mlops_factory.explain.cases import nlp as nl
from mlops_factory.explain.cases import recommendation as rc
from mlops_factory.explain.cases import vision as vi
from mlops_factory.explain.checks import CHECKS_VERSION, check_faithfulness, sample_check
from mlops_factory.explain.contracts import (
    CHECK_NAMES,
    DELETION_NO_GAIN,
    CheckResult,
    ExplanationReport,
    FallbackSummary,
    LocalExplanation,
    UnitFallback,
    deletion_status,
    fallback_note,
    reasons_for,
    status_of,
)
from mlops_factory.explain.data import sample_indices
from mlops_factory.explain.registry import CASE_SPECS, spec_for
from mlops_factory.explain.report import build_report, explain_candidate, explain_local
from mlops_factory.explain.scoring import (
    MAX_REPORT_EVALUATIONS,
    BudgetExceeded,
    CallBudget,
    LocalBudget,
    ScrambledPredictor,
)
from mlops_factory.explain.shapley import Attribution, Game, ShapleyExplainer
from mlops_factory.explain.specs import CaseContext, CaseSpec, group_counts
from mlops_factory.explain.units import UnitError
from mlops_factory.interfaces.cases import FORECAST_WEATHER, parse_time
from mlops_factory.interfaces.predictor import Predictor
from mlops_factory.paths import FactoryPaths
from mlops_factory.serving.loader import load_predictor
from mlops_factory.testing import m3

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
DAY_US = 86_400_000_000
HOUR_US = 3_600_000_000


def us(text: str) -> int:
    return int((parse_time(text) - EPOCH) // timedelta(microseconds=1))


@pytest.fixture(scope="session")
def project(tmp_path_factory: pytest.TempPathFactory) -> Callable[[str], m3.Trained]:
    built: dict[str, m3.Trained] = {}

    def get(case: str) -> m3.Trained:
        if case not in built:
            built[case] = m3.shared_trained(tmp_path_factory, case)
        return built[case]

    return get


@dataclasses.dataclass(frozen=True)
class Setup:
    trained: m3.Trained
    digest: str
    predictor: Predictor
    manifest: CandidateManifest
    spec: CaseSpec
    ctx: CaseContext

    @property
    def paths(self) -> FactoryPaths:
        return self.trained.paths


def setup(project: Callable[[str], m3.Trained], case: str, which: str) -> Setup:
    t = project(case)
    digest = t.baseline if which == "baseline" else t.comparison
    loaded = load_predictor(t.paths, digest, warmup=False)
    spec = spec_for(case)
    return Setup(t, digest, loaded.predictor, loaded.manifest, spec, spec.context(t.paths, loaded.manifest))


def accepted(predictor: Predictor, records: Sequence[Mapping[str, Any]]) -> int:
    """Number of records the candidate's own input checks accept (raises on a refused record)."""
    mb = predictor.info.max_batch
    for start in range(0, len(records), mb):
        predictor.validate([dict(r) for r in records[start : start + mb]])
    return len(records)


def predict(predictor: Predictor, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    mb = predictor.info.max_batch
    out: list[dict[str, Any]] = []
    for start in range(0, len(records), mb):
        out += [dict(o) for o in predictor.predict([dict(r) for r in records[start : start + mb]])]
    return out


def completeness_holds(loc: LocalExplanation) -> bool:
    total = float(sum(c.contribution for c in loc.contributions))
    return bool(
        abs(total - (loc.prediction - loc.reference_prediction)) <= 1e-9 * max(1.0, abs(loc.prediction))
    )


# ----------------------------------------------------------------------------- E02-S1 rules


def fraud_problems(req: Mapping[str, Any]) -> list[str]:
    """H1–H3 checked independently of the explainer (rule names only)."""
    out: list[str] = []
    t = us(req["tx_time"])
    for h in fr.HISTORIES:
        times = [us(e["tx_time"]) for e in req[h]]
        if times != sorted(times):
            out.append(f"{h}: H3 order")
        if any(not (t - 30 * DAY_US <= x < t) for x in times):
            out.append(f"{h}: H1 window")
        for e in req[h]:
            if (e["label"] is None) != (e["label_observed_at"] is None):
                out.append(f"{h}: H2 label without observation time")
            elif e["label"] is not None:
                seen = us(e["label_observed_at"])
                if e["label"] not in (0, 1) or not us(e["tx_time"]) <= seen <= t:
                    out.append(f"{h}: H2 label observed after the request or before its transaction")
    return out


def fraud_semantics(
    units: fr.FraudUnits, req: Mapping[str, Any], got: Mapping[str, Any], mask: int
) -> list[str]:
    out: list[str] = []
    keep = [bool((mask >> i) & 1) for i in range(5)]
    if got["amount"] != (req["amount"] if keep[0] else units.amount):
        out.append("amount")
    t0, t1 = us(req["tx_time"]), us(got["tx_time"])
    if keep[4] and t1 != t0:
        out.append("tx_time moved although time_of_day is kept")
    if not keep[4] and (t1 % DAY_US != units.time_of_day_us or t1 // DAY_US != t0 // DAY_US):
        out.append("time_of_day reference or date")
    for j, h in enumerate(fr.HISTORIES, start=1):
        if not keep[j]:
            if got[h]:
                out.append(f"{h} not emptied")
            continue
        if len(got[h]) != len(req[h]):
            out.append(f"{h} length")
            continue
        for a, b in zip(req[h], got[h], strict=True):
            if t0 - us(a["tx_time"]) != t1 - us(b["tx_time"]) or a["amount"] != b["amount"]:
                out.append(f"{h}: distance to the request time or amount changed")
            if keep[3]:
                same = a["label"] == b["label"] and (
                    a["label_observed_at"] is None
                    or t0 - us(a["label_observed_at"]) == t1 - us(b["label_observed_at"])
                )
                if not same:
                    out.append(f"{h}: label changed although kept")
            elif b["label"] is not None or b["label_observed_at"] is not None:
                out.append(f"{h}: label not null")
    return out


def forecast_problems(req: Mapping[str, Any], got: Mapping[str, Any], *, moved: bool = False) -> list[str]:
    """F1–F3 checked independently: same hours, values null or original (`moved`: a transplant takes
    another request's values of the same hours), calendar fixed by the origin."""
    out: list[str] = []
    if [e["ts"] for e in got["history"]] != [e["ts"] for e in req["history"]] or got["origin"] != req[
        "origin"
    ]:
        out.append("F1 history hours moved")
    for a, b in zip(req["history"], got["history"], strict=True):
        if not moved and any(b[f] is not None and b[f] != a[f] for f in ("cnt", *FORECAST_WEATHER)):
            out.append("F2 a value was changed instead of removed")
    cal, orig = got["calendar"], req["calendar"]
    o = parse_time(req["origin"])
    if (cal["hr"], cal["mnth"], cal["weekday"], cal["yr"]) != (
        o.hour,
        o.month,
        (o.weekday() + 1) % 7,
        o.year - 2011,
    ):
        out.append("F3 calendar disagrees with the origin")
    if (cal["hr"], cal["mnth"], cal["weekday"], cal["yr"]) != (
        orig["hr"],
        orig["mnth"],
        orig["weekday"],
        orig["yr"],
    ):
        out.append("F3 fixed calendar fields changed")
    if cal["workingday"] != int(1 <= cal["weekday"] <= 5 and cal["holiday"] == 0):
        out.append("F3 workingday contradicts weekday/holiday")
    return out


def forecast_semantics(season: int, req: Mapping[str, Any], got: Mapping[str, Any], mask: int) -> list[str]:
    keep = [bool((mask >> i) & 1) for i in range(5)]
    origin = us(req["origin"])
    out: list[str] = []
    for a, b in zip(req["history"], got["history"], strict=True):
        off = (origin - us(a["ts"])) // HOUR_US
        unit = 0 if 1 <= off <= 24 else 1 if off == 168 else 2
        want_cnt = a["cnt"] if keep[unit] else None
        if b["cnt"] != want_cnt:
            out.append(f"cnt at offset group {unit}")
        if any(b[w] != (a[w] if keep[3] else None) for w in FORECAST_WEATHER):
            out.append("weather")
    cal = got["calendar"]
    if keep[4] and cal != req["calendar"]:
        out.append("calendar changed although kept")
    if not keep[4] and (cal["holiday"] != 0 or cal["season"] != season):
        out.append("calendar reference")
    return sorted(set(out))


@pytest.mark.parametrize("case", ["fraud_demo", "forecast_demo"])
def test_fraud_and_forecast_units_respect_the_request_rules(
    project: Callable[[str], m3.Trained], tmp_path: Path, case: str
) -> None:
    """One case per test (H07: both cases ran one after another in one test)."""
    if case == "fraud_demo":
        _fraud_and_forecast_units_respect_the_request_rules_fraud(project, tmp_path)
    else:
        _fraud_and_forecast_units_respect_the_request_rules_forecast(project, tmp_path)


def _fraud_and_forecast_units_respect_the_request_rules_fraud(
    project: Callable[[str], m3.Trained], tmp_path: Path
) -> None:
    # ---------------------------------------------------------------- fraud
    s = setup(project, "fraud_demo", "comparison")
    units = s.ctx.units
    assert isinstance(units, fr.FraudUnits) and units.name == "fraud-request/1"
    dev = pd.read_parquet(m3.split_file(s.paths, "fraud_demo", "dev.parquet"))
    seconds = (
        dev["tx_time"].dt.hour * 3600 + dev["tx_time"].dt.minute * 60 + dev["tx_time"].dt.second
    ).to_numpy()
    median_tod = int(np.median(seconds))
    refs = {r.unit: r for r in units.references()}
    assert list(refs) == ["amount", "customer_history", "terminal_history", "history_labels", "time_of_day"]
    assert (
        refs["amount"].value == pytest.approx(float(np.median(dev["amount"])))
        and refs["amount"].rule == "dev median"
    )
    assert refs["customer_history"].value == [] and refs["terminal_history"].value == []
    assert refs["history_labels"].value is None and "null" in refs["history_labels"].rule
    assert (
        refs["time_of_day"].value
        == f"{median_tod // 3600:02d}:{median_tod // 60 % 60:02d}:{median_tod % 60:02d}"
    )

    requests = [s.ctx.requests[i] for i in range(len(s.ctx.requests))]
    assert len(requests) == len(dev) and len(s.ctx.row_ids) == len(dev)
    labelled = [r for r in requests if all(any(e["label"] is not None for e in r[h]) for h in fr.HISTORIES)]
    boundary = [r for r in requests if r["customer_id"] == "c9002"]  # an entry exactly 30 days back (m3)
    chosen = labelled[:10] + boundary + [r for r in requests if not r["customer_history"]][:2]
    assert len(labelled) >= 10 and boundary and len(chosen) >= 12
    assert not [p for r in chosen for p in fraud_problems(r)]  # the trusted builder's requests
    composed, problems = [], []
    for req in chosen:
        for mask in range(32):
            got = units.compose(req, mask)
            composed.append(got)
            problems += fraud_problems(got) + fraud_semantics(units, req, got, mask)
    moved = [
        units.transplant(a, b, j)
        for a, b in zip(chosen, chosen[1:] + chosen[:1], strict=True)
        for j in range(5)
    ]
    problems += [p for got in moved for p in fraud_problems(got)]
    assert not problems, sorted(set(problems))
    assert accepted(s.predictor, composed + moved) == len(chosen) * 37

    # global report: fixed units, attached to (a copy of) the frozen candidate; local explanations
    copy = m3.copy_project(s.trained, tmp_path / "fraud_demo")
    report, att = explain_candidate(copy.paths, copy.comparison)
    assert att.lineage_doc and att.candidate == copy.comparison == report.candidate
    assert report.unit_set == "fraud-request/1" and [u.unit for u in report.importance] == list(refs)
    rows = sample_indices(len(requests), 200, 0)
    positives = int(dev.set_index("row_id").loc[[s.ctx.row_ids[int(i)] for i in rows], "is_fraud"].sum())
    checks: dict[str, CheckResult] = {c.name: c for c in report.checks}
    assert report.metric.name == "average_precision" and report.sample.positives == positives
    for name in CHECK_NAMES[:-1]:  # the explainer checks pass on the comparison candidate
        assert checks[name].status == "pass", name
    assert positives < 50 and checks["sample"].status == "inconclusive"
    assert f"{positives} positives < min_samples 50" in checks["sample"].detail
    assert report.status == "inconclusive" and report.reasons == [
        f"sample inconclusive: {checks['sample'].detail}"
    ]
    locs = explain_local(copy.paths, copy.comparison, chosen[:3])
    outs = predict(s.predictor, chosen[:3])
    refs_out = predict(s.predictor, [units.compose(r, 0) for r in chosen[:3]])
    no_amount = predict(s.predictor, [units.compose(r, 0b11110) for r in chosen[:3]])
    for loc, out, ref, alt in zip(locs, outs, refs_out, no_amount, strict=True):
        assert [c.unit for c in loc.contributions] == list(refs) and completeness_holds(loc)
        assert loc.prediction == out["fraud_score"] and loc.threshold == out["threshold"]
        assert loc.reference_prediction == ref["fraud_score"] and loc.method.name == "exact_shapley"
        assert loc.contributions[0].ablation == pytest.approx(out["fraud_score"] - alt["fraud_score"])


def _fraud_and_forecast_units_respect_the_request_rules_forecast(
    project: Callable[[str], m3.Trained], tmp_path: Path
) -> None:
    # ---------------------------------------------------------------- forecast
    s = setup(project, "forecast_demo", "baseline")
    units = s.ctx.units
    assert isinstance(units, fc.ForecastUnits) and units.name == "forecast-request/1"
    dev = pd.read_parquet(m3.split_file(s.paths, "forecast_demo", "dev.parquet"))
    observed = dev.loc[~dev["target_missing"].astype(bool)]
    seasons = observed["season"].astype(int).value_counts()
    assert units.season == int(min(v for v, c in seasons.items() if c == seasons.max()))
    names = [r.unit for r in units.references()]
    assert names == [
        "demand_last_24h",
        "demand_week_before",
        "demand_other_hours",
        "weather_history",
        "calendar",
    ]
    requests = [s.ctx.requests[i] for i in range(len(s.ctx.requests))]
    assert len(requests) == len(observed)
    gaps = [r for r in requests if any(e["cnt"] is None for e in r["history"])]  # F2: unobserved hours
    holidays = [r for r in requests if r["calendar"]["holiday"] == 1]
    chosen = requests[:4] + gaps[:3] + holidays[:2]
    assert len(gaps) >= 3 and len(holidays) >= 2 and len(chosen) == 9
    composed, problems = [], []
    for req in chosen:
        for mask in range(32):
            got = units.compose(req, mask)
            composed.append(got)
            problems += forecast_problems(req, got) + forecast_semantics(units.season, req, got, mask)
    moved = [
        units.transplant(a, b, j)
        for a, b in zip(chosen, chosen[1:] + chosen[:1], strict=True)
        for j in range(5)
    ]
    problems += [
        p
        for a, got in zip([c for c in chosen for _ in range(5)], moved, strict=True)
        for p in forecast_problems(a, got, moved=True)
    ]
    assert not problems, sorted(set(problems))
    assert accepted(s.predictor, composed + moved) == len(chosen) * 37

    copy = m3.copy_project(s.trained, tmp_path / "forecast_demo")
    report, _att = explain_candidate(copy.paths, copy.baseline)
    checks = {c.name: c for c in report.checks}
    rows = sample_indices(len(requests), 200, 0)
    days = {requests[int(i)]["origin"][:10] for i in rows}
    assert report.metric.name == "mae" and [u.unit for u in report.importance] == names
    assert checks["sample"].status == "pass" and f"{len(days)} time blocks" in checks["sample"].detail
    assert report.status == "faithful", report.reasons
    locs = explain_local(copy.paths, copy.baseline, chosen[:2])
    outs = predict(s.predictor, chosen[:2])
    for loc, out in zip(locs, outs, strict=True):
        assert loc.prediction == out["prediction"] and completeness_holds(loc) and loc.threshold is None


# ----------------------------------------------------------------------------- E02-S2 recommendation


def invoice_country(paths: FactoryPaths) -> dict[str, str]:
    lines = pd.concat(
        [
            pd.read_parquet(m3.split_file(paths, "recommendation_demo", f"{s}.parquet"))
            for s in ("train", "dev")
        ],
        ignore_index=True,
    )
    lines["row"] = lines["row_id"].astype(int)
    lines = lines.sort_values(["InvoiceDate", "InvoiceNo", "row"], kind="mergesort")
    return {str(k): str(v) for k, v in lines.groupby("InvoiceNo")["Country"].last().items()}


def baskets_latest_first(history: Sequence[Mapping[str, Any]]) -> list[str]:
    order: list[str] = []
    for line in reversed(history):
        if line["invoice_no"] not in order:
            order.append(line["invoice_no"])
    return order


def without(req: Mapping[str, Any], invoices: set[str], country: Mapping[str, str]) -> dict[str, Any]:
    """The request without the given baskets, built here (R1 order kept, R4 country of the last line)."""
    history = [dict(x) for x in req["history"] if x["invoice_no"] not in invoices]
    last = None if not history else country[history[-1]["invoice_no"]]
    return {**req, "history": history, "country": last}


def test_recommendation_explains_items_by_history_baskets(project: Callable[[str], m3.Trained]) -> None:
    s = setup(project, "recommendation_demo", "comparison")
    country = invoice_country(s.paths)
    requests = [s.ctx.requests[i] for i in range(len(s.ctx.requests))]
    dev = pd.read_parquet(m3.split_file(s.paths, "recommendation_demo", "dev.parquet"))
    assert len(requests) == dev["CustomerID"].nunique()
    units = s.ctx.units
    assert isinstance(units, rc.RecencyUnits) and [r.unit for r in units.references()] == list(rc.BUCKETS)

    # global units: whole baskets by recency, order and lines unchanged, R4 country; accepted by validate
    composed, problems = [], []
    for req in requests[:12]:
        assert req["country"] == (country[req["history"][-1]["invoice_no"]] if req["history"] else None)
        order = baskets_latest_first(req["history"])
        bucket = {inv: rc.bucket_of(r) for r, inv in enumerate(order, start=1)}
        for mask in range(16):
            got = units.compose(req, mask)
            removed = {inv for inv, b in bucket.items() if not (mask >> b) & 1}
            if got != without(req, removed, country):
                problems.append(f"mask {mask}")
            composed.append(got)
    assert not problems, problems
    assert accepted(s.predictor, composed) == 12 * 16

    # local: leave-one-basket-out over the latest <= 10 baskets; every item's rank and score without each
    many = max(requests, key=lambda r: len(baskets_latest_first(r["history"])))
    few = next(r for r in requests if 2 <= len(baskets_latest_first(r["history"])) <= 5)
    chosen = [few, many]
    locs = explain_local(s.paths, s.digest, chosen)
    for req, loc in zip(chosen, locs, strict=True):
        order = baskets_latest_first(req["history"])
        m = min(10, len(order))
        assert [c.unit for c in loc.contributions] == [f"basket_{i}" for i in range(1, m + 1)]
        assert loc.truncated == (len(order) > 10) and completeness_holds(loc)
        assert loc.explained == rc.EXPLAINED and loc.basis == "model" and loc.fallback == "none"
        out = predict(s.predictor, [req])[0]
        assert loc.items is not None and [e.item for e in loc.items] == out["items"]
        assert [e.score for e in loc.items] == out["scores"] and loc.prediction == 1.0
        alone = predict(s.predictor, [without(req, {inv}, country) for inv in order[:m]])
        for e in loc.items:
            for ch, o in zip(e.changes, alone, strict=True):
                pos = o["items"].index(e.item) if e.item in o["items"] else None
                assert ch.rank == (None if pos is None else pos + 1)
                assert ch.score == (None if pos is None else o["scores"][pos])
        for c, o in zip(loc.contributions, alone, strict=True):  # ablation = share of items lost
            kept = len(set(o["items"]) & set(out["items"])) / len(out["items"])
            assert c.ablation == pytest.approx(1.0 - kept)
        rest = predict(s.predictor, [without(req, set(order[:m]), country)])[0]
        assert loc.reference_prediction == len(set(rest["items"]) & set(out["items"])) / len(out["items"])
    assert any(loc.truncated for loc in locs) or len(baskets_latest_first(many["history"])) <= 10

    # the popularity fallback is explained as popularity; the popularity baseline ignores the history
    unknown = {"customer_id": None, "country": None, "as_of": few["as_of"], "k": 10, "history": []}
    unusable = {
        "customer_id": "c-explain",
        "country": None,
        "as_of": few["as_of"],
        "k": 10,
        "history": [
            {
                "invoice_no": "C900001",
                "invoice_date": requests[0]["history"][0]["invoice_date"],
                "stock_code": "X",
                "quantity": -1,
                "unit_price": 1.0,
            }
        ],
    }
    fb = explain_local(s.paths, s.digest, [unknown, unusable])
    outs = predict(s.predictor, [unknown, unusable])
    assert [o["fallback"] for o in outs] == ["unknown_customer", "no_usable_history"]
    for loc, out in zip(fb, outs, strict=True):
        assert loc.basis == "popularity" and loc.fallback == out["fallback"]
        assert loc.items is not None and [e.item for e in loc.items] == out["items"]
        assert all(c.contribution == 0.0 for c in loc.contributions)
    assert [c.unit for c in fb[0].contributions] == ["history"]
    assert [c.unit for c in fb[1].contributions] == ["basket_1"]
    base = setup(project, "recommendation_demo", "baseline")
    flat = explain_local(base.paths, base.digest, chosen)
    assert all(c.contribution == 0.0 and c.ablation == 0.0 for loc in flat for c in loc.contributions)

    # global report: fixed recency units, sample inconclusive with the exact reason (43 < 100 subjects)
    report = build_report(s.paths, s.digest)
    checks: dict[str, CheckResult] = {c.name: c for c in report.checks}
    assert report.unit_set == "recommendation-recency/1" and report.metric.name == "recall_at_10"
    assert [u.unit for u in report.importance] == list(rc.BUCKETS)
    for name in CHECK_NAMES[:-1]:
        assert checks[name].status == "pass", name
    assert f"{len(requests)} subjects < min_samples 100" in checks["sample"].detail
    assert report.status == "inconclusive"


# ----------------------------------------------------------------------------- E02-S3 vision and nlp


def faithfulness(
    s: Setup,
    units: Any,
    rows: np.ndarray,
    explainer: Any,
    *,
    min_samples: Any = None,
) -> Any:
    requests = [s.ctx.requests[int(i)] for i in rows]
    positives, negatives = s.spec.label_counts(s.ctx.y_true[rows])
    subjects, blocks = group_counts(s.ctx, rows)
    return check_faithfulness(
        explainer,
        s.predictor,
        units,
        requests,
        score=s.spec.score,
        score_fields=s.ctx.score_fields or (s.spec.score_field,),
        budget=CallBudget(MAX_REPORT_EVALUATIONS),
        seed=0,
        positives=positives,
        negatives=negatives,
        min_samples=min_samples,
        resamples=500,
        sampler_for=lambda positions: s.spec.sampler(s.ctx, rows[positions]),
        anchor=s.ctx.anchor,
        scramble=s.ctx.scramble,
        subjects=subjects,
        time_blocks=blocks,
    )


def zeroed(pixels: np.ndarray, unit: int) -> np.ndarray:
    out = pixels.copy()
    r, c = divmod(unit, 7)
    out[4 * r : 4 * r + 4, 4 * c : 4 * c + 4] = 0
    return out


@pytest.mark.parametrize("case", ["vision_demo", "nlp_demo"])
def test_vision_patches_and_nlp_words_are_faithful(project: Callable[[str], m3.Trained], case: str) -> None:
    """One case per test (H07: both cases ran one after another in one test)."""
    if case == "vision_demo":
        _vision_patches_and_nlp_words_are_faithful_vision(project)
    else:
        _vision_patches_and_nlp_words_are_faithful_nlp(project)


def _vision_patches_and_nlp_words_are_faithful_vision(project: Callable[[str], m3.Trained]) -> None:
    # vision: the change of the predicted class's probability per 4x4 patch (local, the CNN)
    s = setup(project, "vision_demo", "comparison")
    ids, images = m3.split_images(s.paths, "dev")
    record = bd.vision_request(images[0])
    loc = explain_local(s.paths, s.digest, [record])[0]
    out = predict(s.predictor, [record])[0]
    cls = int(out["label"])
    assert [c.unit for c in loc.contributions] == [f"patch_r{r}_c{c}" for r in range(7) for c in range(7)]
    assert loc.explained == f"score_{cls}" and loc.prediction == out[f"score_{cls}"]
    assert loc.method.name == "sampled_shapley" and completeness_holds(loc) and loc.evaluations <= 2048
    black = predict(s.predictor, [bd.vision_request(np.zeros((28, 28), dtype=np.uint8))])[0]
    assert loc.reference_prediction == black[f"score_{cls}"]
    for unit in (0, 24, 48):  # corner, centre, corner: replaced by background, re-encoded by the builder
        alt = predict(s.predictor, [bd.vision_request(zeroed(images[0], unit))])[0]
        assert loc.contributions[unit].ablation == pytest.approx(out[f"score_{cls}"] - alt[f"score_{cls}"])
    assert vi.PatchUnits().compose(record, (1 << 49) - 1) == record  # the request itself is passed on
    assert vi.decode_png(vi.PatchUnits().compose(record, 0)["image_png"]).max() == 0

    # vision: faithful patch explanations of the frozen linear candidate (30 dev images, 64 permutations)
    lin = setup(project, "vision_demo", "baseline")
    rows = np.arange(len(ids))
    assert len(rows) >= 30
    got = faithfulness(lin, lin.ctx.units, rows, ShapleyExplainer(seed=0, permutations=64))
    assert got.status == "faithful", got.reasons
    assert all(a.method == "sampled_shapley" for a in got.attributions)


def _vision_patches_and_nlp_words_are_faithful_nlp(project: Callable[[str], m3.Trained]) -> None:
    # nlp: word removal, positional units, the change of spam_score (local, the MiniLM candidate)
    s = setup(project, "nlp_demo", "comparison")
    texts = pd.read_parquet(m3.split_file(s.paths, "nlp_demo", "dev.parquet"))["text"].tolist()
    records = [{"text": t} for t in texts[:2]]
    locs = explain_local(s.paths, s.digest, records)
    outs = predict(s.predictor, records)
    for rec, loc, out in zip(records, locs, outs, strict=True):
        words = re.findall(r"\S+", rec["text"])
        assert [c.unit for c in loc.contributions] == [f"word_{i:02d}" for i in range(1, len(words) + 1)]
        assert loc.explained == "spam_score" and loc.prediction == out["spam_score"]
        assert loc.threshold == out["threshold"] and completeness_holds(loc) and not loc.truncated
        first = re.search(r"\S+", rec["text"])
        assert first is not None
        alt = predict(s.predictor, [{"text": rec["text"][: first.start()] + rec["text"][first.end() :]}])[0]
        assert loc.contributions[0].ablation == pytest.approx(out["spam_score"] - alt["spam_score"])
        assert loc.contributions[0].crosses_threshold == (
            (out["spam_score"] >= out["threshold"]) != (alt["spam_score"] >= out["threshold"])
        )
    # more than 64 words: the first 64 are units (marked truncated); the default budget refuses it
    long_text = {"text": " ".join(f"w{i}" for i in range(70))}
    with pytest.raises(BudgetExceeded, match=r"needs 2082 predictor evaluations"):
        explain_local(s.paths, s.digest, [long_text])
    wide = explain_local(s.paths, s.digest, [long_text], budget=LocalBudget(max_evaluations=4096))[0]
    assert len(wide.contributions) == 64 and wide.truncated and "70 words" in (wide.truncation_note or "")
    # a removed word takes the whitespace before it; leading and trailing whitespace stays
    assert nl.WordUnits().compose({"text": "  a  b "}, 0b10) == {"text": "    b "}
    assert nl.WordUnits().compose({"text": "  a  b "}, 0b01) == {"text": "  a "}
    assert nl.WordUnits().compose({"text": "a b"}, 0) == {"text": nl.EMPTY_TEXT}

    # nlp: faithful word explanations of the frozen TF-IDF candidate (40 dev texts)
    tf = setup(project, "nlp_demo", "baseline")
    word_units = tf.ctx.local_units
    assert isinstance(word_units, nl.WordUnits)
    # TF-IDF normalisation makes words interact: 32 permutations drift by up to 0.46 between seeds on
    # these texts (stability inconclusive), 128 stay within the 0.25 bound
    got = faithfulness(tf, word_units, np.arange(30), ShapleyExplainer(seed=0, permutations=128))
    assert got.status == "faithful", got.reasons
    assert len({a.units for a in got.attributions}) > 1  # the units vary with the text


# ----------------------------------------------------------------------------- E02-S4


@dataclasses.dataclass(frozen=True)
class RandomExplainer:
    """Randomized control: contributions drawn at random per request, ignoring the model."""

    @property
    def name(self) -> str:
        return "random-control"

    def explain(self, games: Sequence[Game]) -> list[Attribution]:
        out = []
        for g in games:
            rng = np.random.default_rng(int(g.digest[7:23], 16))
            out.append(
                Attribution(g.names, rng.normal(size=g.k), g.value(g.full), g.value(0), "random-control")
            )
        return out


# (case, candidate, rows, permutations): the true candidate whose explanation is checked
FAITHFUL = (
    ("fraud_demo", "comparison", 60, 32),
    ("forecast_demo", "baseline", 40, 32),
    ("recommendation_demo", "comparison", 43, 32),
    ("vision_demo", "baseline", 30, 64),
    ("nlp_demo", "baseline", 60, 32),
)


@pytest.mark.parametrize("case", [c for c, *_ in FAITHFUL])
def test_faithfulness_holds_for_every_case(project: Callable[[str], m3.Trained], case: str) -> None:
    """One case per test (H07: the five cases ran one after another in one test)."""
    assert sorted(CASE_SPECS) == sorted(["anomaly_demo", *m3.CASES])
    # on the fixture only forecast's sample meets its contract (time blocks); the others say why not
    assert {c for c, *_ in FAITHFUL} == set(m3.CASES)
    for case, which, n, permutations in [f for f in FAITHFUL if f[0] == case]:
        s = setup(project, case, which)
        rows = sample_indices(len(s.ctx.requests), n, 0)
        assert len(rows) == n >= 30
        true = faithfulness(s, s.ctx.units, rows, ShapleyExplainer(seed=0, permutations=permutations))
        statuses = {c.name: c.status for c in true.checks}
        assert true.status == "faithful", (case, true.reasons)
        assert statuses == dict.fromkeys(CHECK_NAMES, "pass"), case
        # the same rows judged with the evaluation contract's min_samples: faithful only where it allows
        min_samples = s.ctx.contracts.evaluation.min_samples
        positives, negatives = s.spec.label_counts(s.ctx.y_true[rows])
        subjects, blocks = group_counts(s.ctx, rows)
        contract = sample_check(
            n,
            positives=positives,
            negatives=negatives,
            min_samples=min_samples,
            subjects=subjects,
            time_blocks=blocks,
        )
        short = []
        if min_samples.positives is not None and positives is not None and positives < min_samples.positives:
            short.append(f"{positives} positives < min_samples {min_samples.positives}")
        if min_samples.negatives is not None and negatives is not None and negatives < min_samples.negatives:
            short.append(f"{negatives} negatives < min_samples {min_samples.negatives}")
        if min_samples.subjects is not None and subjects is not None and subjects < min_samples.subjects:
            short.append(f"{subjects} subjects < min_samples {min_samples.subjects}")
        if min_samples.time_blocks is not None and blocks is not None and blocks < min_samples.time_blocks:
            short.append(f"{blocks} time blocks < min_samples {min_samples.time_blocks}")
        assert contract.status == ("inconclusive" if short else "pass"), case
        assert contract.detail == ("sample too small: " + "; ".join(short) if short else contract.detail), (
            case
        )
        with_contract = [*true.checks[:-1], contract]
        assert status_of(with_contract) == ("inconclusive" if short else "faithful"), case
        # randomized control: random contributions ignore the model -> unfaithful. The dummy check (a
        # constant control model gets non-zero contributions) and the model-randomization check (the
        # magnitudes do not change when the outputs are scrambled) fail on every case; on these small
        # samples the deletion CI of a random order straddles 0, which is missing evidence
        # (`explanation-checks/4`): never a pass, `fail` only when its upper bound is below the margin
        rnd = faithfulness(s, s.ctx.units, rows, RandomExplainer())
        rchecks = {c.name: c for c in rnd.checks}
        assert rnd.status == "unfaithful", case
        assert rchecks["dummy"].status == "fail" and rchecks["model_randomization"].status == "fail", case
        d = rchecks["deletion"]
        assert d.status in ("fail", "inconclusive") and d.ci_low is not None and d.ci_low < 0.0, case
        assert d.status == (
            "fail" if d.ci_high is not None and d.ci_high < DELETION_NO_GAIN else "inconclusive"
        )


def test_every_case_spec_builds_its_dev_requests_with_the_trusted_builders(
    project: Callable[[str], m3.Trained],
) -> None:
    """The dev requests equal the trusted builders' requests of `testing.m3.request_views` (dev view)."""
    for case in m3.CASES:
        s = setup(project, case, "comparison")
        _agent, trusted = m3.VIEWS["dev"][case](s.paths)
        built = {r: s.ctx.requests[i] for i, r in enumerate(s.ctx.row_ids)}
        if case == "recommendation_demo":  # keyed by customer there
            built = {str(req["customer_id"]): req for req in built.values()}
        assert len(built) == len(trusted), case
        assert sum(built[k] == v for k, v in trusted.items()) == len(trusted), case
        assert s.ctx.dev_file.startswith("sha256:")


# ----------------------------------------------------------------------------- review of E02: regressions


def test_deletion_without_evidence_is_inconclusive_and_forecast_fallback_is_explained(
    project: Callable[[str], m3.Trained],
) -> None:
    """Finding 1: a deletion CI that includes no gain is missing evidence (`inconclusive`), not evidence
    against; forecast's fallback switch is counted and stated (report and local explanations)."""
    assert deletion_status((0.01, 0.2), CHECKS_VERSION) == "pass"
    assert deletion_status((-0.03, 0.07), CHECKS_VERSION) == "inconclusive"
    assert deletion_status((-0.1, DELETION_NO_GAIN - 1e-9), CHECKS_VERSION) == "fail"
    assert deletion_status((-0.03, 0.07), "explanation-checks/3") == "fail"  # older reports keep their rule
    assert (
        deletion_status(None, CHECKS_VERSION) == "inconclusive" and CHECKS_VERSION == "explanation-checks/4"
    )

    # the report validator applies the rule of the version a report records
    nlp = setup(project, "nlp_demo", "baseline")
    base = build_report(nlp.paths, nlp.digest).model_dump(mode="python")

    def forged(status: str, version: str) -> dict[str, Any]:
        data = {**base, "checks": [dict(c) for c in base["checks"]]}
        data["methods"] = [
            {**m, "version": version} if m["name"] == "faithfulness_checks" else m for m in base["methods"]
        ]
        d = next(c for c in data["checks"] if c["name"] == "deletion")
        d.update(status=status, value=0.02, ci_low=-0.03, ci_high=0.07, threshold=0.0)
        checks = [CheckResult.model_validate(c) for c in data["checks"]]
        data.update(status=status_of(checks), reasons=reasons_for(checks))
        return data

    assert ExplanationReport.model_validate(forged("inconclusive", CHECKS_VERSION)).status == "inconclusive"
    with pytest.raises(ValueError, match="deletion: status fail but its numbers give inconclusive"):
        ExplanationReport.model_validate(forged("fail", CHECKS_VERSION))
    assert ExplanationReport.model_validate(forged("fail", "explanation-checks/3")).status == "unfaithful"
    with pytest.raises(ValueError, match="deletion: status inconclusive but its numbers give fail"):
        ExplanationReport.model_validate(forged("inconclusive", "explanation-checks/3"))

    # forecast hgb-lag: an exact explanation whose deletion test cannot tell its order from a random one
    s = setup(project, "forecast_demo", "comparison")
    report = build_report(s.paths, s.digest)
    checks = {c.name: c for c in report.checks}
    d = checks["deletion"]
    assert d.status == "inconclusive" and d.ci_low is not None and d.ci_high is not None
    assert d.ci_low <= 0.0 and d.ci_high >= DELETION_NO_GAIN
    assert report.status == "inconclusive" and checks["completeness"].status == "pass"
    assert all(c.status == "pass" for n, c in checks.items() if n != "deletion")
    # fallback counts, computed here from the candidate's own outputs on the same sampled rows
    units = s.ctx.units
    requests = [s.ctx.requests[int(i)] for i in sample_indices(len(s.ctx.requests), 200, 0)]
    whole = (1 << 5) - 1
    own = [o["fallback"] for o in predict(s.predictor, requests)]
    ref = [o["fallback"] for o in predict(s.predictor, [units.compose(r, 0) for r in requests])]
    alone = [
        [o["fallback"] for o in predict(s.predictor, [units.compose(r, whole ^ (1 << i)) for r in requests])]
        for i in range(5)
    ]
    want = FallbackSummary(
        names=["seasonal_naive"],
        rows=sum(own),
        reference_rows=sum(ref),
        by_unit=[
            UnitFallback(unit=n, switches=sum(a != b for a, b in zip(alone[i], own, strict=True)))
            for i, n in enumerate(fc.UNITS)
        ],
    )
    assert report.fallback == want
    assert 0 < want.rows < 200 and want.reference_rows == 200  # some rows already; v(0) always
    switches = {u.unit: u.switches for u in want.by_unit}
    assert switches["demand_last_24h"] > 0 and switches["demand_week_before"] > 0
    note = fallback_note(want, 200)
    assert note is not None and report.warnings[-1] == note and "interaction" in note
    # local explanations state the basis of the request and of the reference, and the switching units
    picked = [requests[own.index(True)], requests[own.index(False)]]
    locs = explain_local(s.paths, s.digest, picked)
    for req, loc in zip(picked, locs, strict=True):
        out = predict(s.predictor, [req])[0]
        reference = predict(s.predictor, [units.compose(req, 0)])[0]
        singles = predict(s.predictor, [units.compose(req, whole ^ (1 << i)) for i in range(5)])
        assert loc.basis == ("fallback" if out["fallback"] else "model")
        assert loc.fallback == ("seasonal_naive" if out["fallback"] else "none")
        assert loc.reference_fallback == ("seasonal_naive" if reference["fallback"] else "none")
        assert loc.fallback_units == [
            n for n, o in zip(fc.UNITS, singles, strict=True) if o["fallback"] != out["fallback"]
        ]
        assert loc.explained == "prediction" and completeness_holds(loc)


def test_recommendation_country_is_never_taken_from_a_removed_basket(
    project: Callable[[str], m3.Trained],
) -> None:
    """Finding 4: when the latest remaining invoice is not in the split, R4 cannot be looked up: the
    country is null (and the local explanation says so), never the removed basket's; a transplant refuses."""
    s = setup(project, "recommendation_demo", "comparison")
    country = invoice_country(s.paths)
    requests = [s.ctx.requests[i] for i in range(len(s.ctx.requests))]
    req = next(r for r in requests if len(baskets_latest_first(r["history"])) >= 3)
    first, second, third = baskets_latest_first(req["history"])[:3]
    alien = "ZZ-NOT-IN-SPLIT"
    record = {
        **req,
        "history": [
            {**x, "invoice_no": alien} if x["invoice_no"] == second else dict(x) for x in req["history"]
        ],
    }
    local = s.ctx.local_units
    assert isinstance(local, rc.BasketUnits)
    m = len(local.units(record))
    whole = (1 << m) - 1
    assert local.compose(record, whole)["country"] == record["country"]  # the request's own latest line
    assert local.compose(record, whole ^ 0b1)["country"] is None  # the latest remaining invoice is unknown
    assert local.compose(record, whole ^ 0b11)["country"] == country[third]  # known again
    assert record["country"] is not None and country[first] == record["country"]
    glob = s.ctx.units
    assert isinstance(glob, rc.RecencyUnits)
    assert glob.compose(record, 0b1110)["country"] is None  # latest basket removed: same rule
    assert accepted(s.predictor, [local.compose(record, whole ^ 0b1)]) == 1
    loc, plain = explain_local(s.paths, s.digest, [record, req])
    assert len(loc.notes) == 1 and loc.notes[0].startswith("1 of the baskets that can become the latest")
    assert plain.notes == [] and alien not in " ".join(loc.notes)
    donor = {
        **req,
        "history": [
            {**x, "invoice_no": alien} if x["invoice_no"] == first else dict(x) for x in req["history"]
        ],
    }
    with pytest.raises(UnitError, match="has no Country in the split; refused") as refused:
        glob.transplant(req, donor, 0)  # the alien basket becomes the latest line
    assert alien not in str(refused.value)


@dataclasses.dataclass
class _Echo:
    """A toy predictor: score = x; `mutate` edits its inputs in place (a misbehaving candidate)."""

    mutate: bool = False
    seen: list[int] = dataclasses.field(default_factory=list)

    @property
    def info(self) -> Any:
        from mlops_factory.interfaces.predictor import PredictorInfo

        return PredictorInfo(
            case="nlp_demo",
            candidate="sha256:" + "a" * 64,
            model_id="echo",
            model_version=1,
            input_schema="sha256:" + "b" * 64,
            output_schema="sha256:" + "c" * 64,
            preprocess_version="echo-1",
            max_batch=64,
        )

    def validate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        return [dict(r) for r in records]

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        out = [
            {"score": float(r["x"]), "items": ["a", "b"], "scores": [2.0, 1.0], "fallback": "none"}
            for r in records
        ]
        self.seen += [id(r) for r in records]
        if self.mutate:
            for r in records:
                r["x"] = 999.0  # type: ignore[index]
        return out

    def warmup(self) -> None:
        return None


def test_scrambled_control_is_not_steered_by_a_mutating_candidate() -> None:
    """Finding 5: the randomization control hashes a snapshot taken before the candidate runs, and the
    candidate gets its own copies (default field scramble and the recommendation scramble hook)."""
    records = [{"x": float(i)} for i in range(6)]
    kept = [dict(r) for r in records]
    for hook in (None, rc.scramble):
        honest = ScrambledPredictor(_Echo(), ("score",), seed=3, low=0.0, high=1.0, scramble=hook)
        bad_inner = _Echo(mutate=True)
        steered = ScrambledPredictor(bad_inner, ("score",), seed=3, low=0.0, high=1.0, scramble=hook)
        assert honest.predict(records) == steered.predict(records)
        assert records == kept  # the caller's records are not edited either
        assert not set(bad_inner.seen) & {id(r) for r in records}
