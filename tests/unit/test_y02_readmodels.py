"""Y02-S3 (and the model guard of Y02-S2): the read models state what they measured.

Checked here, on temporary projects only (no network, never the real `.factory/`):

* a `Measure` is `measured` exactly when it has a value; a value that is not there carries a reason and
  never 0, an empty string or an empty list (the dashboard's five other states keep their names as the
  reason); `refused` is only for evidence that does not verify;
* the dashboard's values are converted, not recomputed: state, value, unit, n and note survive;
* a list that cannot be read has no total (`not_measured`), a readable empty list has a measured 0;
* a page never exceeds 100 items (a bigger `limit` is refused, never clamped), offsets slice the list,
  `total` is the whole list's size and unknown query parameters are refused;
* the response models pass the Y01 guard (and a model that would carry free text still cannot be
  defined), the note type rejects text, ids and digests reject anything else;
* a candidate document whose bytes do not match its digest is listed by digest with every value
  refused; v1 candidates show `legacy`; the Model Card and explanations are `not_measured` until they
  exist;
* nothing is written: the control ledger does not change by any read, a missing ledger is not created,
  and the read-only connection refuses a write.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import ValidationError

from mlops_factory.canonical import canonical_bytes
from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.console.readmodels import api
from mlops_factory.console.readmodels import candidates as cand
from mlops_factory.console.readmodels.build import (
    Sources,
    measure_of,
    measured_value,
    missing_value,
    note_of,
    refused_measure,
)
from mlops_factory.console.readmodels.dashboard import (
    DashboardCache,
    DashboardUnavailable,
    ReadModels,
)
from mlops_factory.console.readmodels.ledger import open_reader
from mlops_factory.console.readmodels.models import (
    MAX_PAGE_SIZE,
    CaseFilterQuery,
    JobQuery,
    Measure,
    Paged,
    PageQuery,
)
from mlops_factory.console.schemas import (
    ConsoleResponse,
    all_response_models,
    model_problems,
)
from mlops_factory.control.budget import Budget
from mlops_factory.control.db import connect, migrate
from mlops_factory.control.ledger import Ledger
from mlops_factory.obs.dashboard.model import STATES, measured, missing
from mlops_factory.paths import FactoryPaths

DIGEST_A = "sha256:" + "a" * 64
SRC = ["src-0123456789ab"]


# ----------------------------------------------------------------------------- helpers


def bare(tmp_path: Path, *, ledger: bool = True) -> FactoryPaths:
    """A project root with the repository's contracts and (by default) a migrated, empty ledger."""
    from mlops_factory.testing.kits.feedback import bare_project

    paths = bare_project(tmp_path)
    if ledger:
        conn = connect(paths.control_db)
        migrate(conn)
        conn.close()
    return paths


def ledger_bytes(paths: FactoryPaths) -> str:
    return hashlib.sha256(paths.control_db.read_bytes()).hexdigest()


def put_candidate(paths: FactoryPaths, doc: dict[str, Any], *, tamper: bool = False, v: int = 1) -> str:
    """A candidate document in the lineage store under its digest (tampered: other bytes after)."""
    data = canonical_bytes(doc)
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    target = paths.lineage / "docs" / f"candidate-v{v}" / f"{digest.removeprefix('sha256:')}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data + (b" " if tamper else b""))
    return digest


def candidate_doc(case: str, n: int, *, version: int | None = 7, created_day: int = 1) -> dict[str, Any]:
    return {
        "schema_version": "factory.candidate/v1",
        "case": case,
        "model_id": f"model-{n}",
        "created_at": f"2026-11-{created_day:02d}T09:00:00Z",
        "run": {"mlflow_model_name": f"{case}-reg", "mlflow_model_version": version},
    }


def values_of(row: Any) -> dict[str, Measure]:
    return {v.metric: v for v in row.values}


# ----------------------------------------------------------------------------- Measure


@pytest.mark.parametrize(
    "fields",
    [
        {"state": "measured", "value": None},  # measured without a value
        {"state": "measured", "value": 1, "reason": "unavailable"},  # measured with a reason
        {"state": "not_measured", "value": 0, "reason": "unavailable"},  # a number for an unmeasured value
        {"state": "not_measured", "value": "", "reason": "unavailable"},
        {"state": "not_measured", "value": None, "reason": None},  # no reason
        {"state": "not_measured", "value": None, "reason": "integrity_mismatch"},  # that is refused
        {"state": "refused", "value": None, "reason": "unavailable"},  # refused for an ordinary gap
        {"state": "refused", "value": 3, "reason": "unreadable"},
        {"state": "refused", "value": None, "reason": None},
    ],
)
def test_a_measure_cannot_say_something_its_state_does_not(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Measure(metric="m", unit="count", source_ids=SRC, **fields)


def test_a_measure_with_a_zero_is_measured_not_missing() -> None:
    m = Measure(metric="m", unit="count", source_ids=SRC, state="measured", value=0)
    assert m.value == 0 and m.reason is None
    r = Measure(metric="m", unit="count", source_ids=SRC, state="refused", reason="integrity_mismatch")
    assert r.value is None and r.state == "refused"


def test_a_measure_names_at_least_one_source() -> None:
    with pytest.raises(ValidationError):
        Measure(metric="m", unit="count", source_ids=[], state="measured", value=1)
    with pytest.raises(ValidationError):
        Measure(metric="m", unit="count", source_ids=["not-a-source"], state="measured", value=1)


def test_every_dashboard_state_other_than_measured_is_not_measured_with_that_reason() -> None:
    src = Sources()
    sid = src.book.rows("jobs", {"x": 1})
    ok = measure_of(measured("attempts", 5, "count", [sid], n=5, note="nearest-rank"), src)
    assert (ok.state, ok.value, ok.reason, ok.unit, ok.n, ok.note) == (
        "measured",
        5,
        None,
        "count",
        5,
        "nearest-rank",
    )
    assert ok.source_ids == [sid]
    for state in STATES:
        if state == "measured":
            continue
        m = measure_of(missing("p95", state, "ms", [sid], n=0, note="no observations"), src)  # type: ignore[arg-type]
        assert (m.state, m.value, m.reason, m.n) == ("not_measured", None, state, 0), state
        assert m.note == "no observations"
    assert {s.id for s in src.items()} == {sid}  # the sources the values name are the ones listed


def test_a_zero_count_that_the_dashboard_could_not_measure_stays_unmeasured() -> None:
    src = Sources()
    sid = src.book.rows("prediction_events")
    unavailable = missing("attempts", "unavailable", "count", [sid])
    got = measure_of(unavailable, src)
    assert got.value is None and got.state == "not_measured" and got.reason == "unavailable"
    assert measure_of(measured("attempts", 0, "count", [sid]), src).value == 0  # a measured 0 is a 0


def test_missing_and_refused_builders_never_carry_a_value() -> None:
    src = Sources()
    sid = src.book.file("lineage/docs/candidate-v1/x.json", None, kind="document")
    m = missing_value("registry_version", "not_recorded", "version", [sid], src, note="no release recorded")
    assert (m.state, m.value, m.reason, m.note) == (
        "not_measured",
        None,
        "not_recorded",
        "no release recorded",
    )
    free = missing_value("registry_version", "not_recorded", "version", [sid], src, note="none recorded here")
    assert str(free.note).startswith("text-sha256:")  # a phrase outside the registry is a marker
    r = refused_measure("registry_version", "integrity_mismatch", "version", [sid], src=src)
    assert (r.state, r.value, r.reason) == ("refused", None, "integrity_mismatch")
    assert measured_value("n", 0, "count", [sid], src).state == "measured"
    assert [s.id for s in src.items()] == [sid]


def test_notes_are_phrases_never_text() -> None:
    assert note_of("no observations") == "no observations"
    assert note_of(None) is None
    for text in ("Click here now!!! free prize", "a" * 201, "line one\nline two", "<b>sms</b> body こん"):
        out = note_of(text)
        assert out is not None and out.startswith("text-sha256:") and text not in out
    with pytest.raises(ValidationError):  # the type itself refuses it too
        Measure(metric="m", unit="u", source_ids=SRC, state="measured", value=1, note="Hello world!")
    with pytest.raises(ValidationError):
        Measure(metric="m", unit="u", source_ids=SRC, state="measured", value=1, note="x" * 201)


def test_string_values_are_identifiers_or_digests_only() -> None:
    assert Measure(metric="m", unit="u", source_ids=SRC, state="measured", value="native_logical").value
    for bad in ("two words", "a\nb", "x" * 257, ""):
        with pytest.raises(ValidationError):
            Measure(metric="m", unit="u", source_ids=SRC, state="measured", value=bad)
    src = Sources()
    sid = src.book.rows("t")
    shown = measured_value("v", "free text from a record", "text", [sid], src)
    assert str(shown.value).startswith("text-sha256:")  # the dashboard's rule: digested, not shown


# ----------------------------------------------------------------------------- the model guard


def test_every_response_model_of_the_read_api_passes_the_y01_guard() -> None:
    models = [m for m in all_response_models() if m.__module__.startswith("mlops_factory.console.readmodels")]
    assert len(models) >= 15
    for m in models:
        assert model_problems(m) == [], m.__name__
        assert m.model_config.get("extra") == "forbid" and m.model_config.get("frozen") is True
    # a model that could hold free text still cannot be defined next to them (the guard was not relaxed)
    with pytest.raises(TypeError, match="free string"):

        class Leaky(ConsoleResponse):
            summary: str

    with pytest.raises(TypeError, match="raw data"):

        class LeakyToo(ConsoleResponse):
            sms_text: int


def test_models_have_no_field_named_like_raw_data() -> None:
    from mlops_factory.console.schemas import forbidden_field_reason

    for m in all_response_models():
        if m.__module__.startswith("mlops_factory.console.readmodels"):
            for name in m.model_fields:
                assert forbidden_field_reason(name) is None, (m.__name__, name)


def test_the_openapi_of_the_app_lists_the_read_routes_as_get_only() -> None:
    from mlops_factory.console.app import openapi_document

    doc = openapi_document()
    reads = [p for p in doc["paths"] if p not in ("/api/health", "/api/session", "/api/me", "/api/csrf")]
    assert len(reads) >= 14
    for path in reads:
        assert set(doc["paths"][path]) == {"get"}, path
    for name in (
        "/api/overview",
        "/api/cases",
        "/api/candidates",
        "/api/candidates/{digest}",
        "/api/releases",
        "/api/inference",
        "/api/drift",
        "/api/feedback",
        "/api/review-queue",
        "/api/ledger/jobs",
        "/api/ledger/budget",
        "/api/kill-switch",
    ):
        assert name in doc["paths"], name


# ----------------------------------------------------------------------------- pagination


def test_a_page_never_exceeds_the_hard_maximum_and_is_refused_not_clamped() -> None:
    assert MAX_PAGE_SIZE == 100
    assert PageQuery().limit == 50 and PageQuery().offset == 0
    assert PageQuery(limit=100).limit == 100
    for bad in ({"limit": 101}, {"limit": 0}, {"limit": -1}, {"offset": -1}, {"offset": 1_000_001}, {"x": 1}):
        with pytest.raises(ValidationError):
            PageQuery(**bad)
    with pytest.raises(ValidationError):
        CaseFilterQuery(case="not-a-case")
    with pytest.raises(ValidationError):
        JobQuery(state="exploding")
    assert JobQuery(case="fraud_demo", state="running").state == "running"
    assert Paged.model_fields["limit"].metadata  # the response bounds its own limit too
    with pytest.raises(ValidationError):
        Paged(
            total=Measure(metric="total", unit="count", source_ids=SRC, state="measured", value=1),
            offset=0,
            limit=101,
        )


def test_candidate_pages_slice_the_list_and_total_is_the_whole(tmp_path: Path) -> None:
    paths = bare(tmp_path)
    digests = [put_candidate(paths, candidate_doc("fraud_demo", n, created_day=n + 1)) for n in range(7)]
    put_candidate(paths, candidate_doc("anomaly_demo", 99, created_day=20))
    rm = ReadModels(paths)
    everything = api.candidates(rm, CaseFilterQuery(limit=100))
    assert everything.total.value == 8 and len(everything.items) == 8
    fraud_all = api.candidates(rm, CaseFilterQuery(limit=100, case="fraud_demo"))
    assert fraud_all.total.value == 7
    order = [i.candidate for i in fraud_all.items]
    assert order == [digests[n] for n in (6, 5, 4, 3, 2, 1, 0)]  # newest first
    pages = [api.candidates(rm, CaseFilterQuery(limit=3, offset=o, case="fraud_demo")) for o in (0, 3, 6, 9)]
    assert [len(p.items) for p in pages] == [3, 3, 1, 0]
    assert [i.candidate for p in pages for i in p.items] == order  # no item twice, none lost
    for p in pages:
        assert p.total.value == 7 and p.limit == 3 and p.max_limit == 100
    assert pages[0].offset == 0 and pages[3].offset == 9
    assert pages[3].items == []  # past the end: empty, and the total still says 7


def test_job_pages_filters_and_total(tmp_path: Path) -> None:
    paths = bare(tmp_path)
    with Ledger(paths.control_db) as led:
        for i in range(5):
            job, _ = led.submit_job("train", f"k{i}", {"i": i}, actor="t", case_id="fraud_demo")
            if i < 2:
                led.transition(job.job_id, "reserved", expected_version=job.version, actor="t")
        led.submit_job("train", "other", {"i": 9}, actor="t", case_id="nlp_demo")
    rm = ReadModels(paths)

    def rows(q: JobQuery) -> tuple[Any, list[Any]]:
        resp = api.jobs(rm, q)
        assert resp.items is not None
        return resp, resp.items

    allj, all_items = rows(JobQuery(limit=100))
    assert allj.total.value == 6 and len(all_items) == 6
    ids = [r.dimensions["job_id"] for r in all_items]
    assert len(set(ids)) == 6
    (_first, first_items), (second, second_items) = rows(JobQuery(limit=4)), rows(JobQuery(limit=4, offset=4))
    assert [r.dimensions["job_id"] for r in first_items + second_items] == ids
    assert (len(first_items), len(second_items), second.total.value) == (4, 2, 6)
    planned, planned_items = rows(JobQuery(state="planned", limit=100))
    assert planned.total.value == 4 and {r.dimensions["state"] for r in planned_items} == {"planned"}
    fraud = api.jobs(rm, JobQuery(case="fraud_demo", state="reserved", limit=100))
    assert fraud.total.value == 2
    none = api.jobs(rm, JobQuery(case="vision_demo", limit=100))
    assert none.items == [] and none.total.value == 0 and none.total.state == "measured"


# ----------------------------------------------------------------------------- unmeasured stays unmeasured


def test_a_missing_ledger_gives_unmeasured_everything_and_is_not_created(tmp_path: Path) -> None:
    paths = bare(tmp_path, ledger=False)
    assert not paths.control_db.exists()
    rm = ReadModels(paths)
    jobs = api.jobs(rm, JobQuery())
    assert jobs.items is None and jobs.total.state == "not_measured" and jobs.total.value is None
    assert jobs.total.reason == "unavailable"
    assert jobs.ledger.present is False and jobs.ledger.problem_code == "ledger_missing"
    for page in (
        api.permits(rm, PageQuery()),
        api.experiments(rm, PageQuery()),
        api.operations(rm, PageQuery()),
    ):
        assert (
            page.items is None and page.total.state == "not_measured" and page.total.reason == "unavailable"
        )
    ov = api.overview(rm)
    assert ov.running is None and ov.running_total.state == "not_measured"
    assert ov.release_operations_active is None
    assert ov.release_operations_active_total.state == "not_measured"
    assert ov.kill_switch.state == "not_measured" and ov.kill_switch.value is None
    assert ov.kill_switch.reason == "unavailable"
    assert all(v.state == "not_measured" and v.value is None for r in ov.requests for v in r.values)
    for q in (api.inference, api.feedback, api.review_queue):
        resp = q(rm, PageQuery(limit=100))
        measures = [v for r in resp.items for v in r.values]
        assert measures and all(v.state == "not_measured" and v.value is None for v in measures)
        assert {v.reason for v in measures} == {"unavailable"}
        assert resp.total.state == "measured" and resp.total.value == len(resp.items)
    drift = api.drift(rm, PageQuery(limit=100))  # no drift report and no ledger: no row, and no total
    assert drift.items == [] and drift.total.state == "not_measured" and drift.total.value is None
    assert not paths.control_db.exists()  # reading never creates the ledger


def test_an_empty_current_ledger_is_not_zero(tmp_path: Path) -> None:
    paths = bare(tmp_path)
    rm = ReadModels(paths)
    ov = api.overview(rm)
    assert ov.kill_switch.state == "measured" and ov.kill_switch.value == "clear"
    cost = {m.metric: m for m in ov.claude_cost}
    assert cost["claude_cost_usd"].state == "not_measured" and cost["claude_cost_usd"].value is None
    assert cost["claude_cost_usd"].estimated is True
    assert ov.running == [] and ov.running_total.state == "not_measured" and ov.running_total.n == 0
    (req,) = ov.requests
    assert [v.state for v in req.values] == ["not_measured"] and req.values[0].value is None
    assert ov.profile.state == "measured"
    ks = api.kill_switch(rm)
    assert ks.kill_switch.value == "clear"
    assert (
        ks.set_by.state == "not_measured" and ks.set_by.reason == "not_applicable"
    )  # a clear switch has none
    assert ks.since.value is None
    assert ks.last_changed_by.reason == "not_recorded" and ks.last_changed_at.value is None
    inf = api.inference(rm, PageQuery())
    got = {v.metric: v for r in inf.items for v in r.values}
    assert got["events_recorded"].state == "measured" and got["events_recorded"].value == 0
    for metric in ("export_high_water", "events_not_exported"):
        assert got[metric].state == "not_measured" and got[metric].value is None, metric
    assert api.drift(rm, PageQuery()).total.state == "not_measured"
    jobs = api.jobs(rm, JobQuery())
    assert jobs.total.state == "measured" and jobs.total.value == 0 and jobs.items == []
    assert all(v.state == "not_measured" for r in jobs.aggregates for v in r.values)


def test_a_kill_switch_that_was_set_is_measured_with_who_and_when(tmp_path: Path) -> None:
    from mlops_factory.approval.tokens import register_actor
    from mlops_factory.contracts.base import Role

    paths = bare(tmp_path)
    register_actor(paths, "alice", Role.reviewer)
    with Ledger(paths.control_db) as led:
        Budget(led).set_flag("stop", "1", actor="alice", reason="some free text reason that is not shown")
    ks = api.kill_switch(ReadModels(paths))
    assert ks.kill_switch.value == "set" and ks.kill_switch.state == "measured"
    assert ks.set_by.value == "alice" and ks.set_by.state == "measured"  # a registered actor, by name
    assert ks.since.state == "measured" and ks.since.value == ks.last_changed_at.value
    assert ks.last_changed_by.value == "alice"
    assert "some free text" not in ks.model_dump_json()
    # an actor that is not in the registry is a marker, whatever the ledger says
    with Ledger(paths.control_db) as led:
        Budget(led).set_flag("stop", "1", actor="sk-live-0a1b2c3d4e", reason="x")
    other = api.kill_switch(ReadModels(paths))
    assert str(other.set_by.value).startswith("text-sha256:") and "sk-live" not in other.model_dump_json()


def test_the_kill_switch_is_read_now_not_from_the_cache(tmp_path: Path) -> None:
    """A stop engaged (or cleared) is seen by the very next request, whatever the dashboard cache holds:
    the dashboard here is a build from before the change and its cache never expires."""
    from mlops_factory.obs.dashboard.collect import build

    paths = bare(tmp_path)
    stale = build(paths)  # the dashboard of a ledger whose switch is clear
    rm = ReadModels(paths, ttl_s=1e9, builder=lambda _p: stale)
    assert api.kill_switch(rm).kill_switch.value == "clear"
    for step, (value, expect) in enumerate((("1", "set"), ("0", "clear"), ("1", "set"))):
        with Ledger(paths.control_db) as led:
            Budget(led).set_flag("stop", value, actor="alice", reason=f"step {step}")
        ks = api.kill_switch(rm)
        assert ks.kill_switch.value == expect, step
        assert api.overview(rm).kill_switch.value == expect, step  # the overview too
        assert (ks.set_by.state == "measured") == (expect == "set")  # set_by and since only while set
        assert (ks.since.state == "measured") == (expect == "set")
        assert ks.last_changed_at.state == "measured"  # the last change is kept either way
    # the dashboard's own value (the stale one) is "clear": the endpoints did not use it
    flag = next(v for r in stale.rows if r.section == "budget" for v in r.values if v.metric == "kill_switch")
    assert flag.value == "clear"


def test_running_jobs_and_budget_holds_are_not_served_from_a_stale_cache(tmp_path: Path) -> None:
    paths = bare(tmp_path)
    clock = [0.0]
    cache_builds: list[int] = []
    from mlops_factory.obs.dashboard.collect import build

    def builder(p: FactoryPaths) -> Any:
        cache_builds.append(1)
        return build(p)

    rm = ReadModels(paths, ttl_s=1e9, clock=lambda: clock[0], builder=builder)
    assert api.overview(rm).running_total.state == "not_measured"
    with Ledger(paths.control_db) as led:
        job, _ = led.submit_job("train", "k", {"i": 1}, actor="t", case_id="fraud_demo")
        job = led.transition(job.job_id, "reserved", expected_version=job.version, actor="t")
        led.transition(job.job_id, "running", expected_version=job.version, actor="t")
        budget = Budget(led)
        budget.set_limits("session:claude", {"llm_usd_estimated": 5.0}, source="test")
        budget.reserve(["session:claude"], {"llm_usd_estimated": 2.0}, key="hold", actor="t")
    clock[0] += 0.001  # a request that arrives after the change
    ov = api.overview(rm)
    assert ov.running_total.value == 1 and len(ov.running or []) == 1  # live
    held = next(m for m in api.overview(rm).claude_cost if m.metric == "claude_cost_held_usd")
    assert held.state == "measured" and held.value == pytest.approx(2.0)  # a build after the request
    clock[0] += 0.001
    row = next(r for r in api.budget(rm).items if r.dimensions.get("scope") == "session:claude")
    assert next(v for v in row.values if v.metric == "held").value == pytest.approx(2.0)
    jobs = api.jobs(rm, JobQuery())
    assert next(v for r in jobs.aggregates for v in r.values if v.metric == "running").value == 1
    assert len(cache_builds) >= 3  # these endpoints asked for fresh builds
    # the cached endpoints are not rebuilt within the ttl
    before = len(cache_builds)
    api.inference(rm, PageQuery())
    api.inference(rm, PageQuery())
    assert len(cache_builds) in (before, before + 1)


# ----------------------------------------------------------------------------- candidates


def test_v1_candidates_show_legacy_and_the_registry_version_is_a_number(tmp_path: Path) -> None:
    paths = bare(tmp_path)
    d = put_candidate(paths, candidate_doc("fraud_demo", 1, version=7))
    item = api.candidate(ReadModels(paths), d)
    assert item is not None
    c = item.item
    assert c.integrity == "verified" and c.case == "fraud_demo" and c.candidate == d
    assert (c.inference_backend.state, c.inference_backend.value) == ("measured", "legacy")
    assert c.backend_format.value == "legacy"
    assert (c.registry_version.state, c.registry_version.value) == ("measured", 7)
    assert c.registry_model.value == "fraud_demo-reg"
    # nothing generated yet: pending, never an empty "ok"
    assert c.model_card.state == "not_measured" and c.model_card.value is None
    assert c.explanation.state == "not_measured" and c.explanation_reports.value is None


def test_a_v2_candidate_shows_its_recorded_backend_and_a_missing_version_is_not_zero(tmp_path: Path) -> None:
    paths = bare(tmp_path)
    doc = candidate_doc("fraud_demo", 2, version=None)
    doc["schema_version"] = "factory.candidate/v2"
    doc["inference_backend"] = {
        "kind": "xgboost",
        "library": "xgboost",
        "version": "3.0.0",
        "format": "ubjson",
    }
    d = put_candidate(paths, doc, v=2)
    got = api.candidate(ReadModels(paths), d)
    assert got is not None
    c = got.item
    assert (c.inference_backend.value, c.backend_format.value) == ("xgboost", "ubjson")
    assert c.registry_version.state == "not_measured" and c.registry_version.value is None
    assert c.registry_version.reason == "not_recorded"


def test_the_model_card_and_explanations_are_shown_when_they_exist(tmp_path: Path) -> None:
    paths = bare(tmp_path)
    doc = candidate_doc("fraud_demo", 3)
    d = put_candidate(paths, doc)
    hexd = d.removeprefix("sha256:")[:16]
    card = paths.reports / "model-cards" / "fraud_demo" / f"model-3-{hexd}.md"
    card.parent.mkdir(parents=True)
    card.write_text("# Model Card\nsome words that are never returned\n", encoding="utf-8")
    for i, status in enumerate(("faithful", "unfaithful", "faithful")):
        report = canonical_bytes({"candidate": d, "status": status, "seed": i})
        name = hashlib.sha256(report).hexdigest()
        target = paths.lineage / "docs" / cand.EXPLANATION_KIND / f"{name}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(report)
    # a report whose bytes do not match its name is not counted
    bogus = paths.lineage / "docs" / cand.EXPLANATION_KIND / ("b" * 64 + ".json")
    bogus.write_bytes(canonical_bytes({"candidate": d, "status": "faithful"}))
    got = api.candidate(ReadModels(paths), d)
    assert got is not None
    c = got.item
    assert c.model_card.state == "measured"
    assert c.model_card.value == "sha256:" + hashlib.sha256(card.read_bytes()).hexdigest()
    assert (c.explanation_reports.value, c.explanation.value) == (3, "unfaithful")  # the worst status
    assert c.explanation.n == 3
    assert "some words" not in got.model_dump_json()


def test_a_candidate_whose_bytes_do_not_match_its_digest_is_refused(tmp_path: Path) -> None:
    paths = bare(tmp_path)
    good = put_candidate(paths, candidate_doc("fraud_demo", 1))
    bad = put_candidate(paths, candidate_doc("fraud_demo", 2), tamper=True)
    unreadable_name = "c" * 64
    junk = paths.lineage / "docs" / "candidate-v1" / f"{unreadable_name}.json"
    junk.write_bytes(b"not json")
    page = api.candidates(ReadModels(paths), CaseFilterQuery(limit=100))
    by = {i.candidate: i for i in page.items}
    assert by[good].integrity == "verified"
    assert by[bad].integrity == "digest_mismatch" and by[bad].case is None and by[bad].model_id is None
    refused = [by[bad].registry_version, by[bad].inference_backend, by[bad].model_card, by[bad].explanation]
    assert all(m.state == "refused" and m.reason == "integrity_mismatch" and m.value is None for m in refused)
    other = by["sha256:" + unreadable_name]
    assert other.integrity == "digest_mismatch"  # the bytes cannot hash to that name either
    # a candidate that is not there is not invented
    assert api.candidate(ReadModels(paths), "sha256:" + "d" * 64) is None
    assert api.candidate(ReadModels(paths), "not-a-digest") is None


def test_no_candidate_store_means_no_total_not_a_total_of_zero(tmp_path: Path) -> None:
    paths = bare(tmp_path)
    page = api.candidates(ReadModels(paths), CaseFilterQuery())
    assert page.items == [] and page.total.state == "not_measured" and page.total.value is None
    cases = api.cases(ReadModels(paths))
    assert [c.case for c in cases.items] == list(CASES)
    for c in cases.items:
        assert c.candidate_count.state == "not_measured" and c.candidate_count.value is None
        assert c.newest_candidate.value is None and c.current_candidate.value is None
        assert c.current_candidate.reason == "not_recorded"
        assert c.route_generation.state == "not_measured"
    put_candidate(paths, candidate_doc("nlp_demo", 1))
    cases = api.cases(ReadModels(paths))
    by = {c.case: c for c in cases.items}
    assert by["nlp_demo"].candidate_count.value == 1 and by["nlp_demo"].newest_candidate.state == "measured"
    assert (
        by["fraud_demo"].candidate_count.value == 0 and by["fraud_demo"].candidate_count.state == "measured"
    )


def test_cases_show_contract_versions_and_models_from_the_contracts(tmp_path: Path) -> None:
    paths = bare(tmp_path)
    items = {c.case: c for c in api.cases(ReadModels(paths)).items}
    anomaly = items["anomaly_demo"]
    names = {e.name for e in anomaly.contracts}
    assert {"business", "data", "evaluation", "experiment", "experiment.v2"} <= names
    from mlops_factory.contracts.registry import load_document

    for entry in anomaly.contracts:
        doc = load_document(paths.root / "contracts" / "cases" / "anomaly_demo" / f"{entry.name}.yaml")
        assert entry.version.value == doc.schema_version  # type: ignore[attr-defined]
        assert entry.digest.value == doc.content_digest()
    assert anomaly.baseline_model.value == "robust-distance"
    assert "iforest" in {m.value for m in anomaly.comparison_models}
    # a broken contract is refused, and the models are then not guessed from an older one
    broken = paths.root / "contracts" / "cases" / "anomaly_demo" / "experiment.v2.yaml"
    broken.write_text("schema_version: factory.contract.experiment/v2\ncase: [unclosed\n", encoding="utf-8")
    again = {c.case: c for c in api.cases(ReadModels(paths)).items}["anomaly_demo"]
    entry = next(e for e in again.contracts if e.name == "experiment.v2")
    assert entry.version.state == "refused" and entry.version.reason == "unreadable"
    assert again.baseline_model.state == "refused" and again.baseline_model.value is None
    # a case with no contract directory is unmeasured
    shutil.rmtree(paths.root / "contracts" / "cases" / "vision_demo")
    vision = {c.case: c for c in api.cases(ReadModels(paths)).items}["vision_demo"]
    assert vision.contracts == []
    assert vision.baseline_model.state == "not_measured" and vision.baseline_model.reason == "unavailable"


# ----------------------------------------------------------------------------- permits


def test_permit_status_follows_the_approval_stores_rules() -> None:
    now = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)
    issued, expires = now - timedelta(hours=1), now + timedelta(hours=1)
    none: frozenset[str] = frozenset()

    def status(pid: str = "p", i: Any = issued, e: Any = expires, **kw: Any) -> str:
        return api.permit_status(pid, i, e, now=now, **({"revoked": none, "used": none} | kw))

    assert status() == "active"
    assert status(e=now) == "expired"  # `now >= expires_at` (the store's rule)
    assert status(e=now - timedelta(seconds=1)) == "expired"
    assert status(e=now + timedelta(microseconds=1)) == "active"
    assert status(i=now + timedelta(seconds=1)) == "not_yet_valid"  # `now < issued_at`
    assert status(i=now) == "active"
    assert status(used=frozenset({"p"})) == "used"  # a release record, a use or an online experiment
    assert status(revoked=frozenset({"p"})) == "revoked"
    assert status(revoked=frozenset({"p"}), used=frozenset({"p"}), e=now) == "revoked"  # revoked wins
    assert status(used=frozenset({"p"}), e=now) == "used"
    # garbage and timezone-naive times are `unknown`, never `active`, and never an error
    assert status(e=None) == "unknown" and status(i=None) == "unknown"
    assert status(e=datetime(2026, 11, 21, 12, 0)) == "unknown"  # naive
    assert status(i=datetime(2026, 11, 19, 12, 0)) == "unknown"
    # it looks active but a release record could not be read: it may have been used
    assert status(undetermined=True) == "unknown"
    assert status(undetermined=True, e=now) == "expired"  # still determinable


# ----------------------------------------------------------------------------- the dashboard cache


def test_the_dashboard_is_built_once_per_ttl_and_a_failure_names_no_message(tmp_path: Path) -> None:
    paths = bare(tmp_path)
    now = [100.0]
    calls: list[int] = []
    fail = [False]

    def builder(p: FactoryPaths) -> Any:
        calls.append(1)
        if fail[0]:
            raise RuntimeError("raw sms text in an exception message")
        return object()

    cache = DashboardCache(paths, ttl_s=2.0, backoff_s=1.0, clock=lambda: now[0], builder=builder)
    first = cache.get()
    now[0] += 1.9
    assert cache.get() is first and len(calls) == 1  # within the ttl: shared
    now[0] += 0.2
    second = cache.get()
    assert second is not first and len(calls) == 2  # expired: rebuilt
    now[0] += 5
    fail[0] = True
    with pytest.raises(DashboardUnavailable) as err:
        cache.get()
    assert "raw sms" not in str(err.value) and str(err.value) == "RuntimeError"
    # a failure is remembered for the backoff: a broken project is not rebuilt on every request
    for _ in range(5):
        with pytest.raises(DashboardUnavailable):
            cache.get()
    assert len(calls) == 3
    now[0] += 1.01
    fail[0] = False
    assert cache.get() is not second and len(calls) == 4  # after the backoff it is tried again


def test_fresh_never_serves_a_build_that_started_before_the_request(tmp_path: Path) -> None:
    paths = bare(tmp_path)
    now = [0.0]
    cache = DashboardCache(paths, ttl_s=100.0, clock=lambda: now[0], builder=lambda p: cast(Any, object()))
    first = cache.get()
    now[0] += 0.5
    assert cache.get() is first  # within the ttl
    assert cache.get(fresh=True) is not first  # a request that arrived after it: a new build
    now[0] += 1.0
    again = cache.get(fresh=True)
    assert cache.get() is again  # the cached endpoints profit from the fresh build
    assert cache.get(fresh=True) is again  # a request at the same instant may share it
    now[0] += 0.001
    assert cache.get(fresh=True) is not again  # but a later fresh request builds again


def test_a_slow_build_does_not_hold_the_state_lock_and_builds_once(tmp_path: Path) -> None:
    import threading

    paths = bare(tmp_path)
    started, release = threading.Event(), threading.Event()
    calls: list[int] = []

    def slow(p: FactoryPaths) -> Any:
        calls.append(1)
        started.set()
        assert release.wait(10)
        return object()

    cache = DashboardCache(paths, ttl_s=100.0, builder=slow)
    results: list[Any] = []
    threads = [threading.Thread(target=lambda: results.append(cache.get())) for _ in range(4)]
    for t in threads:
        t.start()
    assert started.wait(10)
    assert cache.peek() is None  # the state lock is free while a build runs: this returns at once
    release.set()
    for t in threads:
        t.join(10)
    assert len(calls) == 1 and len(results) == 4 and len({id(r) for r in results}) == 1  # single flight
    assert cache.peek() is results[0]


# ----------------------------------------------------------------------------- nothing is written


def test_reads_never_change_the_ledger_and_the_connection_cannot_write(tmp_path: Path) -> None:
    paths = bare(tmp_path)
    with Ledger(paths.control_db) as led:
        led.submit_job("train", "k", {"text": "payload"}, actor="t", case_id="fraud_demo")
        Budget(led).set_limits("session:claude", {"llm_usd_estimated": 5.0}, source="test")
    before = ledger_bytes(paths)
    rm = ReadModels(paths)
    api.overview(rm)
    api.jobs(rm, JobQuery())
    api.kill_switch(rm)
    api.budget(rm)
    api.permits(rm, PageQuery())
    api.candidates(rm, CaseFilterQuery())
    api.cases(rm)
    assert ledger_bytes(paths) == before
    with open_reader(paths) as led:
        assert led.conn is not None
        with pytest.raises(sqlite3.OperationalError):
            led.conn.execute(
                "INSERT INTO flags(name, value, set_by, reason, updated_at) VALUES ('x','1','a','b','c')"
            )
        with pytest.raises(sqlite3.OperationalError):
            led.conn.execute("DELETE FROM jobs")
        assert led.query("SELECT count(*) FROM no_such_table") is None  # an unreadable table is None, not []
    with open_reader(paths) as led:
        row = led.query("SELECT count(*) FROM jobs")
        assert row is not None and row[0][0] == 1
    assert json.loads(canonical_bytes({"ok": True}))["ok"] is True  # (helper sanity)


def test_a_reader_of_a_missing_ledger_has_no_connection_and_creates_nothing(tmp_path: Path) -> None:
    paths = bare(tmp_path, ledger=False)
    with open_reader(paths) as led:
        assert led.conn is None and led.query("SELECT 1") is None and led.has("jobs") is False
        assert led.count("SELECT 1") is None
    assert not paths.control_db.exists()
    assert list(paths.factory.glob("control.sqlite*")) == []


def test_job_rows_carry_no_payload_or_result(tmp_path: Path) -> None:
    paths = bare(tmp_path)
    canary = "CANARY-PAYLOAD-5f2c9a"
    with Ledger(paths.control_db) as led:
        job, _ = led.submit_job(
            "train", "k", {"text": canary, "history": canary}, actor="t", case_id="fraud_demo"
        )
        job = led.transition(job.job_id, "reserved", expected_version=job.version, actor="t")
        job = led.transition(job.job_id, "running", expected_version=job.version, actor="t")
        led.transition(
            job.job_id,
            "failed",
            expected_version=job.version,
            actor="t",
            failure_class="timeout",
            result_json=json.dumps({"labels": canary}),
        )
    rm = ReadModels(paths)
    dump = api.jobs(rm, JobQuery()).model_dump_json() + api.overview(rm).model_dump_json()
    assert canary not in dump and "payload" not in dump
    listed = api.jobs(rm, JobQuery()).items
    assert listed is not None
    (row,) = listed
    assert row.dimensions["state"] == "failed" and row.dimensions["failure_class"] == "timeout"


# ============================================================================== Y02 follow-up


FREE_TEXT = {
    "sentence": "Win a free prize, call 0800 now: reply STOP",
    "url": "https://evil.example.com/path?q=1",
    "jwt": "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.c2lnbmF0dXJl",
    "sk": "sk-live-0a1b2c3d4e5f6a7b",
    "ghp": "ghp_abcdefghijklmnopqrstuvwxyz0123456789",
    "word": "spam",
    "phone": "0800 123 456",
    "mail": "bob@example.com says hi",
}


def test_free_text_never_becomes_a_note() -> None:
    from mlops_factory.console.readmodels import vocab

    for name, text in FREE_TEXT.items():
        out = note_of(text)
        assert out is not None and vocab.TEXT_MARKER.fullmatch(out), name
        assert text not in out
    assert note_of(None) is None
    for phrase in ("no observations", "no release recorded", "nearest-rank"):
        assert note_of(phrase) == phrase  # the fixed phrases of the registry pass as they are
    # a templated dashboard phrase maps to its fixed phrase; the numbers in it are not shown
    assert note_of("n=7 < 20: nearest-rank p95 is the maximum") == (
        "nearest-rank p95 is the maximum (fewer than 20 observations)"
    )
    assert note_of("section failed: ValueError") == "section failed"
    assert note_of("section failed: ValueError(raw sms)") != "section failed"  # a message is not a type name
    assert note_of("2 charge(s) unknown; known part 0.3700 is a lower bound") == (
        "some charges unknown: the known part is a lower bound"
    )
    # the response type refuses any other text, and the pattern is built from the registry
    for text in FREE_TEXT.values():
        with pytest.raises(ValidationError):
            Measure(metric="m", unit="u", source_ids=SRC, state="measured", value=1, note=text)
    assert (
        Measure(metric="m", unit="u", source_ids=SRC, state="measured", value=1, note="no observations").note
        == "no observations"
    )


def test_every_fixed_note_in_the_sources_is_in_the_registry() -> None:
    """The registry holds the dashboard's fixed phrases exactly (from its source) and every phrase this
    package passes as a note; a phrase added to either without the registry would show as a marker."""
    import ast

    from mlops_factory.console.readmodels import vocab

    registry = set(vocab.NOTE_PHRASES)
    root = Path(__file__).resolve().parents[2] / "src" / "mlops_factory"

    def constants(path: Path) -> set[str]:
        out: set[str] = set()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if (
                        kw.arg == "note"
                        and isinstance(kw.value, ast.Constant)
                        and isinstance(kw.value.value, str)
                    ):
                        out.add(kw.value.value)
        return out

    dashboard = constants(root / "obs" / "dashboard" / "collect.py")
    assert dashboard and dashboard <= registry, sorted(dashboard - registry)
    assert set(vocab.DASHBOARD_PHRASES) == dashboard  # the registry has no stale dashboard phrase either
    own: set[str] = set()
    for f in (root / "console" / "readmodels").glob("*.py"):
        own |= constants(f)
    api_text = (root / "console" / "readmodels" / "api.py").read_text(encoding="utf-8")
    own |= {api.UNREADABLE, api.TRUNCATED}
    assert own - {"sha256"} <= registry, sorted(own - registry)
    assert 'note="' in api_text  # (the scan above did see notes)


def test_every_dashboard_label_name_is_a_known_dimension() -> None:
    """A label the dashboard adds without the registry would silently disappear from rows: this lists them."""
    import ast

    from mlops_factory.console.readmodels import vocab

    src = (Path(__file__).resolve().parents[2] / "src/mlops_factory/obs/dashboard/collect.py").read_text()
    labels: set[str] = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "row":
            labels |= {kw.arg for kw in node.keywords if kw.arg and kw.arg != "provenance"}
    assert labels and labels <= set(vocab.DIM_NAMES), sorted(labels - set(vocab.DIM_NAMES))


def test_free_text_never_becomes_a_dimension_value() -> None:
    from mlops_factory.console.readmodels import vocab
    from mlops_factory.console.readmodels.build import dim_value, dims_of

    def dv(name: str, raw: object) -> str:
        out = dim_value(name, raw)
        assert out is not None
        return out

    for name in vocab.DIM_NAMES:
        for kind, text in FREE_TEXT.items():
            shown = dv(name, text)
            assert shown is not None and vocab.TEXT_MARKER.fullmatch(shown), (name, kind)
    # a word of the dimension's own vocabulary is shown, a word of another dimension's is not
    assert dv("case", "fraud_demo") == "fraud_demo" and dv("case", "timeout").startswith("text-sha256:")
    assert dv("failure_class", "timeout") == "timeout"
    assert dv("operation", "spam").startswith("text-sha256:")
    assert dv("state", "running") == "running" and dv("state", "deploy").startswith("text-")
    # shaped identifiers: only the shape is shown
    good_job, good_rel = "job-0123456789abcdef", "rel-" + "a" * 64
    assert dv("job_id", good_job) == good_job and dv("release_id", good_rel) == good_rel
    assert dv("job_id", "job-xyz").startswith("text-") and dv("release_id", "rel-due").startswith("text-")
    assert dv("candidate", DIGEST_A) == DIGEST_A and dv("candidate", "sha256:short").startswith("text-")
    assert dv("created_at", "2026-11-17T08:00:00Z") == "2026-11-17T08:00:00Z"
    assert dv("created_at", "yesterday").startswith("text-")
    assert dv("upstream", "http://127.0.0.1:8101") == "http://127.0.0.1:8101"
    assert dv("upstream", "http://evil.example.com:80").startswith("text-")
    # what people write is always a marker, even when it looks like an identifier
    for name in ("limit_source", "experiment_id", "approved_by", "set_by"):
        assert dv(name, "alice").startswith("text-sha256:")
    # a name the registry does not know is dropped, not shown
    assert dims_of({"case": "fraud_demo", "sms": "hello", "label": "spam"}) == {"case": "fraud_demo"}
    assert dim_value("case", None) is None


def test_the_string_value_of_a_metric_is_in_that_metrics_vocabulary() -> None:
    from mlops_factory.console.readmodels import vocab
    from mlops_factory.console.readmodels.build import value_text

    assert value_text("kill_switch", "set") == "set" and value_text("kill_switch", "spam").startswith("text-")
    assert value_text("inference_backend", "xgboost") == "xgboost"
    assert value_text("evaluation_verdict", "pass") == "pass"
    assert value_text("registry_model", "fraud-reg") == "fraud-reg"  # a strict model name
    assert value_text("registry_model", "fraud_demo-reg") == "fraud_demo-reg"  # a case id is a word of a name
    for bad in (
        "fraud_demo.reg",
        "fraud_demo/reg",
        "fraud_demo reg",
        "fraud_reg",
        "fraud_demo_reg",
        "Fraud_demo-reg",
    ):
        assert value_text("registry_model", bad).startswith("text-sha256:"), bad  # nothing else widens
    for kind, text in FREE_TEXT.items():
        for metric in ("kill_switch", "registry_model", "candidate_model", "some_metric", "model_card"):
            if kind == "word" and metric in vocab.NAME_METRICS:
                continue  # a model may be called `spam`: a name, not a label value (see the module docstring)
            shown = value_text(metric, text)
            assert vocab.TEXT_MARKER.fullmatch(shown), (metric, kind)
    for token in ("sk-live-0a1b2c3d4e", "pk-test-abc", "token-abc", "secret-key", "ghp-abc", "akia-xyz"):
        assert value_text("registry_model", token).startswith("text-"), token  # secret-shaped: never a name
    assert value_text("registry_model", "a" * 65).startswith("text-")
    assert value_text("some_metric", "anything").startswith("text-")  # no vocabulary: a marker
    assert value_text("model_card", DIGEST_A) == DIGEST_A


def test_a_row_id_does_not_change_when_the_dashboard_is_rebuilt() -> None:
    from mlops_factory.console.readmodels.build import dash_row
    from mlops_factory.obs.dashboard.model import measured, row

    src = Sources()
    sid = src.book.rows("feedback_events")

    def labels_row(watermark: str, case: str = "fraud_demo") -> Any:
        return row(
            "labels",
            [measured("labelled", 3, "count", [sid])],
            case=case,
            release_id=None,
            candidate=DIGEST_A,
            coverage_policy="decided",
            watermark=watermark,
        )

    first = dash_row(labels_row("2026-11-20T10:00:00+00:00"), src)
    later = dash_row(labels_row("2026-11-20T10:00:02+00:00"), src)
    assert first.id == later.id  # a later snapshot, the same row: the id (an ETag) holds
    assert first.dimensions["watermark"] != later.dimensions["watermark"]  # (the time is still shown)
    assert dash_row(labels_row("2026-11-20T10:00:00+00:00", case="nlp_demo"), src).id != first.id
    assert (
        labels_row("2026-11-20T10:00:00+00:00").id != labels_row("2026-11-20T10:00:02+00:00").id
    )  # the dashboard's


# ------------------------------------------------------------------ candidate scan: cap, order, cache


def test_the_scan_cap_is_reported_with_the_true_total_and_newest_first(tmp_path: Path) -> None:
    paths = bare(tmp_path)
    import os

    digests: list[str] = []
    for n in range(12):
        d = put_candidate(paths, candidate_doc("fraud_demo", n, created_day=n + 1))
        f = paths.lineage / "docs" / "candidate-v1" / f"{d.removeprefix('sha256:')}.json"
        os.utime(f, ns=(10**9 * (n + 1),) * 2)  # file n is the n-th newest by modification time
        digests.append(d)
    rm = ReadModels(paths, scan_limit=5)
    page = api.candidates(rm, CaseFilterQuery(limit=100))
    assert page.truncated is True and page.truncation_note is not None
    assert page.total.value == 12  # the true number of files (a directory listing), not the cap
    assert page.scanned.value == 5 and len(page.items) == 5
    # the newest five by modification time, not the first five by hex name
    assert [i.candidate for i in page.items] == [digests[n] for n in (11, 10, 9, 8, 7)]
    beyond = api.candidates(rm, CaseFilterQuery(limit=5, offset=5))
    assert beyond.items == [] and beyond.total.value == 12 and beyond.truncated  # not shown, and said so
    # a case's size is only known from what was read: not a number
    fraud = api.candidates(rm, CaseFilterQuery(case="fraud_demo", limit=100))
    assert fraud.total.state == "not_measured" and fraud.total.value is None
    cases = {c.case: c for c in api.cases(rm).items}
    assert (
        cases["fraud_demo"].candidate_count.state == "not_measured"
        and cases["fraud_demo"].candidate_count.value is None
    )
    assert cases["fraud_demo"].newest_candidate.value == digests[11]  # the newest was not dropped
    resp = api.cases(rm)
    assert resp.truncated is True and resp.scanned.value == 5
    # under the cap nothing is truncated
    ok = api.candidates(ReadModels(paths, scan_limit=50), CaseFilterQuery(limit=100))
    assert ok.truncated is False and ok.truncation_note is None and ok.total.value == ok.scanned.value == 12


def test_equal_modification_times_are_ordered_deterministically(tmp_path: Path) -> None:
    import os

    paths = bare(tmp_path)
    ds = []
    for n in range(6):
        d = put_candidate(paths, candidate_doc("nlp_demo", n, created_day=n + 1))
        os.utime(
            paths.lineage / "docs" / "candidate-v1" / f"{d.removeprefix('sha256:')}.json", ns=(10**9,) * 2
        )
        ds.append(d)
    first = api.candidates(ReadModels(paths, scan_limit=3), CaseFilterQuery(limit=100))
    second = api.candidates(ReadModels(paths, scan_limit=3), CaseFilterQuery(limit=100))
    assert [i.candidate for i in first.items] == [i.candidate for i in second.items]
    assert {i.candidate for i in first.items} == set(
        sorted(ds, reverse=True)[:3]
    )  # ties: the greater name wins


def test_the_scan_is_cached_until_a_document_changes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    paths = bare(tmp_path)
    ds = [put_candidate(paths, candidate_doc("fraud_demo", n, created_day=n + 1)) for n in range(4)]
    reads: list[str] = []
    real = cand._load

    def counting(path: Path) -> Any:
        reads.append(path.name)
        return real(path)

    monkeypatch.setattr(cand, "_load", counting)
    rm = ReadModels(paths, scan_limit=100)
    api.candidates(rm, CaseFilterQuery(limit=100))
    first = len(reads)
    assert first >= 4  # every document was verified once
    for _ in range(3):
        api.candidates(rm, CaseFilterQuery(limit=100))
        api.cases(rm)
    assert len(reads) == first  # no document is hashed again
    # a new document: the others stay cached
    put_candidate(paths, candidate_doc("fraud_demo", 99, created_day=20))
    page = api.candidates(rm, CaseFilterQuery(limit=100))
    assert page.total.value == 5 and len(reads) == first + 1
    # a document tampered in place (same name, new bytes) is noticed
    tampered = paths.lineage / "docs" / "candidate-v1" / f"{ds[0].removeprefix('sha256:')}.json"
    import os

    tampered.write_bytes(tampered.read_bytes() + b" ")
    os.utime(tampered, ns=(2 * 10**18, 2 * 10**18))
    again = api.candidates(rm, CaseFilterQuery(limit=100))
    assert next(i for i in again.items if i.candidate == ds[0]).integrity == "digest_mismatch"


# ----------------------------------------------------------------------------- lists that cannot be read


def raw(paths: FactoryPaths, sql: str, *args: Any) -> None:
    conn = sqlite3.connect(paths.control_db)
    try:
        conn.execute(sql, args)
        conn.commit()
    finally:
        conn.close()


def put_operation(
    paths: FactoryPaths, n: int, *, started_epoch: float = 1.0e9, state: str = "completed"
) -> str:
    op_id = f"op-{n:032x}"
    ended = started_epoch if state in ("completed", "aborted", "rolled_back") else None
    raw(
        paths,
        "INSERT INTO release_operations(op_id, case_id, kind, state, from_release, to_release, candidate,"
        " alias_state, detail_json, owner_pid, owner_create_time, owner_token, lease_s, lease_expires_epoch,"
        " created_at, updated_at, started_epoch, ended_epoch)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        op_id,
        "fraud_demo",
        "deploy",
        state,
        None,
        "rel-" + "b" * 64,
        DIGEST_A,
        "none",
        "{}",
        1,
        1.0,
        "tok",
        60.0,
        1.0,
        "2026-11-17T08:00:00Z",
        "2026-11-17T08:00:00Z",
        started_epoch,
        ended,
    )
    return op_id


def test_a_list_that_cannot_be_read_is_not_an_empty_list(tmp_path: Path) -> None:
    paths = bare(tmp_path)
    rm = ReadModels(paths)
    ok = api.operations(rm, PageQuery())
    assert ok.items == [] and ok.total.state == "measured" and ok.total.value == 0  # readable and empty: a 0
    # the table is dropped
    raw(paths, "DROP TABLE permit_uses")
    permits = api.permits(rm, PageQuery())
    assert permits.items is None and permits.total.state == "not_measured" and permits.total.value is None
    assert permits.total.reason == "unavailable"
    raw(paths, "DROP TABLE ab_online_stops")
    exp = api.experiments(rm, PageQuery())
    assert exp.items is None and exp.total.state == "not_measured"
    raw(paths, "DROP TABLE release_operations")
    ops = api.operations(rm, PageQuery())
    assert ops.items is None and ops.total.state == "not_measured"
    ov = api.overview(rm)
    assert ov.release_operations_active is None and ov.release_operations_active_total.state == "not_measured"
    assert ov.release_operations_active_total.value is None
    rel = api.releases(rm, PageQuery())
    assert rel.operations_active is None and rel.operations_active_total.state == "not_measured"
    raw(paths, "DROP TABLE jobs")
    jobs = api.jobs(rm, JobQuery())
    assert jobs.items is None and jobs.total.state == "not_measured" and jobs.refused.value == 0
    assert api.overview(rm).running is None and api.overview(rm).running_total.state == "not_measured"


def test_one_malformed_row_is_a_refused_row_and_does_not_hide_the_rest(tmp_path: Path) -> None:
    paths = bare(tmp_path)
    good = [put_operation(paths, n) for n in (1, 2)]
    bad = put_operation(paths, 3, started_epoch=1e300)  # an epoch no time can be made of
    page = api.operations(ReadModels(paths), PageQuery(limit=100))
    assert page.items is not None and len(page.items) == 3 and page.total.value == 3
    assert page.refused.state == "measured" and page.refused.value == 1
    by = {r.dimensions["op_id"]: r for r in page.items}
    assert set(by) == set(good) | {bad}
    refused = by[bad].values
    assert [(m.state, m.reason, m.value) for m in refused] == [("refused", "unreadable", None)]
    for g in good:
        assert all(m.state != "refused" for m in by[g].values)


# ----------------------------------------------------------------------------- permits by the store's rules


def put_permit(
    paths: FactoryPaths, n: int, issued: datetime, expires: datetime, *, garbage: str | None = None
) -> str:
    from mlops_factory.approval.permits import PermitRequest
    from mlops_factory.contracts.base import Role
    from mlops_factory.contracts.manifests import Approver, ReleasePermit, ReleaseTarget

    pid = f"permit-{n:016x}"
    permit = ReleasePermit(
        schema_version="factory.permit/v1",
        permit_id=pid,
        candidate=DIGEST_A,
        evaluation_report="sha256:" + "b" * 64,
        target=ReleaseTarget(case="fraud_demo"),
        expected_current_release=None,
        approved_by=Approver(actor_id="alice", role=Role.model_operator),
        issued_at=issued,
        expires_at=expires,
    )
    request = PermitRequest(
        idempotency_key=f"issue-{n:04d}",
        candidate=DIGEST_A,
        evaluation_report="sha256:" + "b" * 64,
        target=ReleaseTarget(case="fraud_demo"),
        expected_current_release=None,
        review="sha256:" + "c" * 64,
    )
    permit_json = canonical_bytes(permit).decode() if garbage is None else garbage
    raw(
        paths,
        "INSERT INTO release_permits(permit_id, idempotency_key, request_digest, request_json, case_id,"
        " candidate, evaluation_report, expected_current_release, review_digest, permit_json, permit_digest,"
        " approved_by, issued_at, expires_at, audit_hash) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        pid,
        f"issue-{n:04d}",
        "sha256:" + "d" * 64,
        canonical_bytes(request).decode(),
        "fraud_demo",
        DIGEST_A,
        "sha256:" + "b" * 64,
        None,
        "sha256:" + "c" * 64,
        permit_json,
        "sha256:" + f"{n:064x}",
        "alice",
        issued.isoformat(),
        expires.isoformat(),
        "0" * 64,
    )
    return pid


def test_every_permit_status_comes_from_the_stores_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from mlops_factory.approval.audit import AuditTrail
    from mlops_factory.control.db import write_tx

    paths = bare(tmp_path)
    now = datetime.now(UTC)
    hour = timedelta(hours=1)
    ids = {
        "active": put_permit(paths, 1, now - hour, now + hour),
        "expired": put_permit(paths, 2, now - 2 * hour, now - hour),
        "future": put_permit(paths, 3, now + hour, now + 2 * hour),
        "revoked_row": put_permit(paths, 4, now - hour, now + hour),
        "revoked_audit": put_permit(paths, 5, now - hour, now + hour),
        "named_by_release": put_permit(paths, 6, now - hour, now + hour),
        "used_row": put_permit(paths, 7, now - hour, now + hour),
        "used_online": put_permit(paths, 8, now - hour, now + hour),
        "garbage": put_permit(paths, 9, now - hour, now + hour, garbage='{"expires_at": "tomorrow"'),
        "naive": put_permit(
            paths,
            10,
            now - hour,
            now + hour,
            garbage=canonical_bytes(
                {
                    "schema_version": "factory.permit/v1",
                    "permit_id": f"permit-{10:016x}",
                    "issued_at": "2026-11-20T10:00:00",
                    "expires_at": "2099-01-01T00:00:00",
                }
            ).decode(),
        ),
    }
    raw(
        paths,
        "INSERT INTO permit_revocations(permit_id, revoked_by, revoked_role, reason, revoked_at, audit_hash)"
        " VALUES (?,?,?,?,?,?)",
        ids["revoked_row"],
        "alice",
        "model_operator",
        "r",
        now.isoformat(),
        "0" * 64,
    )
    conn = connect(paths.control_db)
    try:
        with write_tx(conn):  # revoked only in the approval audit, not in the table (the store counts both)
            AuditTrail(conn).append(
                "permit_revoked", outcome="recorded", at=now, permit_id=ids["revoked_audit"]
            )
    finally:
        conn.close()
    with Ledger(paths.control_db) as led:
        led.record(
            "release",
            "fraud_demo",
            "release_recorded",
            "t",
            permit_id=ids["named_by_release"],
            release_id="x",
        )
    op = put_operation(paths, 1)
    raw(
        paths,
        "INSERT INTO permit_uses(permit_id, case_id, candidate, release_id, op_id, used_at)"
        " VALUES (?,?,?,?,?,?)",
        ids["used_row"],
        "fraud_demo",
        DIGEST_A,
        "rel-" + "b" * 64,
        op,
        now.isoformat(),
    )
    from mlops_factory.abtest.plan import make_plan
    from mlops_factory.abtest.store import ABStore

    plan = make_plan(
        experiment_id="y02",
        case="fraud_demo",
        salt="y02",
        starts_at=now - hour,
        ends_at=now + hour,
        created_at=now - hour,
    )
    with ABStore.for_paths(paths) as ab:
        digest = ab.register_plan(plan)
    raw(
        paths,
        "INSERT INTO ab_online_runs(plan_digest, case_id, experiment_id, arms_json, permit_id, permit_digest,"
        " route_generation, started_at, started_us, ends_us) VALUES (?,?,?,?,?,?,?,?,?,?)",
        digest,
        "fraud_demo",
        "y02",
        "[]",
        ids["used_online"],
        "sha256:" + "e" * 64,
        1,
        now.isoformat(),
        1,
        2,
    )

    calls: list[int] = []
    real = api._named_by_releases

    def counting(led: Any) -> Any:
        calls.append(1)
        return real(led)

    monkeypatch.setattr(api, "_named_by_releases", counting)
    page = api.permits(ReadModels(paths), PageQuery(limit=100))
    assert calls == [1]  # the permits named by release records are collected once per request
    assert page.items is not None and page.total.value == 10
    status = {r.dimensions["permit_id"]: r.dimensions["status"] for r in page.items}
    want = {
        "active": "active",
        "expired": "expired",
        "future": "not_yet_valid",
        "revoked_row": "revoked",
        "revoked_audit": "revoked",
        "named_by_release": "used",
        "used_row": "used",
        "used_online": "used",
        "garbage": "unknown",
        "naive": "unknown",
    }
    assert {name: status[pid] for name, pid in ids.items()} == want
    assert page.refused.value == 2  # the garbage and the naive row cannot be read: refused rows, listed
    for name in ("garbage", "naive"):
        row = next(r for r in page.items if r.dimensions["permit_id"] == ids[name])
        assert [(m.state, m.reason) for m in row.values] == [("refused", "unreadable")]
    fine = next(r for r in page.items if r.dimensions["permit_id"] == ids["active"])
    assert str(fine.dimensions["approved_by"]).startswith("text-sha256:")  # written by a person: a marker


def test_a_release_record_that_cannot_be_read_makes_active_permits_unknown(tmp_path: Path) -> None:
    paths = bare(tmp_path)
    now = datetime.now(UTC)
    hour = timedelta(hours=1)
    live = put_permit(paths, 1, now - hour, now + hour)
    old = put_permit(paths, 2, now - 3 * hour, now - 2 * hour)
    raw(
        paths,
        "INSERT INTO events(ts, entity, entity_id, kind, from_state, to_state, actor, detail_json,"
        " prev_hash, hash)"
        " VALUES (?,?,?,?,?,?,?,?,?,?)",
        "2026-11-17T08:00:00Z",
        "release",
        "fraud_demo",
        "release_recorded",
        None,
        None,
        "t",
        "{malformed",
        "0" * 64,
        "1" * 64,
    )
    page = api.permits(ReadModels(paths), PageQuery(limit=100))
    assert page.items is not None  # one malformed release record does not hide the list
    status = {r.dimensions["permit_id"]: r.dimensions["status"] for r in page.items}
    assert status == {live: "unknown", old: "expired"}  # it may have been used: never `active`


def test_explanation_reports_over_the_cap_are_not_read_as_none_attached(tmp_path: Path) -> None:
    paths = bare(tmp_path)
    d = put_candidate(paths, candidate_doc("fraud_demo", 1))
    edir = paths.lineage / "docs" / cand.EXPLANATION_KIND
    edir.mkdir(parents=True, exist_ok=True)
    import os

    for i in range(6):
        body = canonical_bytes({"candidate": "sha256:" + "9" * 64, "status": "faithful", "seed": i})
        f = edir / f"{hashlib.sha256(body).hexdigest()}.json"
        f.write_bytes(body)
        os.utime(f, ns=(10**9 * (i + 1),) * 2)
    under = api.candidate(ReadModels(paths, scan_limit=100), d)
    assert under is not None and under.item.explanation.reason == "not_measured"  # all read: none attached
    over = api.candidate(ReadModels(paths, scan_limit=3), d)
    assert over is not None
    item = over.item  # three of six reports were read; the one for this candidate may be among the others
    assert item.explanation.state == "not_measured" and item.explanation.reason == "unavailable"
    assert item.explanation_reports.value is None and item.explanation.value is None
    page = api.candidates(ReadModels(paths, scan_limit=3), CaseFilterQuery(limit=100))
    assert page.items[0].explanation.reason == "unavailable"
    assert cand.scan(paths, 3).explanation_total == 6 and cand.scan(paths, 3).explanation_truncated
