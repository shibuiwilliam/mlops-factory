"""Y14-S2 / Y14-S3: the vocabulary of `project` and `model`, the table of every read route, the closed models.

S2 (the part that needs no fixture):
* the models of a case are the ids of its experiment contracts, the models its package declares and, for a
  candidate, its `model_id`: one closed vocabulary, `vocab.CASE_MODELS`, that a test compares with the owners;
* `project`, `model` and the older `case` are validated together: a model needs a project, belongs to it, and
  a project may not contradict `case` (422 over HTTP, `ValidationError` here);
* every GET route of the console app is classified (`scoped`, `global`, `by_id`, `not_data`) in
  `scope.ROUTE_CLASSES`; a route without a class, a class without a route, a route whose parameters or
  `scope` do not match its class are problems. The check is a function that is run on bad tables too, so a
  check that finds nothing is not a blind one;
* `scope` cannot say something its `applied` does not (a `partial` answer lists what stayed, only that one);
* the filter helpers behave as documented: a row of another case is dropped, a row that names no case stays
  and names its section, a model with no candidate selects nothing (never everything).

S3: the new fields add no way to carry raw data: `Scope` and the two query models are closed, their strings
are enumerations, no field name is a raw-data word, every response model still passes the Y01 guard and the
OpenAPI document of the app passes it too.

The verdict words of `VALUE_VOCAB["analysis_verdict"]` are the ones the A/B analysis emits (Y13 review).
"""

from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
from typing import Any, get_args

import pytest
import yaml
from pydantic import ValidationError

from mlops_factory.canonical import canonical_bytes
from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.console.app import create_app
from mlops_factory.console.readmodels import build, models, scope, vocab
from mlops_factory.console.readmodels.dashboard import ReadModels
from mlops_factory.console.readmodels.models import (
    CaseFilterQuery,
    JobQuery,
    PageQuery,
    Scope,
    ScopeOnlyQuery,
    ScopeQuery,
)
from mlops_factory.console.readmodels.scope import ROUTE_CLASSES, Selector
from mlops_factory.console.readmodels.wf_models import (
    AsyncJobQuery,
    BatchJobQuery,
    LoopQuery,
    PipelineQuery,
    SearchQuery,
)
from mlops_factory.console.schemas import (
    ConsoleResponse,
    all_response_models,
    app_model_problems,
    model_problems,
    raw_words,
)
from mlops_factory.control.db import connect, migrate
from mlops_factory.paths import FactoryPaths

ROOT = Path(__file__).resolve().parents[2]
CONTRACTS = ROOT / "contracts" / "cases"


# ----------------------------------------------------------------------------- the vocabulary


def contract_models(case: str) -> list[tuple[str, str]]:
    """(id, role) of the models of every experiment contract of a case, the newest contract's order last."""
    out: list[tuple[str, str]] = []
    for name in ("experiment", "experiment.v2"):
        doc = yaml.safe_load((CONTRACTS / case / f"{name}.yaml").read_text(encoding="utf-8"))
        out += [(m["id"], m["role"]) for m in doc["models"]]
    return out


@pytest.mark.parametrize("case", CASES)
def test_s2_the_models_of_a_case_are_the_ids_its_contracts_and_its_package_name(case: str) -> None:
    named = contract_models(case)
    assert set(vocab.CASE_MODELS[case]) == {m for m, _ in named}, case
    # the baseline is first (the order the contract lists it in)
    baseline = [m for m, role in named if role == "baseline"]
    assert baseline and vocab.CASE_MODELS[case][0] == baseline[0]
    assert sum(1 for m, role in named if role == "baseline") >= 1
    # the package of the case declares the same models: the ids of its `MODELS` and of its boosters
    package = importlib.import_module(f"mlops_factory.cases.{case}")
    declared = set(package.MODELS.values()) | set(getattr(package, "BOOSTER_MODELS", {}).values())
    assert set(vocab.CASE_MODELS[case]) == declared, case
    # each is a strict name, as the candidate's `model_id` and the response types require
    for model in vocab.CASE_MODELS[case]:
        assert vocab.is_name(model), model


def test_s2_the_vocabulary_lists_the_six_cases_in_order_and_each_model_once_per_case() -> None:
    assert tuple(vocab.CASE_MODELS) == tuple(CASES)
    for case, ids in vocab.CASE_MODELS.items():
        assert len(set(ids)) == len(ids), case
    assert set(vocab.ALL_MODELS) == {m for ids in vocab.CASE_MODELS.values() for m in ids}
    assert len(vocab.ALL_MODELS) == len(set(vocab.ALL_MODELS))
    assert tuple(get_args(models.ModelId)) == vocab.ALL_MODELS
    # xgboost and lightgbm are models of two cases: the closed list says which one a request names
    assert [c for c, ids in vocab.CASE_MODELS.items() if "xgboost" in ids] == ["fraud_demo", "forecast_demo"]


def test_s2_the_scope_sections_are_the_dashboard_sections_and_the_named_parts() -> None:
    sections = set(get_args(models.ScopeSection))
    assert set(get_args(models.Section)) <= sections
    assert sections - set(get_args(models.Section)) == {
        "model",
        "contracts",
        "baseline_model",
        "aggregates",
        "temporal",
        "candidate_scan",
        "unattributed_candidates",
    }


# ----------------------------------------------------------------------------- the queries


@pytest.mark.parametrize("query", [ScopeQuery, ScopeOnlyQuery, PageQuery, CaseFilterQuery, JobQuery])
def test_s2_a_model_needs_its_project_and_belongs_to_it(query: type[ScopeQuery]) -> None:
    assert query().selected_project() is None
    assert query(project="anomaly_demo").selected_project() == "anomaly_demo"
    assert query(project="anomaly_demo", model="iforest").model == "iforest"
    for bad in (
        {"model": "iforest"},  # no project
        {"project": "anomaly_demo", "model": "hgb-weighted"},  # another case's model
        {"project": "anomaly_demo", "model": "nope"},  # not in the vocabulary
        {"project": "nowhere"},
        {"project": "Anomaly"},
    ):
        with pytest.raises(ValidationError):
            query(**bad)


@pytest.mark.parametrize("query", [CaseFilterQuery, JobQuery, PipelineQuery, SearchQuery, LoopQuery])
def test_s2_the_older_case_filter_is_the_project_and_may_not_contradict_it(query: type[ScopeQuery]) -> None:
    q = query(case="fraud_demo")  # type: ignore[call-arg]
    assert q.selected_project() == "fraud_demo"
    assert query(case="fraud_demo", project="fraud_demo").selected_project() == "fraud_demo"  # type: ignore[call-arg]
    assert query(case="fraud_demo", model="hgb-weighted").model == "hgb-weighted"  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        query(case="fraud_demo", project="anomaly_demo")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        query(case="fraud_demo", model="iforest")  # type: ignore[call-arg]


@pytest.mark.parametrize("query", [AsyncJobQuery, BatchJobQuery])
def test_s2_the_job_queries_take_the_project_too(query: type[ScopeQuery]) -> None:
    assert query(project="nlp_demo", model="minilm-logreg").selected_project() == "nlp_demo"
    with pytest.raises(ValidationError):
        query(model="minilm-logreg")


def test_s2_the_queries_still_refuse_an_unknown_field() -> None:
    with pytest.raises(ValidationError):
        ScopeQuery(projekt="anomaly_demo")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        PageQuery(limit=101)
    # the routes with no list accept `limit`/`offset` (ignored) and refuse the rest, as the lists do
    assert ScopeOnlyQuery(limit=100, offset=3).selected_project() is None
    with pytest.raises(ValidationError):
        ScopeOnlyQuery(projet="anomaly_demo")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        ScopeOnlyQuery(limit=101)
    with pytest.raises(ValidationError):
        ScopeOnlyQuery(limit=100, model="iforest")


# ----------------------------------------------------------------------------- scope cannot misreport


def test_s2_a_scope_cannot_say_something_its_applied_does_not() -> None:
    ok = [
        Scope(applied="none"),
        Scope(applied="global"),
        Scope(project="fraud_demo", applied="global"),  # the request echoed
        Scope(project="fraud_demo", model="hgb-weighted", applied="global"),
        Scope(project="fraud_demo", applied="filtered"),
        Scope(project="fraud_demo", model="xgboost", applied="filtered"),
        Scope(project="fraud_demo", applied="partial", unfiltered_sections=["aggregates"]),
    ]
    assert [s.applied for s in ok][:2] == ["none", "global"]
    bad: list[dict[str, Any]] = [
        {"applied": "partial"},  # a partial answer says what stayed
        {"project": "fraud_demo", "applied": "partial"},
        {
            "project": "fraud_demo",
            "applied": "filtered",
            "unfiltered_sections": ["model"],
        },  # only partial lists
        {"applied": "filtered"},  # a filtered answer names its project
        {"project": "fraud_demo", "applied": "none"},  # nothing was filtered: no project
        {"model": "iforest", "applied": "global"},  # a model needs its project
        {"project": "anomaly_demo", "model": "hgb-weighted", "applied": "filtered"},  # another case's model
        {"project": "fraud_demo", "applied": "sort-of"},
        {"project": "spam", "applied": "filtered"},  # a project is a case, not a word
        {"project": "fraud_demo", "applied": "partial", "unfiltered_sections": ["hello"]},
    ]
    for fields in bad:
        with pytest.raises(ValidationError):
            Scope(**fields)


def test_s2_scope_of_says_none_filtered_or_partial_from_what_was_left() -> None:
    assert scope.scope_of(scope.NONE).applied == "none"
    assert scope.scope_of(scope.NONE, ["aggregates"]).unfiltered_sections == []  # nothing asked, nothing left
    s = scope.scope_of(Selector("fraud_demo"))
    assert (s.project, s.model, s.applied, s.unfiltered_sections) == ("fraud_demo", None, "filtered", [])
    s = scope.scope_of(Selector("fraud_demo"), ["aggregates", "aggregates"])
    assert s.applied == "partial" and s.unfiltered_sections == ["aggregates"]
    sel = Selector("fraud_demo", "hgb-weighted", ("sha256:" + "a" * 64,))
    assert scope.scope_of(sel).applied == "filtered"
    s = scope.scope_of(sel, model_attributed=False)
    assert s.applied == "partial" and s.unfiltered_sections == ["model"]
    # a model that was not asked for is not reported as unfiltered
    assert scope.scope_of(Selector("fraud_demo"), model_attributed=False).applied == "filtered"


def test_s2_global_scope_echoes_the_request_and_never_says_filtered() -> None:
    assert scope.global_scope(None) == Scope(applied="global")
    assert scope.global_scope(ScopeQuery()) == Scope(applied="global")
    g = scope.global_scope(ScopeQuery(project="fraud_demo", model="xgboost"))
    assert (g.project, g.model, g.applied, g.unfiltered_sections) == ("fraud_demo", "xgboost", "global", [])
    assert scope.global_scope(CaseFilterQuery(case="nlp_demo")).project == "nlp_demo"


# ----------------------------------------------------------------------------- the filter helpers


D1, D2, D3 = ("sha256:" + c * 64 for c in "123")


class Stub:
    def __init__(self, section: str, **labels: str | None) -> None:
        self.section, self.labels = section, labels


def label(row: Stub, key: str) -> str | None:
    return row.labels.get(key)


def kept(rows: list[Stub], sel: Selector, **kw: Any) -> tuple[list[Stub], list[str]]:
    return scope.filter_rows(rows, sel, label, lambda r: r.section, **kw)


def test_s2_filter_rows_drops_other_cases_and_keeps_what_names_no_case_with_its_section() -> None:
    a = Stub("errors", case="anomaly_demo")
    f = Stub("errors", case="fraud_demo")
    placeholder = Stub("records")  # names no case: a fact about the section
    out, unfiltered = kept([a, f, placeholder], Selector("anomaly_demo"))
    assert out == [a, placeholder] and unfiltered == ["records"]
    out, unfiltered = kept([a, f], Selector("anomaly_demo"))
    assert out == [a] and unfiltered == []
    everything, none = kept([a, f, placeholder], scope.NONE)
    assert everything == [a, f, placeholder] and none == []


def test_s2_filter_rows_follows_the_model_through_the_candidate_or_the_target() -> None:
    sel = Selector("anomaly_demo", "iforest", (D1,))
    mine = Stub("errors", case="anomaly_demo", candidate=D1)
    other_model = Stub("errors", case="anomaly_demo", candidate=D2)
    no_candidate = Stub("records", case="anomaly_demo")
    other_case = Stub(
        "errors", case="fraud_demo", candidate=D1
    )  # the same digest, another case: still dropped
    out, unfiltered = kept([mine, other_model, no_candidate, other_case], sel)
    assert out == [mine, no_candidate] and unfiltered == ["model"]
    drift = Stub("drift", case="anomaly_demo", target=D1)
    release_target = Stub("drift", case="anomaly_demo", target="rel-" + "1" * 64)  # not a digest: no model
    out, unfiltered = kept([drift, release_target], sel, candidate_keys=("candidate", "target"))
    assert out == [drift, release_target] and unfiltered == ["model"]
    out, unfiltered = kept(
        [Stub("drift", case="anomaly_demo", target=D2)], sel, candidate_keys=("candidate", "target")
    )
    assert out == [] and unfiltered == []


def test_s2_a_model_with_no_candidate_selects_nothing_never_everything() -> None:
    assert scope.sql_where(scope.NONE, "case_id", "candidate") == ([], [])
    assert scope.sql_where(Selector("fraud_demo"), "case_id", "candidate") == (
        ["case_id IN (?,?)"],
        ["fraud", "fraud_demo"],  # (a row written before the rename holds the old name)
    )
    where, args = scope.sql_where(
        Selector("fraud_demo", "hgb-weighted", (D1, D2)), "o.case_id", "o.candidate"
    )
    assert where == ["o.case_id IN (?,?)", "o.candidate IN (?,?)"] and args == ["fraud", "fraud_demo", D1, D2]
    where, args = scope.sql_where(Selector("fraud_demo", "hgb-weighted", ()), "case_id", "candidate")
    assert where == ["case_id IN (?,?)", "0 = 1"] and args == ["fraud", "fraud_demo"]
    # a candidate column that may be NULL keeps the rows with none (they cannot be attributed to a model)
    where, args = scope.sql_where(
        Selector("fraud_demo", "hgb-weighted", (D1,)), "case_id", "candidate", nullable=True
    )
    assert where == ["case_id IN (?,?)", "(candidate IN (?) OR candidate IS NULL)"]
    assert args == ["fraud", "fraud_demo", D1]
    where, _ = scope.sql_where(
        Selector("fraud_demo", "hgb-weighted", ()), "case_id", "candidate", nullable=True
    )
    assert where == ["case_id IN (?,?)", "candidate IS NULL"]  # no digest: only what has no candidate yet
    # a table that names no candidate is selected by case only
    assert scope.sql_where(Selector("fraud_demo", "hgb-weighted", (D1,)), "case_id", None) == (
        ["case_id IN (?,?)"],
        ["fraud", "fraud_demo"],  # (a row written before the rename holds the old name)
    )


def put_candidate(paths: FactoryPaths, case: str, model: str, day: int, *, tamper: bool = False) -> str:
    doc = {
        "schema_version": "factory.candidate/v1",
        "case": case,
        "model_id": model,
        "created_at": f"2026-11-{day:02d}T09:00:00Z",
        "run": {"mlflow_model_name": f"{case}-{model}", "mlflow_model_version": day},
    }
    data = canonical_bytes(doc)
    digest = "sha256:" + hashlib.sha256(data).hexdigest()
    target = paths.lineage / "docs" / "candidate-v1" / f"{digest.removeprefix('sha256:')}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data + (b" " if tamper else b""))
    return digest


def project(tmp_path: Path) -> FactoryPaths:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    paths = FactoryPaths(root)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    return paths


def test_s2_select_reads_the_candidates_of_the_model_and_says_when_the_scan_was_cut(tmp_path: Path) -> None:
    paths = project(tmp_path)
    mine = put_candidate(paths, "anomaly_demo", "iforest", 1)
    put_candidate(paths, "anomaly_demo", "robust-distance", 2)
    put_candidate(paths, "fraud_demo", "xgboost", 3)
    forged = put_candidate(
        paths, "anomaly_demo", "iforest", 4, tamper=True
    )  # its bytes do not match its digest
    rm = ReadModels(paths)
    assert scope.select(rm, None) is scope.NONE
    assert scope.select(rm, ScopeQuery()) is scope.NONE
    only_project = scope.select(rm, ScopeQuery(project="anomaly_demo"))
    assert only_project == Selector("anomaly_demo") and only_project.digests is None
    sel = scope.select(rm, ScopeQuery(project="anomaly_demo", model="iforest"))
    assert sel.digests == (mine,) and forged not in sel.digests  # an unverified document is no candidate
    assert sel.complete
    # the same model name under another case is another model
    xg = scope.select(rm, ScopeQuery(project="fraud_demo", model="xgboost"))
    assert xg.digests is not None and len(xg.digests) == 1 and xg.digests != (mine,)
    # a scan that read fewer documents than exist cannot claim to know every candidate of the model
    cut = scope.select(ReadModels(paths, scan_limit=1), ScopeQuery(project="anomaly_demo", model="iforest"))
    assert cut.complete is False


# ----------------------------------------------------------------------------- the route table


def get_operations(doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {p: ops["get"] for p, ops in doc["paths"].items() if "get" in ops}


def response_schema(doc: dict[str, Any], op: dict[str, Any]) -> dict[str, Any]:
    ref = op["responses"]["200"]["content"]["application/json"]["schema"]["$ref"]
    schema: dict[str, Any] = doc["components"]["schemas"][ref.rsplit("/", 1)[-1]]
    return schema


def route_problems(doc: dict[str, Any], classes: dict[str, str]) -> list[str]:
    """Why the table of classes does not describe the routes of an OpenAPI document (empty: it does)."""
    problems: list[str] = []
    ops = get_operations(doc)
    for path in sorted(ops.keys() - classes.keys()):
        problems.append(f"{path}: a route with no class")
    for path in sorted(classes.keys() - ops.keys()):
        problems.append(f"{path}: a class with no route")
    for path, kind in sorted(classes.items()):
        op = ops.get(path)
        if op is None:
            continue
        if kind not in ("scoped", "global", "by_id", "not_data"):
            problems.append(f"{path}: unknown class {kind!r}")
            continue
        params = {p["name"] for p in op.get("parameters", [])}
        has_scope = "scope" in response_schema(doc, op).get("required", [])
        takes = {"project", "model"} <= params
        if kind in ("scoped", "global") and not (takes and has_scope):
            problems.append(f"{path}: {kind} but it does not take project/model or carry a scope")
        if kind in ("by_id", "not_data") and (params & {"project", "model"} or has_scope):
            problems.append(f"{path}: {kind} but it takes project/model or carries a scope")
    return problems


@pytest.fixture(scope="module")
def openapi(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    paths = project(tmp_path_factory.mktemp("y14-unit"))
    app = create_app(paths.root)
    try:
        doc: dict[str, Any] = app.openapi()
        assert app_model_problems(app) == []  # S3: every schema of the app passes the Y01 guard
        return doc
    finally:
        app.state.console.close()


def test_s2_every_read_route_is_classified_and_the_class_matches_its_parameters_and_scope(
    openapi: dict[str, Any],
) -> None:
    assert route_problems(openapi, ROUTE_CLASSES) == []
    kinds = {kind for kind in ROUTE_CLASSES.values()}
    assert kinds == {"scoped", "global", "by_id", "not_data"}
    assert {p for p, k in ROUTE_CLASSES.items() if k == "global"} == {
        "/api/overview",
        "/api/ledger/budget",
        "/api/kill-switch",
        "/api/quick",  # Y31: a quick run has no case: the list is about the whole factory
        "/api/tracking",  # Y32: the MLflow store is the whole factory's, not a project's
        "/api/tracking/runs",
        "/api/tracking/models",
        "/api/tracking/server",  # Y41
        "/api/temporal/server",  # Y42
        "/api/data/manifests",  # Y35: manifests, cards and case runs of the whole factory (design 17 §8.0)
        "/api/data/cards",
        "/api/data/runs",
        "/api/activity",  # Y37: every recorded run of the factory, and the two Overview counts
        "/api/activity/recent",
        "/api/activity/now",
    }


def test_s2_a_route_without_a_class_fails_the_check(openapi: dict[str, Any]) -> None:
    for gone in ("/api/overview", "/api/releases/permits", "/api/pipelines"):
        table = {p: k for p, k in ROUTE_CLASSES.items() if p != gone}
        assert route_problems(openapi, table) == [f"{gone}: a route with no class"]
    # a new route of the app is such a route
    with_new = json.loads(json.dumps(openapi))
    with_new["paths"]["/api/new-thing"] = with_new["paths"]["/api/overview"]
    assert route_problems(with_new, ROUTE_CLASSES) == ["/api/new-thing: a route with no class"]
    # and a class for a route that is gone is a problem too
    assert route_problems(openapi, {**ROUTE_CLASSES, "/api/gone": "scoped"}) == [
        "/api/gone: a class with no route"
    ]


def test_s2_a_wrong_class_fails_the_check(openapi: dict[str, Any]) -> None:
    for path, wrong in (
        ("/api/candidates/{digest}", "scoped"),  # takes no project, carries no scope
        ("/api/health", "global"),
        ("/api/overview", "by_id"),  # takes project and carries a scope
        ("/api/ledger/jobs", "not_data"),
        ("/api/cases", "ordinary"),
    ):
        problems = route_problems(openapi, {**ROUTE_CLASSES, path: wrong})
        assert len(problems) == 1 and problems[0].startswith(f"{path}:"), (path, problems)
    # a route that lost its scope is found by the response schema, not by its name
    stripped = json.loads(json.dumps(openapi))
    schema = stripped["components"]["schemas"]["KillSwitchResponse"]
    schema["required"] = [r for r in schema["required"] if r != "scope"]
    assert [p.split(":")[0] for p in route_problems(stripped, ROUTE_CLASSES)] == ["/api/kill-switch"]


def test_s2_the_scoped_and_global_routes_take_exactly_project_and_model_as_the_new_query(
    openapi: dict[str, Any],
) -> None:
    ops = get_operations(openapi)
    for path, kind in ROUTE_CLASSES.items():
        if kind in ("scoped", "global"):
            params = {p["name"]: p for p in ops[path]["parameters"]}
            assert {"project", "model"} <= set(params), path
            assert not params["project"].get("required") and not params["model"].get("required")
    # the closed vocabulary is in the schema a client reads
    project_schema = {p["name"]: p for p in ops["/api/cases"]["parameters"]}["project"]["schema"]
    flat = json.dumps(project_schema)
    assert all(case in flat for case in CASES)
    model_schema = json.dumps({p["name"]: p for p in ops["/api/cases"]["parameters"]}["model"]["schema"])
    assert all(m in model_schema for m in vocab.ALL_MODELS)


# ----------------------------------------------------------------------------- S3: nothing raw is added


def product_response_models() -> list[type]:
    """The response models of the product. The registry also holds the classes that other tests define on
    purpose (a `Probe` with a free string) in the worker that ran them, so those are left out."""
    return [m for m in all_response_models() if m.__module__.startswith("mlops_factory.")]


def test_s3_every_response_with_a_scope_carries_the_one_closed_scope_model() -> None:
    scoped = [m for m in product_response_models() if "scope" in m.model_fields]
    assert {m.__name__ for m in scoped} >= {
        "OverviewResponse",
        "CasesResponse",
        "CandidatesResponse",
        "ReleasesResponse",
        "RowsResponse",
        "DashboardRowsResponse",
        "JobsResponse",
        "BudgetResponse",
        "KillSwitchResponse",
        "PipelinesResponse",
        "SearchesResponse",
        "LoopsResponse",
        "AsyncJobsResponse",
        "BatchJobsResponse",
    }
    for m in scoped:
        assert m.model_fields["scope"].annotation is Scope, m.__name__
        assert m.model_config.get("extra") == "forbid", m.__name__
        assert model_problems(m) == [], m.__name__
    # the candidate's own answer is by id: it carries no scope
    assert "scope" not in models.CandidateResponse.model_fields


def test_s3_scope_has_no_free_string_and_no_raw_data_field() -> None:
    assert set(Scope.model_fields) == {"project", "model", "applied", "unfiltered_sections"}
    assert model_problems(Scope) == []
    schema = Scope.model_json_schema()
    assert schema["additionalProperties"] is False
    props = schema["properties"]
    flat = json.dumps(props)
    assert "pattern" not in flat  # no free-form string, not even a patterned one: enumerations only
    for name in ("project", "model", "applied"):
        assert "enum" in json.dumps(props[name]), name
    assert "enum" in json.dumps(props["unfiltered_sections"]["items"])
    for name in (*Scope.model_fields, *ScopeQuery.model_fields):
        assert raw_words(name) == [], name
    # free text cannot get in through any field
    for fields in (
        {"project": "CANARY-SMS-win-a-prize", "applied": "filtered"},
        {"project": "fraud_demo", "model": "CANARY-IMAGE-91be44", "applied": "filtered"},
        {"project": "fraud_demo", "applied": "partial", "unfiltered_sections": ["CANARY-LABEL-5d2e77"]},
        {"applied": "CANARY-SECRET-sk-live-0a1b2c3d4e"},
    ):
        with pytest.raises(ValidationError):
            Scope(**fields)
    with pytest.raises(ValidationError):
        Scope(applied="none", note="free text")  # type: ignore[call-arg]


def test_s3_the_query_models_are_closed_and_hold_only_enumerations() -> None:
    assert set(ScopeQuery.model_fields) == {"project", "model"}
    assert ScopeQuery.model_config.get("extra") == "forbid"
    assert ScopeOnlyQuery.model_config.get("extra") == "forbid"
    assert set(ScopeOnlyQuery.model_fields) == {"project", "model", "limit", "offset"}
    for query in (PageQuery, CaseFilterQuery, JobQuery, PipelineQuery, SearchQuery, LoopQuery):
        assert query.model_config.get("extra") == "forbid", query.__name__
        assert {"project", "model"} <= set(query.model_fields), query.__name__
    schema = ScopeQuery.model_json_schema()["properties"]
    assert "pattern" not in json.dumps(schema)


def test_s3_all_response_models_still_pass_the_guard_and_none_gained_a_raw_field() -> None:
    gained = {"scope", "project", "model", "applied", "unfiltered_sections"}
    for m in product_response_models():
        assert model_problems(m) == [], m.__name__
        for name in m.model_fields:
            if name in gained:
                assert raw_words(name) == [], (m.__name__, name)
    assert issubclass(Scope, ConsoleResponse)


# ----------------------------------------------------------------------------- the verdict vocabulary


def emitted_verdicts() -> set[str]:
    from mlops_factory.abtest.report import Verdict

    return set(get_args(Verdict))


def test_s2_the_analysis_verdict_words_are_the_ones_the_analysis_emits() -> None:
    emitted = emitted_verdicts()
    assert emitted == {"winner", "no_detectable_difference", "inconclusive", "invalid", "mechanism_checked"}
    assert vocab.VALUE_VOCAB["analysis_verdict"] == emitted
    # the words that were listed and never emitted are not shown as a value any more: a marker instead
    for phantom in ("pass", "fail", "no_effect", "no_winner"):
        assert phantom not in vocab.VALUE_VOCAB["analysis_verdict"], phantom
        shown = build.value_text("analysis_verdict", phantom)
        assert shown == build.marker(phantom) and shown != phantom
    for word in emitted:
        assert build.value_text("analysis_verdict", word) == word


def record(case: str | None, model: str | None, n: int = 1) -> Any:
    from mlops_factory.console.readmodels.candidates import CandidateRecord

    return CandidateRecord(
        digest="sha256:" + f"{n:064x}",
        integrity="verified" if case else "digest_mismatch",
        path="x",
        case=case,
        model_id=model,
    )


def test_s2_attributed_records_keep_what_names_no_case_and_name_it() -> None:
    mine, other_model = record("anomaly_demo", "iforest", 1), record("anomaly_demo", "robust-distance", 2)
    other_case, forged, no_model = (
        record("fraud_demo", "xgboost", 3),
        record(None, None, 4),
        record("anomaly_demo", None, 5),
    )
    rows = [mine, other_model, other_case, forged, no_model]
    out, flags = scope.attributed_records(rows, Selector("anomaly_demo"))
    assert out == [mine, other_model, forged, no_model] and flags == ["unattributed_candidates"]
    out, flags = scope.attributed_records(rows, Selector("anomaly_demo", "iforest"))
    assert out == [mine, forged, no_model] and flags == ["unattributed_candidates"]
    out, flags = scope.attributed_records([mine, other_case], Selector("anomaly_demo", "iforest"))
    assert out == [mine] and flags == []
    assert scope.attributed_records(rows, scope.NONE) == (rows, [])


def test_s2_a_cut_scan_is_named_when_the_answer_uses_the_models_digests() -> None:
    cut = Selector("fraud_demo", "hgb-weighted", (D1,), complete=False)
    s = scope.scope_of(cut)
    assert s.applied == "partial" and s.unfiltered_sections == ["candidate_scan"]
    # an answer that does not use the digests (a table with no candidate) is not made partial by the cut
    assert scope.scope_of(cut, model_attributed=False).unfiltered_sections == ["model"]
    assert scope.scope_of(Selector("fraud_demo", "hgb-weighted", (D1,))).applied == "filtered"
    assert scope.scope_of(Selector("fraud_demo")).applied == "filtered"


def test_s2_the_collectors_drift_target_is_the_release_or_the_candidate() -> None:
    """The dashboard names a drift row's target the release id, else the candidate: the filter reads it as a
    candidate only when it is a digest. The rule is read from the collector so the two cannot diverge."""
    source = (ROOT / "src/mlops_factory/obs/dashboard/collect.py").read_text(encoding="utf-8")
    assert 'target = report.release_id or report.candidate or "unattributed"' in source
    kept, flags = scope.filter_rows(
        [Stub("drift", case="anomaly_demo", target="rel-" + "1" * 64)],
        Selector("anomaly_demo", "iforest", (D1,)),
        label,
        lambda r: r.section,
        candidate_keys=("candidate", "target"),
    )
    assert len(kept) == 1 and flags == ["model"]  # a release id names no model: kept at the project level
