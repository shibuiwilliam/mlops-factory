"""Y18-S1 (M9, ADR-0073 decision 7): every id, digest, case, model, request, workflow, permit and job is a
typed link to its detail screen.

* each kind opens the RIGHT route (`/cases/:case`, `/models/:digest`, `/releases/:release`,
  `/permits/:permit`, `/pipelines/:workflow`, `/experiments/:request`, `/jobs/:job`; a model opens the
  candidate list filtered to it); the router has exactly those detail screens and the frontend's list of
  them is the router's;
* a link keeps the Project and the Model of the address (a model link SETS them), and a page offset or
  another screen's filter does not go along;
* a value that has not the shape of an id, a marker, a blank and a target known to be unreadable are NOT
  links: they are text with the reason in words (the frontend's shapes are compared with the backend's:
  the same patterns);
* the detail routes are `by_id` in the backend's route table, take no project, carry no scope, and the
  client checks an id before it sends it; every screen builds a detail address in ONE place
  (`links/resources.ts`) and no file writes an `<a>`, an `href`, a `window.open` or a location by hand (a
  link is the router's `Link`, whose target is built from a checked id);
* the behaviour is asserted by running the Vitest files BY NAME, and again on COPIES of the source broken
  in the ways that matter (a model of any case accepted, the selection dropped from a link, an id of any
  shape linked, a non-link without its reason, an address that no route has accepted, an id requested
  without its shape being checked, a detail route missing from the router, the "not filtered by Project"
  note only on the candidate page): the same tests must then FAIL.

Without Node or `console/node_modules` these tests FAIL with that message (never skip).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from filelock import FileLock

from mlops_factory.console.readmodels import detail_models
from mlops_factory.console.readmodels.scope import ROUTE_CLASSES
from mlops_factory.console.webcheck import offline_env
from mlops_factory.contracts.base import CASES

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
SRC = CONSOLE / "src"
GENERATED = SRC / "api" / "generated"
DETAIL_ROUTES = {
    "/api/cases/{case}",
    "/api/releases/{release}",
    "/api/permits/{permit}",
    "/api/pipelines/{workflow}",
    "/api/experiments/{request}",
    "/api/jobs/{job}",
    "/api/quick/{run}",
    "/api/tracking/experiments/{experiment}",
    "/api/tracking/runs/{mlrun}",
    "/api/evaluations/{report}",
    "/api/development/{loop}",  # Y34
}
SCREEN_PATTERNS = [
    "/models/:digest",
    "/cases/:case",
    "/releases/:release",
    "/permits/:permit",
    "/pipelines/:workflow",
    "/experiments/:request",
    "/jobs/:job",
    "/quick/:run",
    "/tracking/:experiment",
    "/tracking/runs/:run",
    "/evaluations/:report",
    "/development/:loop",
]
Y18_FILES = [
    "src/links/resources.test.ts",
    "src/links/ResourceLink.test.tsx",
    "src/links/crawl.test.tsx",
    "src/views/CaseDetail.test.tsx",
    "src/views/ReleaseDetail.test.tsx",
    "src/views/PermitDetail.test.tsx",
    "src/views/WorkflowDetail.test.tsx",
    "src/views/ExperimentDetail.test.tsx",
    "src/views/LoopDetail.test.tsx",  # Y34
    "src/views/JobDetail.test.tsx",
    "src/views/CandidateDetail.test.tsx",
    "src/views/Cases.test.tsx",
    "src/views/Candidates.test.tsx",
    "src/api/detailClient.test.ts",
    "src/chipCoverage.test.tsx",
]


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y18 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*[\s\S]*?\*/", "", text)
    return re.sub(r"(?m)(?<![:\w])//[^\n]*", "", text)


def source(rel: str) -> str:
    return strip_comments((SRC / rel).read_text(encoding="utf-8"))


def app_files() -> list[Path]:
    support = {"testing.tsx", "testFixtures.ts", "setup.ts"}
    return [
        p
        for p in sorted(SRC.rglob("*"))
        if p.suffix in {".ts", ".tsx"}
        and GENERATED not in p.parents
        and ".test." not in p.name
        and p.name not in support
    ]


def run_vitest(cwd: Path, out: Path, files: list[str]) -> dict[str, Any]:
    env = offline_env(os.environ, sys.executable)
    for name in ("Y04_LIVE_FIXTURES", "Y15_LIVE_FIXTURES", "Y22_LIVE_FIXTURES", "Y18_LIVE_FIXTURES"):
        env.pop(name, None)
    run = subprocess.run(
        ["npx", "--no-install", "vitest", "run", "--reporter=json", f"--outputFile={out}", *files],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=420,
        check=False,
    )
    assert out.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-800:]}"
    report: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    report["exit_code"] = run.returncode
    report["tests"] = [
        {"file": Path(s["name"]).name, "name": t["fullName"], "status": t["status"]}
        for s in report["testResults"]
        for t in s["assertionResults"]
    ]
    return report


@pytest.fixture(scope="module")
def vitest(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, str]]:
    """The Y18 Vitest files, run once per pytest session (the console's tests use real timers)."""
    require_toolchain()
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    cache = shared / "y18-vitest-result.json"
    with FileLock(str(shared / "y18-vitest.lock"), timeout=1500):
        if not cache.is_file():
            report = run_vitest(CONSOLE, tmp_path_factory.mktemp("y18-vitest") / "report.json", Y18_FILES)
            assert report["numFailedTests"] == 0, [t for t in report["tests"] if t["status"] != "passed"][:5]
            assert report["exit_code"] == 0
            cache.write_text(json.dumps(report["tests"]), encoding="utf-8")
    loaded = json.loads(cache.read_text(encoding="utf-8"))
    assert isinstance(loaded, list)
    return loaded


def passed(tests: list[dict[str, str]], file: str, title: str, *, at_least: int = 1) -> list[dict[str, str]]:
    hits = [t for t in tests if t["file"] == file and title in t["name"]]
    assert len(hits) >= at_least, f"{file}: expected {at_least}+ test(s) named {title!r}, found {len(hits)}"
    bad = [t for t in hits if t["status"] != "passed"]
    assert bad == [], f"{file}: {title!r} did not pass: {bad}"
    return hits


# ----------------------------------------------------------------------------- what the router has


def router_paths() -> list[str]:
    text = source("routes.tsx")
    return re.findall(r"\{\s*path:\s*\"([^\"]+)\"\s*,\s*View:\s*\w+\s*\}", text)


def test_the_router_has_a_screen_for_every_kind_of_detail_and_the_frontends_list_is_the_routers() -> None:
    routed = router_paths()
    assert set(SCREEN_PATTERNS) <= set(routed), set(SCREEN_PATTERNS) - set(routed)
    resources = source("links/resources.ts")
    block = resources[resources.index("export const DETAIL_PATTERNS") :]
    block = block[: block.index("];")]
    listed = re.findall(r"\"(/[a-z]+(?:/[a-z]+)*/:[a-z]+)\"", block)
    assert sorted(listed) == sorted(p for p in routed if ":" in p) == sorted(SCREEN_PATTERNS)
    # every detail view has its own file and a test that renders it (also asserted by test_y04_views)
    for pattern in SCREEN_PATTERNS:
        view = re.search(rf'path:\s*"{re.escape(pattern)}"\s*,\s*View:\s*(\w+)', source("routes.tsx"))
        assert view is not None, pattern
        assert (SRC / "views" / f"{view.group(1)}.tsx").is_file()
        assert (SRC / "views" / f"{view.group(1)}.test.tsx").is_file()
    # the list screens a detail comes back to are still there (the breadcrumb's first step)
    for crumb in ("/cases", "/models", "/release", "/pipelines", "/development", "/async-jobs"):
        assert crumb in routed, crumb


def test_each_kind_of_resource_opens_the_right_route(vitest: list[dict[str, str]]) -> None:
    f = "resources.test.ts"
    for path in (
        "anomaly opens /cases/anomaly",
        "opens /models/sha256:",
        "opens /releases/rel-",
        "opens /permits/permit-0123456789abcdef",
        "opens /pipelines/pipeline-fraud-",
        "opens /experiments/req-forecast",
        "opens /jobs/job-0123456789abcdef",
        "opens /jobs/ij-0000000001-0000000001-000000001",
        "opens /jobs/bj-",
        "opens /development/exploop-req-forecast-1",  # Y34
    ):
        passed(vitest, f, path)
    passed(vitest, f, "a model opens the candidate list filtered to it")
    passed(vitest, f, "every path a link can open is a route of the router")
    passed(vitest, f, "the read behind each detail screen is the backend's route")
    passed(vitest, "ResourceLink.test.tsx", "is a link to the detail screen of an id that has the shape")
    passed(vitest, "ResourceLink.test.tsx", "following the link moves the router to the detail screen")
    # and each screen is reached by a link that is really on a screen (the crawl follows them all)
    passed(vitest, "crawl.test.tsx", "follows every link of every screen and each one leads to a screen")
    for view, heading in (
        ("CaseDetail", "shows the facts of the case, its models and candidates as links"),
        ("ReleaseDetail", "shows the release, its case, candidate and permit as links"),
        ("PermitDetail", "is view-only"),
        ("WorkflowDetail", "shows the stages like the Pipelines screen"),
        ("ExperimentDetail", "shows the request, its loops, its searches and trials"),
        ("JobDetail", "shows a ledger job"),
        ("LoopDetail", "shows per proposal what became of it"),
    ):
        passed(vitest, f"{view}.test.tsx", heading)
    passed(vitest, "JobDetail.test.tsx", "shows an asynchronous inference job")
    passed(vitest, "JobDetail.test.tsx", "shows a batch job")
    passed(vitest, "Cases.test.tsx", "the current candidate is a link that opens the candidate page")
    passed(vitest, "Candidates.test.tsx", "the digest is a link that opens the candidate page")


def test_a_link_keeps_the_project_and_the_model_of_the_address(vitest: list[dict[str, str]]) -> None:
    f = "resources.test.ts"
    passed(vitest, f, "a link to a detail keeps the Project and the Model")
    passed(vitest, f, "keeps nothing when nothing is selected, and does not carry a page offset")
    passed(vitest, f, "a link to a model SETS the selection to that model's case and itself")
    passed(vitest, "ResourceLink.test.tsx", "keeps the Project and Model of the address on a detail link")
    passed(vitest, "ResourceLink.test.tsx", "a model sets the selection to its case and itself")
    passed(vitest, "crawl.test.tsx", "keeps the Project of the address on every link to a detail")
    passed(vitest, "ReleaseDetail.test.tsx", "has the path back: Release > the release")
    passed(vitest, "CaseDetail.test.tsx", "has a path back: Cases > the case, and the list is a link")
    passed(vitest, "CaseDetail.test.tsx", "says it is addressed by its id and not filtered by Project")


def test_what_is_not_a_link_is_text_with_the_reason_in_words(vitest: list[dict[str, str]]) -> None:
    f = "resources.test.ts"
    passed(vitest, f, "has no shape: text with a reason", at_least=14)
    passed(vitest, f, "a marker (what the console shows for a value it could not show) is text")
    passed(vitest, f, "a blank is text, and the reason says no id was recorded")
    passed(vitest, f, "a model needs the case it belongs to, and must be a model of it")
    passed(vitest, f, "an id with a path or a scheme in it never reaches an address")
    g = "ResourceLink.test.tsx"
    passed(vitest, g, "a value without the shape is text with the reason in words, not a link")
    passed(vitest, g, "a marker is text, and its reason says the console showed only a marker")
    passed(vitest, g, "a target known to be unreadable is text with the caller's reason")
    passed(vitest, g, "a hostile id is text and never an address, a handler or markup")
    passed(vitest, "crawl.test.tsx", "a value that is not a link must give its reason")
    passed(vitest, "CaseDetail.test.tsx", "a value that is not measured is not a link")
    passed(
        vitest,
        "WorkflowDetail.test.tsx",
        "the stage's job is a link only where the ledger job is known to exist",
    )


def test_a_link_is_one_tab_stop_with_no_chip_and_no_control_inside(vitest: list[dict[str, str]]) -> None:
    g = "ResourceLink.test.tsx"
    passed(vitest, g, "has no chip and no control inside the link (one tab stop per link)")
    passed(
        vitest,
        g,
        "a digest is shown as a digest, linked, with its copy control beside the link and not in it",
    )


def test_an_unknown_or_unreadable_id_shows_a_not_found_panel_with_the_way_back(
    vitest: list[dict[str, str]],
) -> None:
    for view, title in (
        ("CaseDetail", "a 404 is a clear not-found panel"),
        ("ReleaseDetail", "a 404 is a clear not-found panel"),
        ("PermitDetail", "a 404 is a clear not-found panel"),
        ("WorkflowDetail", "a 404 is a clear not-found panel"),
        ("ExperimentDetail", "a 404 is a clear not-found panel"),
        ("JobDetail", "a 404 is a clear not-found panel"),
        ("CandidateDetail", "a 404 is shown as not found"),
    ):
        passed(vitest, f"{view}.test.tsx", title)
    for view in (
        "CaseDetail",
        "ReleaseDetail",
        "PermitDetail",
        "WorkflowDetail",
        "ExperimentDetail",
        "JobDetail",
    ):
        passed(vitest, f"{view}.test.tsx", "refused before any request")
        passed(vitest, f"{view}.test.tsx", "a 503 is named")
    passed(vitest, "CaseDetail.test.tsx", "a markup id in the address is not echoed and not requested")
    passed(vitest, "WorkflowDetail.test.tsx", "an id that is not a workflow id is refused before any request")


def test_a_part_that_could_not_be_read_is_said_so_and_is_never_shown_as_none(
    vitest: list[dict[str, str]],
) -> None:
    passed(vitest, "CaseDetail.test.tsx", "a list whose store could not be read is unreadable, not none")
    passed(vitest, "ReleaseDetail.test.tsx", "a store that could not be read is said so, not shown as none")
    passed(
        vitest,
        "ReleaseDetail.test.tsx",
        "one job store unreadable says which, and lists the jobs of the other",
    )
    passed(vitest, "ReleaseDetail.test.tsx", "tells a permit that is not named from one whose row is missing")
    passed(
        vitest,
        "PermitDetail.test.tsx",
        "operations and releases that could not be read are unreadable, not none",
    )
    passed(
        vitest, "WorkflowDetail.test.tsx", "jobs and loops that could not be read are unreadable, not none"
    )
    passed(
        vitest, "ExperimentDetail.test.tsx", "a budget and workflows that could not be read are unreadable"
    )
    passed(vitest, "JobDetail.test.tsx", "a workflow list that could not be read is unreadable, not none")
    parts = source("links/DetailParts.tsx")
    assert 'data-unreadable="true"' in parts and "unreadable ? (" in parts


def test_a_route_slot_the_route_could_not_say_is_unknown_and_the_path_back_of_a_job_is_its_own_list(
    vitest: list[dict[str, str]],
) -> None:
    passed(
        vitest, "ReleaseDetail.test.tsx", "a route document that could not be read leaves the slot unknown"
    )
    passed(vitest, "ReleaseDetail.test.tsx", "says the newest 50 operations are listed, newest first")
    passed(vitest, "JobDetail.test.tsx", "the path back of", at_least=3)
    passed(vitest, "CaseDetail.test.tsx", "says the release records are the newest, newest first")
    passed(
        vitest, "detailClient.test.ts", "send nothing but the path: no project, no model, no case, no page"
    )
    passed(vitest, "detailClient.test.ts", "refuse an id of the wrong shape without a request")


def test_every_heading_label_and_word_of_the_detail_screens_has_its_chip(
    vitest: list[dict[str, str]],
) -> None:
    """Y13's coverage runs on every detail screen, also with a Project and a Model selected (Y15's)."""
    f = "chipCoverage.test.tsx"
    for screen in (
        "Case detail (/cases/anomaly)",
        "Release detail (/releases/rel-",
        "Release detail (retained slot)",
        "Permit detail (/permits/permit-",
        "Workflow detail (/pipelines/pipeline-",
        "Experiment detail (/experiments/req-forecast)",
        "Job detail (ledger) (/jobs/job-",
        "Job detail (asynchronous) (/jobs/ij-",
        "Job detail (batch) (/jobs/bj-",
    ):
        hits = passed(vitest, f, screen, at_least=2)  # Y13's check, and Y15's with a selection
        assert {h["status"] for h in hits} == {"passed"}
    # the terms the detail screens name exist in the glossary, with a Japanese reading and a design source
    entries = {}
    for name in ("screens", "concepts", "fields", "metrics", "words"):
        entries.update(
            json.loads((SRC / "glossary" / "entries" / f"{name}.json").read_text(encoding="utf-8"))
        )
    for term in (
        "screen.case_detail",
        "screen.release_detail",
        "screen.permit_detail",
        "screen.workflow_detail",
        "screen.experiment_detail",
        "screen.job_detail",
        "concept.related_resources",
        "concept.release_timeline",
        "concept.request_budget",
        "field.release_id",
        "field.permit_id",
        "field.route_slot",
        "field.request_id",
        "field.request_state",
        "field.job_kind",
        "field.stage_jobs",
        "field.workflow_experiments",
        "word.current",
        "word.retained",
        "word.not_routed",
        "metric.from_generation",
        "metric.to_generation",
    ):
        assert term in entries, term
        assert entries[term]["source"]["doc"].startswith("docs/design/"), term


# ------------------------------------------------------------------ the frontend's shapes are the backend's


def ts_shape(name: str) -> str:
    text = source("links/resources.ts")
    match = re.search(rf"^\s*{name}:\s*/(.+)/,?\s*$", text, re.MULTILINE)
    assert match is not None, name
    return match.group(1)


def backend_pattern(annotated: Any) -> str:
    """The `pattern` of an `Annotated[str, Field(pattern=...)]` type."""
    for field in annotated.__metadata__:
        for item in field.metadata:
            if getattr(item, "pattern", None) is not None:
                return str(item.pattern)
    raise AssertionError("no pattern")


def test_the_frontends_id_shapes_are_the_backends() -> None:
    assert ts_shape("release") == backend_pattern(detail_models.ReleaseId)
    assert ts_shape("permit") == backend_pattern(detail_models.PermitId)
    assert ts_shape("candidate") == r"^sha256:[0-9a-f]{64}$"
    assert ts_shape("experiment") == backend_pattern(detail_models.RequestId)
    cases = "|".join(CASES)
    text = source("links/resources.ts")
    assert "pipeline-(?:${CASES})-[0-9]{10}-[0-9]{10}-[0-9]{9}$" in text
    assert (
        backend_pattern(detail_models.WorkflowId)
        == f"^pipeline-(?:{cases})-[0-9]{{10}}-[0-9]{{10}}-[0-9]{{9}}$"
    )
    # a quick modeling run (Y31): `{YYYYMMDD}-{uuid4}`, the pattern of the quick module's own run id
    from mlops_factory.console.readmodels import quick_models
    from mlops_factory.quick.ids import RUN_ID_RE

    assert ts_shape("quick") == quick_models.RUN_ID_PATTERN
    assert re.fullmatch(ts_shape("quick"), "20261120-3b9f0e2a-6c1d-4f4e-9a57-0d8c2b1e7a10")
    assert RUN_ID_RE.fullmatch("20261120-3b9f0e2a-6c1d-4f4e-9a57-0d8c2b1e7a10")
    # an MLflow experiment and run (Y32): a numeric id and 32 hex digits, as the by-id routes validate them
    from mlops_factory.console.readmodels import tracking_models

    assert ts_shape("tracking_experiment") == tracking_models.EXPERIMENT_ID_PATTERN
    assert ts_shape("tracking_run") == tracking_models.RUN_ID_PATTERN
    # an evaluation report (Y33): the digest of its content, as the by-id route validates it
    assert ts_shape("evaluation") == "^sha256:[0-9a-f]{64}$"
    # an experiment loop (Y34): the pattern and the longest id of the by-id route
    from mlops_factory.console.readmodels import loop_detail_models

    assert ts_shape("loop") == f"^{loop_detail_models.LOOP_ID_PATTERN}$"
    assert f"const MAX_LOOP_ID = {loop_detail_models.MAX_LOOP_ID};" in text
    job = re.search(r"^\s*job:\s*/(.+)/,\s*$", text, re.MULTILINE)
    assert job is not None
    assert job.group(1) == "^(?:job-[0-9a-f]{16}|ij-[0-9]{10}-[0-9]{10}-[0-9]{9}|bj-[0-9a-f]{16})$"
    assert backend_pattern(detail_models.LedgerJobId) == r"^job-[0-9a-f]{16}$"
    assert backend_pattern(detail_models.AsyncJobId) == r"^ij-[0-9]{10}-[0-9]{10}-[0-9]{9}$"
    assert backend_pattern(detail_models.BatchJobId) == r"^bj-[0-9a-f]{16}$"
    # the case names the link accepts are the six cases
    case_list = (SRC / "components" / "CaseList.ts").read_text(encoding="utf-8")
    assert re.findall(r'"([a-z]+)"', case_list.split("=", 1)[1]) == list(CASES)


def test_the_detail_routes_are_by_id_take_no_project_and_carry_no_scope() -> None:
    assert {p for p, kind in ROUTE_CLASSES.items() if kind == "by_id"} == {
        "/api/candidates/{digest}",
        "/api/devmetrics/{digest}",  # Y33: a candidate's dev metrics (a part of its screen, not a screen)
        *DETAIL_ROUTES,
    }
    doc = json.loads((CONSOLE / "openapi.json").read_text(encoding="utf-8"))
    schemas = doc["components"]["schemas"]
    for path in DETAIL_ROUTES:
        assert set(doc["paths"][path]) == {"get"}, path  # read-only: no other method
        operation = doc["paths"][path]["get"]
        assert {p["name"] for p in operation["parameters"]} == {path.split("{")[1].rstrip("}")}, path
        ref = operation["responses"]["200"]["content"]["application/json"]["schema"]["$ref"]
        model = schemas[ref.rsplit("/", 1)[1]]
        assert "scope" not in model["properties"], path
        assert model.get("additionalProperties") is False, path
        assert {"404", "422", "503"} <= set(operation["responses"]), path
    # the client calls each of them with the id checked first, and carries no selection on them
    client = source("api/client.ts")
    for path in DETAIL_ROUTES:
        match = re.search(rf'getAt\("{re.escape(path)}",[^\n]*', client)
        assert match is not None, path
        assert "scopeParams" not in match.group(0), path
    assert client.count("idOr(") == 11  # one use for each detail route
    assert "isResourceId(kind, id)" in client
    queries = source("api/detailQueries.ts")
    assert "useScopeQuery" not in queries and "scopeKey" not in queries


# ----------------------------------------------------------------------------- how a link is written


def test_no_file_writes_an_anchor_an_href_or_a_location_by_hand() -> None:
    link_files = []
    for path in app_files():
        rel = path.relative_to(SRC).as_posix()
        text = strip_comments(path.read_text(encoding="utf-8"))
        assert not re.search(
            r"<a[\s>]|\bhref\s*=|window\s*\.\s*open|\blocation\s*\.\s*(?:href|assign|replace)", text
        ), rel
        if re.search(r"from \"react-router\"", text) and re.search(r"\b(?:Link|NavLink)\b", text):
            link_files.append(rel)
        # a `to` is never a template of text: an object built from a checked id, or the router's helper
        for match in re.finditer(r"\bto=\{`([^`]*)`\}", text):
            raise AssertionError(f"{rel}: a link target built from text: {match.group(0)}")
    assert set(link_files) == {
        "App.tsx",
        "charts/ui.tsx",
        "components/DigestText.tsx",
        "links/Breadcrumbs.tsx",
        "links/DetailParts.tsx",
        "links/ResourceLink.tsx",
    }, link_files


def test_a_detail_address_is_built_in_one_place() -> None:
    """Only `links/resources.ts` knows the shape of `/cases/<id>` and the rest; a screen hands over an id."""
    builders = (
        r"[\"'`]/cases/",
        r"[\"'`]/releases/",
        r"[\"'`]/permits/",
        r"[\"'`]/pipelines/",
        r"[\"'`]/experiments/",
        r"[\"'`]/jobs/",
        r"[\"'`]/development/\$\{",  # (the list of loops is `/development`)
        r"[\"'`]/models/\$\{",
    )
    for path in app_files():
        rel = path.relative_to(SRC).as_posix()
        if rel in {"links/resources.ts", "links/DetailScreen.tsx", "routes.tsx"}:
            continue
        text = strip_comments(path.read_text(encoding="utf-8"))
        for pattern in builders:
            assert not re.search(pattern, text), f"{rel}: builds a detail address by hand ({pattern})"
    resources = source("links/resources.ts")
    for built in (
        "`/cases/${id}`",
        "`/models/${id}`",
        "`/releases/${id}`",
        "`/permits/${id}`",
        "`/pipelines/${id}`",
    ):
        assert built in resources, built


def test_every_id_a_screen_shows_goes_through_the_resource_link() -> None:
    """The screens and parts that show ids use the one component; row lists link the dimensions naming one."""
    for rel in (
        "views/Cases.tsx",
        "views/Candidates.tsx",
        "views/Pipelines.tsx",
        "views/Search.tsx",
        "views/Development.tsx",
        "views/AsyncJobs.tsx",
        "components/CaseParts.tsx",
        "components/CandidateFacts.tsx",
        "components/RowsTable.tsx",
        "components/MeasureValue.tsx",
        "components/ActionPanel.tsx",
        "views/ReleaseDetail.tsx",
        "views/PermitDetail.tsx",
        "views/JobDetail.tsx",
        "views/WorkflowDetail.tsx",
        "views/ExperimentDetail.tsx",
        "views/CaseDetail.tsx",
    ):
        text = source(rel)
        assert re.search(
            r"\b(?:ResourceLink|AutoResourceLink|LoopLink|CandidatesTable|CaseFacts)\b|resource=", text
        ), rel
    rows = source("components/RowsTable.tsx")
    table = rows[rows.index("export const RESOURCE_DIMENSIONS") :]
    table = table[: table.index("};")]
    named = dict(re.findall(r"^\s*([a-z_]+):\s*\"([a-z]+)\",?$", table, re.MULTILINE))
    assert named == {
        "case": "case",
        "candidate": "candidate",
        "release_id": "release",
        "from_release": "release",
        "to_release": "release",
        "used_by_release": "release",
        "permit_id": "permit",
        "job_id": "job",
        "evaluation_report": "evaluation",  # Y33: the report has a screen
    }
    # a dimension that names something with no detail screen stays text: it is not in the table
    for none in ("op_id", "plan_digest", "permit_digest", "upstream", "experiment_id"):
        assert none not in named


# ----------------------------------------------------------------------------- the checks are not vacuous


def _copy_console(dest: Path) -> Path:
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


ANY_MODEL = (
    "    if (owner === undefined || owner === null || !isProject(owner) || !isModelOf(owner, id)) {",
    "    if (owner === undefined || owner === null || !isProject(owner)) {",
)
SELECTION_DROPPED = (
    "  return { ok: true, pathname: detailPath(kind, id), search: carriedSearch(currentSearch) };",
    '  return { ok: true, pathname: detailPath(kind, id), search: "" };',
)
ANY_RELEASE_SHAPE = (
    "  release: /^rel-[0-9a-f]{64}$/,",
    "  release: /^rel-/,",
)
NO_REASON = (
    '        <span className="hint resource-reason" data-resource-reason="true">',
    '        <span className="hint" data-resource-reason-removed="true">',
)
ANY_ADDRESS = (
    "  if (routeOf(pathname) === null) problems.push(`${href}: no screen has this address`);",
    '  if (routeOf(pathname) === "") problems.push(`${href}: no screen has this address`);',
)
ID_NOT_CHECKED = (
    "  const valid = id !== undefined && isResourceId(kind, id);",
    "  const valid = id !== undefined;",
)
ROUTE_MISSING = (
    '  { path: "/releases/:release", View: ReleaseDetail },\n',
    "",
)
NONE_FOR_UNREADABLE = (
    "      {unreadable ? (",
    "      {false ? (",
)
LEDGER_JOB_ON_THE_JOBS_LIST = (
    '  return id.startsWith("job-")\n    ? { label: t("views.job_detail.trail_ledger"), path: "/ledger" }',
    '  return true\n    ? { label: t("views.job_detail.trail_async_jobs"), path: "/async-jobs" }',
)
RELEASE_SLOT_FROM_ROUTE_ONLY = (
    '  unknown: {\n    term: "word.unknown",',
    '  unknown: {\n    term: "word.current",',
)
DETAIL_NOTE_ONLY_FOR_CANDIDATES = (
    "  const detail = DETAIL_PATTERNS.some((pattern) => matchPath(pattern, location.pathname) !== null);",
    '  const detail = matchPath("/models/:digest", location.pathname) !== null;',
)


@pytest.mark.parametrize(
    ("rel", "old_new", "test_file", "must_fail"),
    [
        (
            "links/resources.ts",
            ANY_MODEL,
            "src/links/resources.test.ts",
            "a model needs the case it belongs to, and must be a model of it",
        ),
        (
            "links/resources.ts",
            SELECTION_DROPPED,
            "src/links/resources.test.ts",
            "a link to a detail keeps the Project and the Model",
        ),
        (
            "links/resources.ts",
            ANY_RELEASE_SHAPE,
            "src/links/resources.test.ts",
            "has no shape: text with a reason",
        ),
        (
            "links/ResourceLink.tsx",
            NO_REASON,
            "src/links/ResourceLink.test.tsx",
            "a value without the shape is text with the reason in words, not a link",
        ),
        (
            "links/crawl.test.tsx",
            ANY_ADDRESS,
            "src/links/crawl.test.tsx",
            "the address /nowhere",
        ),
        (
            "links/DetailScreen.tsx",
            ID_NOT_CHECKED,
            "src/views/CaseDetail.test.tsx",
            "an id that is not a case is refused before any request",
        ),
        (
            "routes.tsx",
            ROUTE_MISSING,
            "src/links/crawl.test.tsx",
            "follows every link of every screen and each one leads to a screen that exists and answers",
        ),
        (
            "links/DetailParts.tsx",
            NONE_FOR_UNREADABLE,
            "src/views/ReleaseDetail.test.tsx",
            "a store that could not be read is said so, not shown as none",
        ),
        (
            "views/ReleaseDetail.tsx",
            RELEASE_SLOT_FROM_ROUTE_ONLY,
            "src/views/ReleaseDetail.test.tsx",
            "a route document that could not be read leaves the slot unknown",
        ),
        (
            "views/JobDetail.tsx",
            LEDGER_JOB_ON_THE_JOBS_LIST,
            "src/views/JobDetail.test.tsx",
            "the path back of",
        ),
        (
            "scope/ScopeBar.tsx",
            DETAIL_NOTE_ONLY_FOR_CANDIDATES,
            "src/views/CaseDetail.test.tsx",
            "says it is addressed by its id and not filtered by Project",
        ),
    ],
)
def test_a_broken_copy_of_the_source_fails_the_named_tests(
    tmp_path: Path, rel: str, old_new: tuple[str, str], test_file: str, must_fail: str
) -> None:
    require_toolchain()
    copy = _copy_console(tmp_path / "console")
    target = copy / "src" / rel
    text = target.read_text(encoding="utf-8")
    old, new = old_new
    assert old in text, f"{rel}: the text to break is not there any more: {old[:60]!r}"
    target.write_text(text.replace(old, new, 1), encoding="utf-8")
    report = run_vitest(copy, tmp_path / "report.json", [test_file])
    failed = [t["name"] for t in report["tests"] if t["status"] == "failed"]
    assert report["exit_code"] != 0, "the broken copy still passes"
    assert any(must_fail in name for name in failed), (must_fail, failed[:5])
