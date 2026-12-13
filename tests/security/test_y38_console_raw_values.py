"""Y38-S1 (security): over the M12 fixture project, no answer of any read route of the console and nothing the console
process prints holds a canary, and the readers do not follow a link or open a pipe where the ledger or the reports
are (ADR-0077, design 17 sections 5 and 8). The screens as a real browser renders them are scanned by
`tests/integration/test_y38_console_fixture_project.py`.

The project is the browser check's fixture with the M12 records (`e2echeck.build_fixture_project`, `plant_m12`):
synthetic only, with a canary in each place a value could come from. The console is its own process
(`factory console serve --as operator`); every GET route of the OpenAPI document it serves is asked (a route with an
id this module has no ids for fails), with ids that exist, ids that do not and ids of another shape, and with the
page and Project queries.

Limits, stated: the scan looks for the planted strings (and their base64, hex, escaped and encoded forms) and for
the shapes of a leak (`CANARY-`, a home path, a traceback); it does not show that no other value could leave.
"""

# ruff: noqa: E501  (the long lines are sentences of the description and fixtures)

from __future__ import annotations

import contextlib
import json
import os
import shutil
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.console import e2echeck as e2e
from mlops_factory.console import e2efixture
from mlops_factory.console.app import create_app
from mlops_factory.console.readmodels.build import marker
from mlops_factory.console.readmodels.dashboard import dashboard_files_refused
from mlops_factory.console.readmodels.files import contract_refused
from mlops_factory.console.readmodels.ledger import ledger_refused
from mlops_factory.paths import FactoryPaths, find_project_root
from mlops_factory.runtime.router import publish_route
from mlops_factory.testing.kits.approval import shared_template

PORT = 8381
BASE = f"http://127.0.0.1:{PORT}"
QUERIES: tuple[dict[str, str], ...] = (
    {},
    {"limit": "100"},
    {"limit": "1", "offset": "1"},
    {"project": "anomaly_demo"},
    {"project": "anomaly_demo", "model": "iforest"},
    {"project": "<script>window.__xss_request=1</script>"},
)
NOWHERE = ("sha256:" + "0" * 64, "%3Cscript%3E", "a" * 300)


@dataclass
class World:
    project: e2e.FixtureProject
    data: e2efixture.M12Data
    console: e2e.ConsoleProcess
    answers: list[tuple[str, int, str]]  # (request, status, body and headers)
    plain: dict[str, tuple[int, str]]  # path asked without a query -> (status, body)
    routes: list[str]  # the GET routes of the OpenAPI document the console serves
    ids: dict[str, tuple[str, ...]]  # route with an id -> the ids of records that are there


def ids_of(
    project: e2e.FixtureProject, data: e2efixture.M12Data, jobs: list[str]
) -> dict[str, tuple[str, ...]]:
    return {
        "/api/candidates/{digest}": (*project.candidates, *data.candidates),
        "/api/devmetrics/{digest}": (*project.candidates, *data.candidates),
        "/api/cases/{case}": CASES,
        "/api/releases/{release}": (project.release_id,),
        "/api/permits/{permit}": tuple(project.permits.values()),
        "/api/pipelines/{workflow}": (
            "pipeline-anomaly_demo-0000000007-0000000007-000000007",
            "pipeline-anomaly_demo-0000000008-0000000008-000000008",
        ),
        "/api/experiments/{request}": ("req-y07-forecast", e2efixture.LOOP_REQUEST),
        "/api/jobs/{job}": (*jobs, data.async_job, "bj-" + e2efixture.BATCH_KEY[3:19]),
        "/api/quick/{run}": (project.quick_run, data.quick_failed, data.quick_hostile),
        "/api/tracking/experiments/{experiment}": ("0", "1", "2", "3"),
        "/api/tracking/runs/{mlrun}": (
            e2e.TRACKING_RUN_ID,
            e2e.TRACKING_QUICK_RUN_ID,
            e2e.TRACKING_DELETED_RUN_ID,
        ),
        "/api/evaluations/{report}": (*project.reports, data.inconclusive_report, data.refused_report),
        "/api/development/{loop}": ("exploop-req-y07-forecast-1", data.loop),
    }


def ledger_jobs(paths: FactoryPaths) -> list[str]:
    import sqlite3

    conn = sqlite3.connect(paths.control_db)
    try:
        return [str(r[0]) for r in conn.execute("SELECT job_id FROM jobs")]
    finally:
        conn.close()


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> Iterator[World]:
    work = tmp_path_factory.mktemp("y38s")
    project = e2e.build_fixture_project(work / "fixture", template=shared_template(tmp_path_factory))
    console: e2e.ConsoleProcess | None = None
    try:
        data = e2e.plant_m12(project)
        console = e2e.start_console(project, work)
        ids = ids_of(project, data, ledger_jobs(project.paths))
        answers: list[tuple[str, int, str]] = []
        plain: dict[str, tuple[int, str]] = {}
        with httpx.Client(base_url=console.base_url, trust_env=False, timeout=60) as client:
            document = client.get("/api/openapi.json").json()
            routes = sorted(p for p, methods in document["paths"].items() if "get" in methods)
            for route in routes:
                if "{" in route:
                    assert route in ids, f"{route}: a route with an id this scan has no ids for"
                    head = route.split("{")[0]
                    paths = [head + i for i in (*ids[route], *NOWHERE)]
                else:
                    paths = [route]
                for path in paths:
                    for query in QUERIES:
                        answer = client.get(path, params=query)
                        headers = "\n".join(f"{k}: {v}" for k, v in answer.headers.items())
                        answers.append((f"{path} {query}", answer.status_code, f"{answer.text}\n{headers}"))
                        if not query:
                            plain[path] = (answer.status_code, answer.text)
        yield World(project, data, console, answers, plain, routes, ids)
    finally:
        if console is not None:
            console.stop()
        project.close()


def forbidden(world: World) -> dict[str, str]:
    out = world.project.secrets()
    out.update({f"hostile:{k}": v for k, v in e2e.HOSTILE.items()})
    return out


# ----------------------------------------------------------------------------- the scan


def test_every_canary_is_planted_in_the_project(world: World) -> None:
    """The control of the scan: a canary that is in no file could never be found in an answer."""
    held = [p.read_bytes() for p in world.project.root.rglob("*") if p.is_file() and not p.is_symlink()]
    planted = {**e2e.CANARIES, **e2efixture.M12_CANARIES}
    assert set(e2efixture.secrets().values()) <= set(world.project.secrets().values())
    missing = []
    for name, value in planted.items():
        forms = {value.encode(), json.dumps(value)[1:-1].encode()}
        if not any(form in blob for blob in held for form in forms):
            missing.append(name)
    assert missing == []


def test_every_read_route_answered_with_records(world: World) -> None:
    """The scan reads answers with content: every route answers 200 without a query, a route with an id for
    EVERY record the fixture holds, and no request failed the server."""
    assert [(a, s) for a, s, _ in world.answers if s >= 500] == []
    asked = {
        path
        for route in world.routes
        for path in ([route.split("{")[0] + i for i in world.ids[route]] if "{" in route else [route])
    }
    assert {path: world.plain[path][0] for path in asked if world.plain[path][0] != 200} == {}
    for prefix in (
        "/api/quick",
        "/api/tracking",
        "/api/evaluations",
        "/api/devmetrics",
        "/api/development",
        "/api/data",
        "/api/inference",
        "/api/activity",
    ):
        assert any(route.startswith(prefix) for route in world.routes), prefix
    everything = "".join(body for _, _, body in world.answers)
    # what was planted is there as a record: shown as a marker or by its id, never as itself
    for shown in (world.data.quick_hostile, world.data.inconclusive_report, world.data.loop, "text-sha256:"):
        assert shown in everything, shown


def test_the_record_that_holds_each_canary_is_read_by_the_console(world: World) -> None:
    """A canary in a place nothing looks at would never reach an answer, whatever the console did with what it
    reads. So for every planted place an answer must show what the console takes from that record: the marker of
    the value, or a field of the record that holds it. Values the console never opens (an asynchronous job's
    input and result, the batch key) are checked only as far as the record they belong to is listed."""

    def body(path: str) -> dict[str, Any]:
        status, text = world.plain[path]
        assert status == 200, (path, status)
        found: dict[str, Any] = json.loads(text)
        return found

    def items(path: str, key: str) -> dict[Any, dict[str, Any]]:
        return {i[key]: i for i in body(path)["items"]}

    def marked(name: str, path: str) -> bool:
        return marker(e2efixture.M12_CANARIES[name]) in world.plain[path][1]

    data, released = world.data, world.project.release_candidate
    hostile, loop = f"/api/quick/{data.quick_hostile}", f"/api/development/{data.loop}"
    quick = body(hostile)["item"]
    failed = body(f"/api/quick/{data.quick_failed}")["item"]
    candidate = body(f"/api/candidates/{data.candidates[0]}")["item"]
    report = body(f"/api/evaluations/{data.inconclusive_report}")["item"]
    refused = body(f"/api/evaluations/{data.refused_report}")["item"]
    intakes = [i["candidate"] for i in body("/api/evaluations/intakes")["items"]]
    kept = body(loop)
    manifests = items("/api/data/manifests", "file_asset_id")
    cards = [c for c in body("/api/data/cards")["slots"] if c["card_state"] == "present"]
    steps = [s["step_state"] for r in body("/api/data/runs")["items"] for s in r["steps"]]
    batch = items("/api/batch-jobs", "job_id")
    jobs = items("/api/async-jobs", "status")
    explained = items("/api/inference/explanations", "candidate")
    read = {
        "quick_column": marked("quick_column", hostile),
        "quick_extra": quick["summary_state"] == "present",
        "quick_reason": failed["run_state"] == "failed",
        "candidate_note": candidate["integrity"] == "verified",
        "report_reason": report["integrity"] == "verified",
        "report_note": report["integrity"] == "verified",
        "report_file": refused["integrity"] == "refused" and refused["problem"] is not None,
        "intake_detail": set(data.candidates) <= set(intakes),
        "hypothesis": marked("hypothesis", loop),
        "hypothesis_value": marked("hypothesis_value", loop),
        "loop_reason": (kept["summary"]["status"], kept["summary"]["stop_reason"]) == ("kept", "other"),
        "manifest_note": manifests["ai4i2020"]["note_count"] == 2,
        "manifest_body": manifests["sms-spam"]["problem"] == "invalid_json",
        "card_text": len(cards) == 3 and all(c["other_heading_count"] == 1 for c in cards),
        "case_run": "waiting_human" in steps,
        "batch_key": batch["bj-" + e2efixture.BATCH_KEY[3:19]]["status"] == "completed",
        "async_input": jobs["queued"]["record_count"]["value"] == 1,
        "async_owner": jobs["queued"]["deduplicated_by_client"] is True,
        # the size of the stored result, which holds the canary
        "async_result": jobs["succeeded"]["result_bytes"]["value"]
        == len(json.dumps({"predictions": [e2efixture.M12_CANARIES["async_result"]]}).encode()),
        "explanation": explained[released]["explanation"]["value"] == "unfaithful",
        "japanese": marked("japanese", loop),
        "card_number": marked("card_number", loop),
    }
    assert set(read) == set(e2efixture.M12_CANARIES), "a planted place without its check"
    assert [name for name, shown in read.items() if not shown] == []


def test_no_answer_of_any_read_route_holds_a_canary(world: World) -> None:
    texts = {request: body for request, _, body in world.answers}
    assert e2e.scan_texts(texts, forbidden(world)) == []


def test_the_console_process_output_holds_no_canary(world: World) -> None:
    log = world.console.raw_output()
    assert "console listening on" in log and "/api/activity" in log and "/api/data/cards" in log
    secrets = world.project.secrets()
    assert e2e.scan_texts({"console.log": log}, secrets) == []


def test_the_scan_finds_a_canary_that_is_there(world: World) -> None:
    for value in e2efixture.M12_CANARIES.values():
        assert e2e.scan_texts({"x": f"a {value} b"}, world.project.secrets()), value


# ----------------------------------------------------------------------------- links and pipes (the readers)

LEDGER_ROUTES = (
    "/api/overview",
    "/api/cases",
    "/api/releases",
    "/api/releases/operations",
    "/api/releases/permits",
    "/api/inference",
    "/api/drift",
    "/api/feedback",
    "/api/review-queue",
    "/api/ledger/jobs",
    "/api/ledger/budget",
    "/api/kill-switch",
    "/api/pipelines",
    "/api/tuning",
    "/api/development",
    "/api/quick/{run}",
    "/api/evaluations",
    "/api/evaluations/intakes",
    "/api/async-jobs",
    "/api/batch-jobs",
    "/api/activity",
)


def copy_of(world: World, tmp_path: Path) -> FactoryPaths:
    root = tmp_path / "copy"
    shutil.copytree(world.project.root, root, symlinks=True)
    return FactoryPaths(root)


def serve(paths: FactoryPaths) -> Iterator[TestClient]:
    app = create_app(paths.root, port=PORT, default_static=False)
    try:
        with TestClient(app, base_url=BASE, raise_server_exceptions=False) as client:
            yield client
    finally:
        app.state.console.close()


# a pipe that is opened would block for ever, in C where a signal does not end it: the watchdog is a thread
@pytest.mark.timeout(180, method="thread")
@pytest.mark.parametrize("suffix", ["-journal", "-wal"])
def test_a_pipe_beside_the_ledger_stops_no_screen(world: World, tmp_path: Path, suffix: str) -> None:
    paths = copy_of(world, tmp_path)
    run = world.data.quick_hostile
    for client in serve(paths):
        side = paths.control_db.with_name(paths.control_db.name + suffix)
        side.unlink(missing_ok=True)
        os.mkfifo(side)
        for route in LEDGER_ROUTES:
            answer = client.get(route.replace("{run}", run))
            assert answer.status_code in (200, 503), (route, answer.status_code)
        listed = client.get("/api/development").json()
        assert listed["items"] is None, "a ledger beside a pipe is not read"


@pytest.mark.timeout(120)
def test_a_linked_factory_directory_is_not_followed(world: World, tmp_path: Path) -> None:
    paths = copy_of(world, tmp_path)
    for client in serve(paths):
        assert client.get("/api/development").json()["items"]
        elsewhere = tmp_path / "factory-elsewhere"
        paths.factory.rename(elsewhere)
        paths.factory.symlink_to(elsewhere, target_is_directory=True)
        # a list says it cannot be read (never an empty list), a dashboard screen and a run are unavailable
        listed = client.get("/api/development").json()
        assert listed["items"] is None and listed["total"]["value"] is None
        for route in ("/api/ledger/jobs", "/api/overview", f"/api/quick/{world.data.quick_hostile}"):
            assert client.get(route).status_code == 503, route
        assert client.get("/api/quick").json()["items"] is None


@pytest.mark.timeout(120)
def test_a_linked_reports_directory_is_not_followed(world: World, tmp_path: Path) -> None:
    paths = copy_of(world, tmp_path)
    run = world.project.quick_run
    for client in serve(paths):
        assert client.get(f"/api/quick/{run}").json()["item"]["summary_state"] == "present"
        elsewhere = tmp_path / "reports-elsewhere"
        paths.reports.rename(elsewhere)
        paths.reports.symlink_to(elsewhere, target_is_directory=True)
        assert client.get(f"/api/quick/{run}").status_code == 503
        listed = client.get("/api/quick").json()
        assert listed["items"] is None and listed["total"]["value"] is None
        evaluations = client.get("/api/evaluations").json()
        assert evaluations["store"] == "refused" and evaluations["items"] is None


@pytest.mark.timeout(120)
def test_a_project_reached_through_a_link_above_its_root_is_still_read(world: World, tmp_path: Path) -> None:
    """The guards look from `.factory` down (the newer readers from the project root down): a parent of the
    root that is a link, as `/var` and `/tmp` are on macOS, refuses nothing."""
    paths = copy_of(world, tmp_path / "real")
    (tmp_path / "alias").symlink_to(tmp_path / "real", target_is_directory=True)
    through = FactoryPaths(tmp_path / "alias" / paths.root.name)
    assert through.root != paths.root and (tmp_path / "alias").is_symlink()
    assert not ledger_refused(paths) and not ledger_refused(through)
    if paths.root.parts[:3] == ("/", "private", "var"):  # macOS: the same project, spelled through `/var`
        assert Path("/var").is_symlink()
        assert not ledger_refused(FactoryPaths(Path("/var", *paths.root.parts[3:])))
    run = world.project.quick_run
    for client in serve(through):
        for route in LEDGER_ROUTES:
            answer = client.get(route.replace("{run}", run))
            assert answer.status_code == 200, (route, answer.status_code, answer.text[:200])
        assert client.get("/api/development").json()["items"]
        assert client.get("/api/ledger/jobs").json()["items"]
        assert client.get("/api/quick").json()["items"]
        assert client.get(f"/api/quick/{run}").json()["item"]["summary_state"] == "present"
        assert client.get("/api/evaluations").json()["store"] == "present"
        assert client.get("/api/async-jobs").json()["store"] == "present"
        activity = client.get("/api/activity?limit=100").json()
        assert {s["store"] for s in activity["stores"]} == {"present"}


@pytest.mark.timeout(120, method="thread")  # (as above)
def test_a_pipe_beside_the_job_store_stops_no_screen(world: World, tmp_path: Path) -> None:
    paths = copy_of(world, tmp_path)
    for client in serve(paths):
        assert client.get("/api/async-jobs").json()["store"] == "present"
        side = paths.factory / "inference-jobs" / "jobs.sqlite-journal"
        side.unlink(missing_ok=True)
        os.mkfifo(side)
        body = client.get("/api/async-jobs").json()
        assert body["store"] == "unreadable" and body["items"] is None and body["total"]["value"] is None
        assert client.get(f"/api/jobs/{world.data.async_job}").status_code == 503


# ----------------------------------------------------------------------------- links and pipes (the dashboard)

# the routes that are the dashboard's: without a build they are unavailable. `{release}` is the fixture's release
DASHBOARD_ROUTES = (
    "/api/overview",
    "/api/cases",
    "/api/cases/anomaly_demo",
    "/api/releases",
    "/api/releases/{release}",
    "/api/inference",
    "/api/drift",
    "/api/feedback",
    "/api/review-queue",
    "/api/ledger/jobs",
    "/api/ledger/budget",
)
REPORT = "ab" * 32 + ".json"
BATCH_OUTPUTS = f"reports/batch/{e2efixture.BATCH_KEY}"
REPLAY_REPORTS = "replays/drift/sc-y38-r0001/.factory/reports/drift"
# where the build opens a file by name or by listing, below `.factory`
PIPES = (
    "runtime/profile.json",
    "events/predictions/1-2.jsonl",
    f"reports/drift/{REPORT}",
    f"{REPLAY_REPORTS}/{REPORT}",
    f"reports/evaluation/reports/{REPORT}",
    f"{BATCH_OUTPUTS}/manifest.json",
    f"{BATCH_OUTPUTS}/output.parquet",
)
LINKED = (
    "reports",
    "reports/drift",
    f"reports/drift/{REPORT}",
    "reports/evaluation",
    "reports/evaluation/reports",
    f"reports/evaluation/reports/{REPORT}",
    "reports/batch",
    BATCH_OUTPUTS,
    f"{BATCH_OUTPUTS}/failed_rows.json",
    "replays",
    "replays/drift",
    "replays/drift/sc-y38-r0001",
    "replays/drift/sc-y38-r0001/.factory",
    "replays/drift/sc-y38-r0001/.factory/reports",
    REPLAY_REPORTS,
    f"{REPLAY_REPORTS}/{REPORT}",
    "events",
    "events/predictions",
    "events/predictions/1-2.jsonl",
    "runtime",
    "runtime/profile.json",
)


def ordinary_files(paths: FactoryPaths) -> None:
    """Every place the build looks at, holding what a project may hold: plain files, and Finder's file beside
    the drift replays and the reports."""
    for relative in (*PIPES, f"{BATCH_OUTPUTS}/failed_rows.json"):
        file = paths.factory / relative
        file.parent.mkdir(parents=True, exist_ok=True)
        if not file.exists():
            file.write_text("{}", encoding="utf-8")
    for directory in ("replays/drift", "reports/drift", "reports/batch"):
        (paths.factory / directory / ".DS_Store").write_bytes(b"\x00\x01")


def status_of(client: TestClient, route: str, pipe: Path | None = None) -> tuple[int, Any]:
    """The answer of `route`; a request that does not end is a failure, and the reader it left blocked on `pipe`
    is given an end of file so that the test process is not held."""
    got: list[tuple[int, Any]] = []

    def ask() -> None:
        answer = client.get(route)
        got.append((answer.status_code, answer.json()))

    asking = threading.Thread(target=ask, daemon=True)
    asking.start()
    asking.join(30)
    if asking.is_alive():
        for _ in range(20):
            if pipe is not None:
                with contextlib.suppress(OSError):  # (no reader is waiting)
                    os.close(os.open(pipe, os.O_WRONLY | os.O_NONBLOCK))
            asking.join(1)
        pytest.fail(f"{route} did not answer: something opened {pipe}")
    return got[0]


def builds_of(client: TestClient) -> int:
    state: Any = client.app
    return int(state.state.read_models.dashboard.builds)


def dashboard_routes(world: World) -> list[str]:
    return [r.replace("{release}", world.project.release_id) for r in DASHBOARD_ROUTES]


@pytest.mark.timeout(120)
def test_plain_files_where_the_dashboard_looks_leave_its_screens_as_before(
    world: World, tmp_path: Path
) -> None:
    paths = copy_of(world, tmp_path)
    for client in serve(paths):
        for route in dashboard_routes(world):
            assert status_of(client, route)[0] == 200, route
    assert not dashboard_files_refused(paths)
    ordinary_files(paths)
    assert not dashboard_files_refused(paths)
    for client in serve(paths):
        for route in dashboard_routes(world):
            assert status_of(client, route)[0] == 200, route
        assert builds_of(client) > 0


def test_a_project_without_the_directories_is_not_refused(tmp_path: Path) -> None:
    paths = FactoryPaths(tmp_path)
    assert not dashboard_files_refused(paths)
    paths.ensure()
    assert not dashboard_files_refused(paths)


@pytest.mark.timeout(180, method="thread")
@pytest.mark.parametrize("relative", PIPES)
def test_a_pipe_where_the_dashboard_reads_makes_its_screens_unavailable_and_stops_none(
    world: World, tmp_path: Path, relative: str
) -> None:
    paths = copy_of(world, tmp_path)
    pipe = paths.factory / relative
    pipe.parent.mkdir(parents=True, exist_ok=True)
    pipe.unlink(missing_ok=True)
    os.mkfifo(pipe)
    digest, permit = world.project.candidates[0], next(iter(world.project.permits.values()))
    for client in serve(paths):
        for route in dashboard_routes(world):
            status, body = status_of(client, route, pipe)
            assert (status, body.get("error")) == (503, "dashboard_unavailable"), route
        # a page that only names release records says it cannot read them, and the other screens are read
        for route in (f"/api/candidates/{digest}", f"/api/permits/{permit}"):
            status, body = status_of(client, route, pipe)
            assert (status, body["releases"]) == (200, None), route
        for route in ("/api/development", "/api/quick", "/api/evaluations", "/api/activity"):
            assert status_of(client, route, pipe)[0] == 200, route
        assert builds_of(client) == 0, "no build was made, so nothing was opened"
        # the refusal is not remembered: the next request after the pipe is gone is answered
        pipe.unlink()
        assert status_of(client, "/api/drift")[0] == 200


@pytest.mark.timeout(180)
@pytest.mark.parametrize("relative", LINKED)
def test_a_link_on_the_way_to_what_the_dashboard_reads_is_not_followed(
    world: World, tmp_path: Path, relative: str
) -> None:
    paths = copy_of(world, tmp_path)
    ordinary_files(paths)
    link = paths.factory / relative
    for client in serve(paths):
        assert status_of(client, "/api/drift")[0] == 200
    moved = tmp_path / "elsewhere"
    link.rename(moved)
    link.symlink_to(moved, target_is_directory=moved.is_dir())
    for client in serve(paths):
        for route in dashboard_routes(world):
            status, body = status_of(client, route)
            assert (status, body.get("error")) == (503, "dashboard_unavailable"), route
        assert builds_of(client) == 0, "no build was made, so the link was not followed"


# ----------------------------------------------------------------------------- links and pipes (the contracts)

# the contracts the dashboard's build reads: of every case, its label rule and its primary metric
DASHBOARD_CONTRACTS = (
    "cases/anomaly_demo/data.yaml",
    "cases/anomaly_demo/evaluation.yaml",
    "cases/nlp_demo/data.yaml",  # of a case the fixture has no prediction of
)


def own_contracts(world: World, tmp_path: Path) -> FactoryPaths:
    """A copy of the project whose contracts are its own plain files (nothing leads out of the copy)."""
    paths = copy_of(world, tmp_path)
    contracts = paths.root / "contracts"
    assert not [p for p in (contracts, *contracts.rglob("*")) if p.is_symlink()]
    return paths


def aside(path: Path, to: Path) -> bool:
    """Move what is at `path` out of the way (to `to`); False when nothing is there."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        return False
    path.rename(to)
    return True


def as_kind(target: Path, kind: str, tmp_path: Path) -> Path:
    """Put a `kind` of thing at `target`; the pipe that a reader of it would block on."""
    if kind == "a pipe":
        os.mkfifo(target)
        return target
    if kind == "a link to a pipe":
        pipe = tmp_path / "pipe"
        os.mkfifo(pipe)
        target.symlink_to(pipe)
        return pipe
    if kind == "a link to nothing":
        target.symlink_to(tmp_path / "nowhere")
        return target
    assert kind == "a directory"
    target.mkdir()
    return target


@pytest.mark.timeout(180, method="thread")
@pytest.mark.parametrize(
    ("relative", "kind"),
    [
        *[(r, k) for r in DASHBOARD_CONTRACTS for k in ("a pipe", "a link to a pipe", "a directory")],
        # (a directory is what belongs at a case's place: a pipe stands there instead)
        ("cases/anomaly_demo", "a pipe"),
    ],
)
def test_a_contract_the_dashboard_reads_that_is_not_a_plain_file_makes_its_screens_unavailable(
    world: World, tmp_path: Path, relative: str, kind: str
) -> None:
    paths = own_contracts(world, tmp_path)
    target = paths.root / "contracts" / relative
    was_there = aside(target, tmp_path / "aside")
    pipe = as_kind(target, kind, tmp_path)
    for client in serve(paths):
        for route in dashboard_routes(world):
            status, body = status_of(client, route, pipe)
            assert (status, body.get("error")) == (503, "dashboard_unavailable"), route
        for route in ("/api/kill-switch", "/api/development", "/api/quick", "/api/pipelines"):
            assert status_of(client, route, pipe)[0] == 200, route
        assert builds_of(client) == 0, "no build was made, so nothing was opened"
        target.rmdir() if target.is_dir() and not target.is_symlink() else target.unlink()
        if was_there:
            (tmp_path / "aside").rename(target)
        assert status_of(client, "/api/drift")[0] == 200


def test_the_contracts_of_this_checkout_are_not_refused() -> None:
    root = find_project_root()
    found = [p for case in CASES for p in (root / "contracts" / "cases" / case).glob("*.yaml")]
    assert len(found) >= 2 * len(CASES)
    assert [p for p in found if contract_refused(root, p)] == []


@pytest.mark.timeout(120)
@pytest.mark.parametrize(
    "relative", ["", "cases", "cases/anomaly_demo", "cases/anomaly_demo/data.yaml", "to nothing"]
)
def test_contracts_reached_through_a_link_to_plain_files_are_read_as_before(
    world: World, tmp_path: Path, relative: str
) -> None:
    paths = own_contracts(world, tmp_path)
    contracts = paths.root / "contracts"
    if relative == "to nothing":  # a link that leads nowhere blocks nobody: the readers say they cannot read
        (contracts / "cases" / "nlp_demo").mkdir(parents=True, exist_ok=True)
        (contracts / "cases" / "nlp_demo" / "data.yaml").symlink_to(tmp_path / "nowhere.yaml")
    else:
        link = contracts / relative if relative else contracts
        moved = tmp_path / "moved"
        link.rename(moved)
        link.symlink_to(moved, target_is_directory=moved.is_dir())
    assert not dashboard_files_refused(paths)
    for client in serve(paths):
        for route in dashboard_routes(world):
            assert status_of(client, route)[0] == 200, route
        listed = status_of(client, "/api/cases/anomaly_demo")[1]["item"]["contracts"]
        assert listed and [c["name"] for c in listed if c["digest"]["state"] != "measured"] == []


@pytest.mark.timeout(180, method="thread")
@pytest.mark.parametrize("kind", ["a pipe", "a link to a pipe", "a directory", "a link to nothing"])
@pytest.mark.parametrize("name", ["autonomy", "experiment", "experiment.v2"])
def test_another_contract_that_is_not_a_plain_file_is_listed_as_unreadable_and_stops_no_screen(
    world: World, tmp_path: Path, name: str, kind: str
) -> None:
    paths = own_contracts(world, tmp_path)
    target = paths.root / "contracts" / "cases" / "anomaly_demo" / f"{name}.yaml"
    for client in serve(paths):
        before = {c["name"]: c for c in status_of(client, "/api/cases/anomaly_demo")[1]["item"]["contracts"]}
    aside(target, tmp_path / "aside")
    pipe = as_kind(target, kind, tmp_path)
    for client in serve(paths):
        status, body = status_of(client, "/api/cases/anomaly_demo", pipe)
        assert status == 200
        listed = {c["name"]: c for c in body["item"]["contracts"]}
        assert set(listed) == set(before) | {name}, "listed, never left out"
        for key in ("version", "digest"):
            assert (listed[name][key]["state"], listed[name][key]["value"]) == ("refused", None)
        others = {n: c["digest"]["value"] for n, c in listed.items() if n != name}
        assert others == {n: c["digest"]["value"] for n, c in before.items() if n != name}
        if name == "experiment.v2" or (name == "experiment" and "experiment.v2" not in before):
            # the models are not taken from an older contract in its place
            baseline = body["item"]["baseline_model"]
            assert (baseline["state"], baseline["value"]) == ("refused", None)
        assert status_of(client, "/api/cases", pipe)[0] == 200
        assert status_of(client, "/api/kill-switch", pipe)[0] == 200


# ----------------------------------------------------------------------------- links and pipes (runtime records)


@pytest.mark.timeout(180, method="thread")
@pytest.mark.parametrize(
    "kind", ["a pipe", "a link to a pipe", "a link to a file", "a directory", "below a link"]
)
def test_a_route_document_that_is_not_a_plain_file_is_unreadable_not_absent(
    world: World, tmp_path: Path, kind: str
) -> None:
    paths = copy_of(world, tmp_path)
    routes = paths.runtime / "routes"
    record = routes / "anomaly_demo.json"

    def anomaly(body: dict[str, Any]) -> list[dict[str, Any]]:
        return [r for r in body["routes"] if r["dimensions"].get("case") == "anomaly_demo"]

    publish_route(
        paths,
        case="anomaly_demo",
        generation=7,
        release_id=world.project.release_id,
        candidate=world.project.release_candidate,
        upstream="http://127.0.0.1:9",
        expected_generation=None,
    )
    for client in serve(paths):
        [row] = anomaly(status_of(client, "/api/releases")[1])
        generation = row["values"][0]
        assert (generation["state"], generation["value"]) == ("measured", 7), "the published route is read"
    assert aside(record, tmp_path / "route.json")
    if kind == "a link to a file":  # (the file it leads to is the published route itself)
        record.symlink_to(tmp_path / "route.json")
        pipe = record
    elif kind == "below a link":
        routes.rename(tmp_path / "routes")
        routes.symlink_to(tmp_path / "routes", target_is_directory=True)
        os.mkfifo(record)
        pipe = record
    else:
        pipe = as_kind(record, kind, tmp_path)
    for client in serve(paths):
        status, body = status_of(client, "/api/releases", pipe)
        assert status == 200
        [row] = anomaly(body)
        [value] = row["values"]
        assert (value["metric"], value["state"], value["value"]) == ("route_generation", "refused", None)
        for route in (
            "/api/cases/anomaly_demo",
            f"/api/releases/{world.project.release_id}",
            "/api/kill-switch",
        ):
            assert status_of(client, route, pipe)[0] == 200, route
        [row] = anomaly(status_of(client, "/api/cases/anomaly_demo", pipe)[1])
        assert row["values"][0]["state"] == "refused"


@pytest.mark.timeout(180, method="thread")
@pytest.mark.parametrize(
    "kind", ["a pipe", "a link to a pipe", "a link to a file", "a directory", "below a link"]
)
def test_a_server_record_that_is_not_a_plain_file_leaves_the_server_unreadable_not_stopped(
    world: World, tmp_path: Path, kind: str
) -> None:
    paths = copy_of(world, tmp_path)
    directory = paths.factory / "temporal"
    record = directory / "server.json"
    for client in serve(paths):
        assert status_of(client, "/api/pipelines")[1]["temporal"]["server"] == "stopped"
    directory.mkdir(parents=True, exist_ok=True)
    record.unlink(missing_ok=True)
    if kind == "a link to a file":
        (tmp_path / "server.json").write_text("{}", "utf-8")
        record.symlink_to(tmp_path / "server.json")
        pipe = record
    elif kind == "below a link":
        directory.rename(tmp_path / "temporal")
        directory.symlink_to(tmp_path / "temporal", target_is_directory=True)
        os.mkfifo(record)
        pipe = record
    else:
        pipe = as_kind(record, kind, tmp_path)
    for client in serve(paths):
        status, body = status_of(client, "/api/pipelines", pipe)
        assert status == 200
        assert (body["temporal"]["server"], body["temporal"]["ui_url"]) == ("unreadable", None)
        assert body["items"], "the workflows of the ledger are listed as before"
        for route in ("/api/cases/anomaly_demo", "/api/kill-switch"):
            assert status_of(client, route, pipe)[0] == 200, route


@pytest.mark.timeout(120)
@pytest.mark.parametrize("kind", ["a link", "a link to nothing", "a pipe", "a directory"])
def test_a_runner_record_that_is_not_a_plain_file_is_unreadable_not_absent(
    world: World, tmp_path: Path, kind: str
) -> None:
    paths = copy_of(world, tmp_path)
    record = paths.work / "anomaly_demo" / "pipeline-run.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.unlink(missing_ok=True)
    for client in serve(paths):
        listed = client.get("/api/pipelines").json()["last_runs"]
        assert "anomaly_demo" not in [r["case"] for r in listed], "a record that is not there is not listed"
        if kind == "a link":
            target = tmp_path / "record.json"
            target.write_text(json.dumps({"state": "succeeded", "exit_code": 0}), "utf-8")
            record.symlink_to(target)
        elif kind == "a link to nothing":
            record.symlink_to(tmp_path / "nowhere.json")
        elif kind == "a pipe":
            os.mkfifo(record)
        else:
            record.mkdir()
        status, body = status_of(client, "/api/pipelines", record)
        assert status == 200
        [item] = [r for r in body["last_runs"] if r["case"] == "anomaly_demo"]
        assert (item["integrity"], item["status"]) == ("unreadable", None)
        assert [item[k]["value"] for k in ("exit_code", "training_runs", "wall_seconds")] == [None] * 3
        # the sources do not call a record that is there "looked for and not found"
        [source] = [s for s in body["sources"] if s["id"] in item["source_ids"]]
        assert source["present"] is True


@pytest.mark.timeout(120)
def test_a_runner_record_below_a_linked_directory_is_unreadable_not_absent(
    world: World, tmp_path: Path
) -> None:
    paths = copy_of(world, tmp_path)
    record = paths.work / "anomaly_demo" / "pipeline-run.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps({"state": "succeeded", "exit_code": 0, "training_runs": 1}), "utf-8")

    def shown(client: TestClient) -> dict[str, Any]:
        [item] = [r for r in client.get("/api/pipelines").json()["last_runs"] if r["case"] == "anomaly_demo"]
        return dict(item)

    for client in serve(paths):
        assert (shown(client)["integrity"], shown(client)["exit_code"]["value"]) == ("ok", 0)
        elsewhere = tmp_path / "work-elsewhere"
        paths.work.rename(elsewhere)
        paths.work.symlink_to(elsewhere, target_is_directory=True)
        item = shown(client)
        assert item["integrity"] == "unreadable" and item["exit_code"]["value"] is None
        assert item["status"] is None
