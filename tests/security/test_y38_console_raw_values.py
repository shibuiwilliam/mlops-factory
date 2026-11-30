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

import json
import os
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from mlops_factory.console import e2echeck as e2e
from mlops_factory.console import e2efixture
from mlops_factory.console.app import create_app
from mlops_factory.console.readmodels.ledger import ledger_refused
from mlops_factory.contracts.base import CASES
from mlops_factory.paths import FactoryPaths
from mlops_factory.testing.kits.approval import shared_template

PORT = 8381
BASE = f"http://127.0.0.1:{PORT}"
QUERIES: tuple[dict[str, str], ...] = (
    {},
    {"limit": "100"},
    {"limit": "1", "offset": "1"},
    {"project": "anomaly"},
    {"project": "anomaly", "model": "iforest"},
    {"project": "<script>window.__xss_request=1</script>"},
)
NOWHERE = ("sha256:" + "0" * 64, "%3Cscript%3E", "a" * 300)


@dataclass
class World:
    project: e2e.FixtureProject
    data: e2efixture.M12Data
    console: e2e.ConsoleProcess
    answers: list[tuple[str, int, str]]  # (request, status, body and headers)
    found: dict[str, set[int]]  # route of the OpenAPI document -> the statuses it answered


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
            "pipeline-anomaly-0000000007-0000000007-000000007",
            "pipeline-anomaly-0000000008-0000000008-000000008",
        ),
        "/api/experiments/{request}": ("req-y07-forecast", e2efixture.LOOP_REQUEST),
        "/api/jobs/{job}": (*jobs, data.async_job, "bj-" + e2efixture.BATCH_KEY[3:19]),
        "/api/quick/{run}": (project.quick_run, data.quick_failed, data.quick_hostile),
        "/api/tracking/experiments/{experiment}": ("1", "2", "3", "4"),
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
        found: dict[str, set[int]] = {}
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
                        found.setdefault(route, set()).add(answer.status_code)
        yield World(project, data, console, answers, found)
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
    """The scan reads answers with content: every route answered 200 for something, and no request failed the
    server."""
    assert [(a, s) for a, s, _ in world.answers if s >= 500] == []
    assert [route for route, statuses in world.found.items() if 200 not in statuses] == []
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
        assert any(route.startswith(prefix) for route in world.found), prefix
    everything = "".join(body for _, _, body in world.answers)
    # what was planted is there as a record: shown as a marker or by its id, never as itself
    for shown in (world.data.quick_hostile, world.data.inconclusive_report, world.data.loop, "text-sha256:"):
        assert shown in everything, shown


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


@pytest.mark.timeout(120)
def test_a_runner_record_below_a_linked_directory_is_unreadable_not_absent(
    world: World, tmp_path: Path
) -> None:
    paths = copy_of(world, tmp_path)
    record = paths.work / "anomaly" / "pipeline-run.json"
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps({"state": "succeeded", "exit_code": 0, "training_runs": 1}), "utf-8")

    def shown(client: TestClient) -> dict[str, Any]:
        [item] = [r for r in client.get("/api/pipelines").json()["last_runs"] if r["case"] == "anomaly"]
        return dict(item)

    for client in serve(paths):
        assert (shown(client)["integrity"], shown(client)["exit_code"]["value"]) == ("ok", 0)
        elsewhere = tmp_path / "work-elsewhere"
        paths.work.rename(elsewhere)
        paths.work.symlink_to(elsewhere, target_is_directory=True)
        item = shown(client)
        assert item["integrity"] == "unreadable" and item["exit_code"]["value"] is None
        assert item["status"] is None
