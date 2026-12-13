"""Y17-S1 / Y17-S2 (integration): the charts on the screens, on the answers of the REAL backend.

The project is the one `factory console-e2e` builds (`console.e2echeck.build_fixture_project`: releases and permits,
prediction records, jobs, a budget, pipeline workflows, a parameter search, and CANARY strings planted where raw data
could live), with a published route for two cases (one on the Blue and Green ports with a retained release, one on a
port that is neither), asynchronous inference jobs and an improvement request with a budget. It is served by the real
console (`create_app`).

The answer of every read route the screens use is RECORDED under every selection (none, each Project, each Model of each
Project), and so is the detail answer of every id any answer names. The Vitest file
`src/charts/placed/placement.test.tsx` is then run on that recording: it opens every screen that has a chart (and
each list screen under each Project and under the first Model of each), and checks, in the browser's DOM:

* S1: the charts of the placement table are on their screens, each one switches to its table, each title has one chip;
* S2: the values of each chart are the API answer's and the table of the same screen's (no second aggregation).

This file then checks S2 AGAIN, without the TypeScript: it takes the cells of every chart's table that the run wrote and
compares each with the recorded answer, with its own reading of the console's rounding. A value that the API did not
measure is a gap in the chart (never a number), and a value that it measured is a number (never a gap). The run is not
vacuous: it compared many values, saw every chart of the table, and a recording that lacks an answer makes it fail.

These tests need Node, npm and `console/node_modules` (`make console-setup`); without them they FAIL with that message
(never skip).
"""

# ruff: noqa: E501  (the docstrings and the messages are long sentences)
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Iterator
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.console import e2echeck as e2e
from mlops_factory.console.app import create_app
from mlops_factory.console.readmodels.dashboard import ReadModels
from mlops_factory.console.readmodels.scope import ROUTE_CLASSES
from mlops_factory.console.readmodels.vocab import CASE_MODELS
from mlops_factory.console.webcheck import offline_env

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
PORT = 8317
BASE = f"http://127.0.0.1:{PORT}"
PAGE = {"limit": 50, "offset": 0}
NO_SELECTION_SENT = {"/api/kill-switch", "/api/me", "/api/csrf", "/api/health"}
REQUEST = "req-y17-forecast"
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
IDS: dict[str, re.Pattern[str]] = {
    "/api/candidates/": DIGEST,
    "/api/releases/": re.compile(r"rel-[0-9a-f]{64}"),
    "/api/permits/": re.compile(r"permit-[0-9a-f]{16}"),
    "/api/pipelines/": re.compile(r"pipeline-(?:" + "|".join(CASES) + r")-[0-9]{10}-[0-9]{10}-[0-9]{9}"),
    "/api/jobs/": re.compile(r"job-[0-9a-f]{16}|ij-[0-9]{10}-[0-9]{10}-[0-9]{9}|bj-[0-9a-f]{16}"),
    "/api/devmetrics/": DIGEST,  # (Y33) the candidate screen reads its recorded dev metrics
    # (Y34) one experiment loop, by its id
    "/api/development/": re.compile(r"exploop-[a-z0-9]+(?:-[a-z0-9]+){0,7}-[0-9]{1,4}"),
}
LOOP = re.compile(r"exploop-([a-z0-9]+(?:-[a-z0-9]+){0,7})-[0-9]{1,4}")
MARKERS = {
    "budget-meter",
    "job-states",
    "cases-candidates",
    "case-stages",
    "candidate-lineage",
    "route-diagrams",
    "release-timeline",
    "stage-flow",
    "trial-trend",
    "loops-timeline",
    "drift-evidence",
    "loop-counters",
    "loop-trials",  # (Y34)
    "async-status",
    "inference-latency",
    "inference-group-latency",  # (Y36) the successful responses of each breakdown of the Inference screen
}


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y17 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def offline() -> dict[str, str]:
    env: dict[str, str] = dict(offline_env(os.environ, sys.executable))
    env["npm_config_registry"] = "http://127.0.0.1:9/"
    env["HTTP_PROXY"] = env["HTTPS_PROXY"] = "http://127.0.0.1:9"
    for name in (
        "Y04_LIVE_FIXTURES",
        "Y09_LIVE_FIXTURES",
        "Y22_LIVE_FIXTURES",
        "Y15_LIVE_FIXTURES",
        "Y18_LIVE_FIXTURES",
    ):
        env.pop(name, None)
    return env


# ----------------------------------------------------------------------------- the project


def extend(project: e2e.FixtureProject) -> dict[str, str]:
    """A route for two cases, asynchronous jobs (so the status counts say something) and a request with a budget."""
    from mlops_factory.control.budget import Budget
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.runtime.router import RetainedRelease, publish_route
    from mlops_factory.serving.jobs import JobLimits, JobStore

    paths = project.paths
    made: dict[str, str] = {}
    other = "rel-" + "7" * 64
    publish_route(
        paths,
        case="anomaly_demo",
        generation=2,
        release_id=project.release_id,
        candidate=project.release_candidate,
        upstream="http://127.0.0.1:8101",
        expected_generation=None,
        retained=[
            RetainedRelease(
                release_id=other, candidate=project.candidates[1], upstream="http://127.0.0.1:8102"
            )
        ],
    )
    publish_route(
        paths,
        case="fraud_demo",
        generation=5,
        release_id="rel-" + "8" * 64,
        candidate=project.candidates[1],
        upstream="http://127.0.0.1:9999",
        expected_generation=None,
    )
    # two releases on the Blue port (the document records no slot), and a route document that cannot be read
    publish_route(
        paths,
        case="nlp_demo",
        generation=3,
        release_id="rel-" + "9" * 64,
        candidate=project.candidates[1],
        upstream="http://127.0.0.1:8101",
        expected_generation=None,
        retained=[
            RetainedRelease(
                release_id="rel-" + "6" * 64,
                candidate=project.candidates[1],
                upstream="http://127.0.0.1:8101",
            )
        ],
    )
    corrupt = paths.root / ".factory" / "runtime" / "routes" / "vision_demo.json"
    corrupt.parent.mkdir(parents=True, exist_ok=True)
    corrupt.write_text("{ this is not a route document", encoding="utf-8")
    store = JobStore.open(paths, limits=JobLimits(max_active_jobs=20, max_active_per_owner=20))
    done = store.create(owner="alice", case="anomaly_demo", records=[{"n": 1}], client_key="y17-done")
    store.claim_run(done.record.job_id)
    store.finish_success(
        done.record.job_id,
        b'{"predictions": []}',
        release_id=project.release_id,
        candidate=project.release_candidate,
        model_version=1,
    )
    failed = store.create(owner="alice", case="anomaly_demo", records=[{"n": 1}], client_key="y17-failed")
    store.claim_run(failed.record.job_id)
    store.finish_failure(failed.record.job_id, "upstream_unavailable", 503)
    made["async_done"], made["async_failed"] = done.record.job_id, failed.record.job_id
    with Ledger(paths.control_db) as led:
        led.create_request(REQUEST, "forecast_demo", actor="y17")
        budget = Budget(led)
        scope = f"request:{REQUEST}"
        budget.set_limits(scope, {"trials": 10.0}, source="y17")
        res = budget.reserve([scope], {"trials": 2.0}, key="y17-trial", actor="y17")
        budget.settle(res.reservation_id, {"trials": 2.0}, actor="y17")
        # a request whose limit is spent by HOLDS: 3 settled and 7 reserved (not settled) of 10. The ledger's admission check
        # counts both (limit - committed - held), so the next reservation is refused although only 30% is committed.
        led.create_request("req-y17-full", "forecast_demo", actor="y17")
        full = "request:req-y17-full"
        budget.set_limits(full, {"trials": 10.0}, source="y17")
        settled = budget.reserve([full], {"trials": 3.0}, key="y17-full-1", actor="y17")
        budget.settle(settled.reservation_id, {"trials": 3.0}, actor="y17")
        budget.reserve([full], {"trials": 7.0}, key="y17-full-2", actor="y17")
    return made


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Iterator[e2e.FixtureProject]:
    from mlops_factory.testing.kits.approval import shared_template

    built = e2e.build_fixture_project(
        tmp_path_factory.mktemp("y17-world"), template=shared_template(tmp_path_factory), kill_switch=False
    )
    try:
        yield built
    finally:
        built.close()


@pytest.fixture(scope="module")
def made(project: e2e.FixtureProject) -> dict[str, str]:
    return extend(project)


@pytest.fixture(scope="module")
def client(project: e2e.FixtureProject, made: dict[str, str]) -> Iterator[TestClient]:
    assert made
    app = create_app(project.root, port=PORT, default_static=False)
    app.state.read_models = ReadModels(project.paths, ttl_s=1e9)
    try:
        with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
            yield c
    finally:
        app.state.console.close()


# ----------------------------------------------------------------------------- the recording


def frontend_list_paths() -> list[str]:
    text = (CONSOLE / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    paths = sorted(
        set(re.findall(r"(?:\bget(?:At)?\(|\bsend\(\s*\"get\",)\s*\"(/api/[a-z0-9/{}\-]+)\"", text))
    )
    assert len(paths) >= 20, paths
    return [p for p in paths if ROUTE_CLASSES[p] not in ("by_id", "not_data") or p in NO_SELECTION_SENT]


def takes_page(client: TestClient, path: str) -> bool:
    op = client.app.openapi()["paths"][path]["get"]  # type: ignore[attr-defined]
    return any(p["name"] == "limit" for p in op.get("parameters", []))


def key_of(path: str, project: str | None, model: str | None) -> str:
    return f"GET {path}|{project or ''}|{model or ''}"


def selections() -> list[dict[str, str | None]]:
    out: list[dict[str, str | None]] = [{"project": None, "model": None}]
    out += [{"project": case, "model": None} for case in CASES]
    out += [{"project": case, "model": model} for case, models in CASE_MODELS.items() for model in models]
    return out


def record(client: TestClient) -> dict[str, Any]:
    answers: dict[str, Any] = {}
    for path in frontend_list_paths():
        if path == "/api/csrf":
            continue
        for sel in selections():
            if path in NO_SELECTION_SENT and (sel["project"] or sel["model"]):
                continue
            params: dict[str, Any] = dict(PAGE) if takes_page(client, path) else {}
            if path not in NO_SELECTION_SENT:
                params.update({k: v for k, v in sel.items() if v is not None})
            answer = client.get(path, params=params)
            assert answer.status_code == 200, (path, sel, answer.status_code, answer.text[:200])
            answers[key_of(path, sel["project"], sel["model"])] = {"status": 200, "body": answer.json()}
    probed: set[str] = set()

    def probe(route: str) -> None:
        if route in probed:
            return
        probed.add(route)
        answer = client.get(route)
        answers[key_of(route, None, None)] = {
            "status": answer.status_code,
            "body": answer.json() if answer.content else None,
        }

    for case in CASES:
        probe(f"/api/cases/{case}")
    while True:
        before = len(probed)
        text = json.dumps([a["body"] for a in answers.values() if a["status"] == 200])
        for prefix, rx in IDS.items():
            for found in sorted(set(rx.findall(text))):
                probe(prefix + found)
        for request in sorted(set(LOOP.findall(text))):
            probe(f"/api/experiments/{request}")
        if len(probed) == before:
            break
    return {"selections": selections(), "answers": answers}


@pytest.fixture(scope="module")
def recording(client: TestClient) -> dict[str, Any]:
    return record(client)


def run_placement(recording: dict[str, Any], tmp: Path) -> tuple[dict[str, Any], dict[str, Any] | None]:
    tmp.mkdir(parents=True, exist_ok=True)
    fixtures, out, report_out = tmp / "recorded.json", tmp / "placement.json", tmp / "report.json"
    fixtures.write_text(json.dumps(recording), encoding="utf-8")
    env = offline()
    env["Y17_LIVE_FIXTURES"] = str(fixtures)
    env["Y17_OUT"] = str(out)
    run = subprocess.run(
        [
            "npx",
            "--no-install",
            "vitest",
            "run",
            "--reporter=json",
            f"--outputFile={report_out}",
            "src/charts/placed/placement.test.tsx",
        ],
        cwd=CONSOLE,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert report_out.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-800:]}"
    report = json.loads(report_out.read_text(encoding="utf-8"))
    report["exit_code"] = run.returncode
    report["tests"] = [t for s in report["testResults"] for t in s["assertionResults"]]
    return report, json.loads(out.read_text(encoding="utf-8")) if out.is_file() else None


@pytest.fixture(scope="module")
def placed(
    recording: dict[str, Any], tmp_path_factory: pytest.TempPathFactory
) -> tuple[dict[str, Any], dict[str, Any]]:
    require_toolchain()
    report, out = run_placement(recording, tmp_path_factory.mktemp("y17-placed"))
    assert out is not None, "the run wrote no summary of what it checked"
    return report, out


# ----------------------------------------------------------------------------- S1


def test_every_screen_with_a_chart_was_opened_under_every_project_and_each_chart_was_checked(
    placed: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    report, out = placed
    failed = [
        (t["fullName"], (t["failureMessages"] or [""])[0][:900])
        for t in report["tests"]
        if t["status"] != "passed"
    ]
    assert failed == [], failed
    assert report["exit_code"] == 0
    assert not [t for t in report["tests"] if t["status"] in ("skipped", "pending", "todo")], "a skipped test"
    assert out["mode"] == "recorded"
    names = [t["fullName"] for t in report["tests"]]
    for title in (
        "the run was not vacuous: every placed chart was seen on its screen and many values were compared",
        "the placed screens are exactly the screens that draw a chart (no other screen draws one)",
        "the checker is not blind",
    ):
        assert any(title in n for n in names), title
    pages = out["pages"]
    assert [p for p in pages if p["problems"]] == []
    urls = {p["url"] for p in pages}
    for case in CASES:
        for screen in ("/cases", "/release", "/ledger"):
            assert f"{screen}?project={case}" in urls, (screen, case)
    # the markers of the table were seen on the screens the table says
    seen = {m for p in pages for m in p["markers"] if p["charts"] > 0}
    assert seen == MARKERS, seen ^ MARKERS
    # a screen that names a Model is opened under a Model of its Project too
    assert any(re.search(r"\?project=[a-z]+_demo&model=[a-z0-9-]+$", u) for u in urls)
    assert sum(p["checked"] for p in pages) > 300
    assert sum(p["charts"] for p in pages) > 150


def test_the_charts_of_a_real_route_place_the_slots_by_the_default_ports(
    placed: tuple[dict[str, Any], dict[str, Any]],
) -> None:
    _report, out = placed
    release = [p for p in out["pages"] if p["url"] == "/release"]
    assert release and release[0]["problems"] == []
    cells = [c for c in release[0]["cells"] if c["marker"] == "route-diagrams"]
    # only the anomaly route (Blue current, Green retained) has a diagram with a generation: fraud is on another port
    owners = {c["owner"]: c["text"] for c in cells if c["key"] == "route-generation"}
    # (nlp has two releases on the Blue port: the current one is placed, the other is not; fraud's port is neither)
    assert owners == {"anomaly_demo": "2", "nlp_demo": "3"}


def test_a_recording_that_lacks_an_answer_makes_the_run_fail(
    recording: dict[str, Any], tmp_path: Path, placed: tuple[dict[str, Any], dict[str, Any]]
) -> None:
    require_toolchain()
    assert placed
    short = json.loads(json.dumps(recording))
    del short["answers"][key_of("/api/ledger/budget", None, None)]
    report, _out = run_placement(short, tmp_path / "short")
    assert report["exit_code"] != 0
    assert any(t["status"] == "failed" for t in report["tests"])


# ----------------------------------------------------------------------------- S2, again, in Python


def display(value: float) -> str:
    """The console's rounding as the design says it (ADR-0073 decision 4), read from its spec, not from its code: a value
    with four or more fraction digits is rounded half away from zero to three, trailing zeros are dropped, and a value that
    would show as 0 is `<0.001`; anything else is as written."""
    d = Decimal(repr(float(value))) if isinstance(value, float) else Decimal(value)
    exponent = int(d.as_tuple().exponent)  # type: ignore[arg-type]
    if -exponent <= 3:
        text = format(d.normalize(), "f")
        return "0" if text in ("-0", "0") else text
    q = d.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
    if q == 0:
        return "<0.001" if d > 0 else ">-0.001"
    return format(q.normalize(), "f")


def selection_of(url: str) -> tuple[str | None, str | None]:
    query = parse_qs(urlsplit(url).query)
    return (query.get("project", [None])[0], query.get("model", [None])[0])


def measure_text(m: dict[str, Any] | None) -> tuple[str, str | None]:
    """What a chart must show for a measure: a number's text, or a gap (never a number for a missing value)."""
    if m is None:
        return ("gap", None)
    if m["state"] == "measured" and isinstance(m["value"], (int, float)) and not isinstance(m["value"], bool):
        return ("value", display(m["value"]))
    return ("gap", None)


def values(row: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {v["metric"]: v for v in row["values"]}


STATES = ("waiting", "running", "succeeded", "failed", "lost")
SIGNALS = (
    "verdict",
    "quality_signal",
    "input_signal",
    "prediction_signal",
    "label_prior_signal",
    "concept_signal",
    "operational_signal",
)


VOCAB_SCOPES = ("claude", "kill_switch", "session:claude")


def scope_label(scope: str) -> str:
    """How the console names a budget scope: a word of its vocabulary as is, anything else as the marker of its bytes."""
    return (
        scope
        if scope in VOCAB_SCOPES
        else "text-sha256:" + hashlib.sha256(scope.encode("utf-8")).hexdigest()[:16]
    )


def ledger_usage(db: Path) -> dict[tuple[str, str], dict[str, float]]:
    """(scope as the console names it, dimension) -> limit, committed, held, read from the LEDGER TABLES by the rule of
    `control/budget.py`: a committed reservation counts what its charge settled, a reserved one counts what it holds against the
    limit, a released one counts nothing; `remaining` is `limit - committed - held` (what the admission check compares)."""
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        limits = {
            scope: json.loads(text or "{}")
            for scope, text in conn.execute("SELECT scope, limits_json FROM budgets")
        }
        out: dict[tuple[str, str], dict[str, float]] = {}
        for scope, dims in limits.items():
            for dim, limit in dims.items():
                out[(scope_label(scope), dim)] = {"limit": float(limit), "committed": 0.0, "held": 0.0}
        rows = conn.execute(
            "SELECT s.scope, r.state, r.amounts_json, c.amounts_json FROM reservations r"
            " JOIN reservation_scopes s ON s.reservation_id = r.reservation_id"
            " LEFT JOIN charges c ON c.reservation_id = r.reservation_id"
        ).fetchall()
    finally:
        conn.close()
    for scope, state, amounts, actual in rows:
        if state not in ("committed", "reserved"):
            continue
        part = "committed" if state == "committed" else "held"
        for dim, value in json.loads((actual if state == "committed" else amounts) or "{}").items():
            if (scope_label(scope), dim) in out:
                out[(scope_label(scope), dim)][part] += float(value)
    return out


MAX_METERS = 8  # the cap the screens state (a visible note says it)


def expected_cells(
    url: str, answers: dict[str, Any], ledger: dict[tuple[str, str], dict[str, float]]
) -> dict[tuple[str, str | None, str], tuple[str, str | None]]:
    """(marker, owner, key) -> ("value", text) | ("gap", None), from the RECORDED answers only."""
    project, model = selection_of(url)
    path = urlsplit(url).path

    def body(api: str, selected: bool = True) -> Any:
        k = key_of(api, project if selected else None, model if selected else None)
        return answers[k]["body"]

    out: dict[tuple[str, str | None, str], tuple[str, str | None]] = {}
    if path == "/cases":
        for item in body("/api/cases")["items"]:
            out[("cases-candidates", None, item["case"])] = measure_text(item["candidate_count"])
    if path in ("/", "/ledger"):
        metered = [r for r in body("/api/ledger/budget")["items"] if "committed" in values(r)]
        for row in metered[:MAX_METERS]:
            v = values(row)
            # the expected amounts are the LEDGER's (limit, committed, held), not whatever the API row's fields were drawn from
            have = ledger.get((row["dimensions"]["scope"], row["dimensions"]["dimension"]))
            if have is None or v["committed"]["state"] != "measured":
                continue
            out[("budget-meter", None, f"{row['id']}:used")] = ("value", display(have["committed"]))
            out[("budget-meter", None, f"{row['id']}:held")] = ("value", display(have["held"]))
            out[("budget-meter", None, f"{row['id']}:limit")] = ("value", display(have["limit"]))
            if have["limit"] > 0:
                # the share counts what is held as well as what is committed (the ledger's `remaining`)
                out[("budget-meter", None, f"{row['id']}:share")] = (
                    "share",
                    display((have["committed"] + have["held"]) / have["limit"] * 100),
                )
        rows = body("/api/overview")["jobs"] if path == "/" else body("/api/ledger/jobs")["aggregates"]
        for row in rows[:6]:
            v = values(row)
            for state in ("jobs", *STATES):
                out[("job-states", row["id"], state)] = measure_text(v.get(state))
    if path == "/inference":
        for row in (body("/api/inference")["items"] or [])[:6]:
            v = values(row)
            if "inference_latency_p50" in v or "inference_latency_p95" in v:
                for metric in ("inference_latency_p50", "inference_latency_p95"):
                    out[("inference-latency", row["id"], metric)] = measure_text(v.get(metric))
    if path == "/async-jobs":
        for entry in body("/api/async-jobs")["status_counts"] or []:
            out[("async-status", None, entry["status"])] = measure_text(entry["count"])
    if path == "/search":
        for search in body("/api/tuning")["items"] or []:
            if search["integrity"] != "ok":
                continue
            drawn = [
                t
                for t in search["trials"]
                if t["status"] == "complete" and measure_text(t["dev_value"])[0] == "value"
            ]
            if len(drawn) < 2:
                continue  # one point is not a trend: nothing is drawn
            for i, trial in enumerate(search["trials"]):
                shown = measure_text(trial["dev_value"]) if trial["status"] == "complete" else ("gap", None)
                out[("trial-trend", search["loop_id"], f"trial-{i}")] = shown
    if path == "/pipelines":
        for wf in body("/api/pipelines")["items"] or []:
            if wf["integrity"] != "ok":
                continue
            for stage in wf["stages"]:
                out[("stage-flow", wf["workflow_id"], f"{stage['stage']}:seconds")] = measure_text(
                    stage["wall_seconds"]
                )
    detail = re.fullmatch(r"/cases/([a-z]+_demo)", path)
    if detail is not None:
        workflows = body(f"/api/cases/{detail.group(1)}", selected=False)["workflows"]
        newest = (workflows or [None])[0]
        if newest is not None and newest["integrity"] == "ok":
            for stage in newest["stages"]:
                for marker in (
                    "case-stages",
                    "stage-flow",
                ):  # (the placed component nests inside the case's wrapper)
                    out[(marker, newest["workflow_id"], f"{stage['stage']}:seconds")] = measure_text(
                        stage["wall_seconds"]
                    )
    detail = re.fullmatch(r"/pipelines/([^/]+)", path)
    if detail is not None:
        item = body(f"/api/pipelines/{detail.group(1)}", selected=False)["item"]
        if item["integrity"] == "ok":
            for stage in item["stages"]:
                out[("stage-flow", item["workflow_id"], f"{stage['stage']}:seconds")] = measure_text(
                    stage["wall_seconds"]
                )
    detail = re.fullmatch(r"/development/([^/]+)", path)
    if detail is not None:  # (Y34) one loop: its trials, and the trend of its search as the Search screen's
        loop = body(f"/api/development/{detail.group(1)}", selected=False)
        out[("loop-trials", None, loop["loop_id"])] = measure_text(loop["summary"]["trials"])
        search = loop["search"]
        if search is not None:
            drawn = [
                t
                for t in search["trials"]
                if t["status"] == "complete" and measure_text(t["dev_value"])[0] == "value"
            ]
            if len(drawn) >= 2:
                for i, trial in enumerate(search["trials"]):
                    shown = (
                        measure_text(trial["dev_value"]) if trial["status"] == "complete" else ("gap", None)
                    )
                    out[("trial-trend", search["loop_id"], f"trial-{i}")] = shown
    if path == "/development":
        loops = body("/api/development")["items"] or []
        for kind, field in (("experiment", "trials"), ("development", "fixes")):
            for loop in [x for x in loops if x["kind"] == kind][:6]:
                out[("loop-counters", None, loop["loop_id"])] = measure_text(loop[field])
    if path == "/monitoring":
        for row in body("/api/drift")["items"] or []:
            v = values(row)
            if not any(v.get(m, {}).get("state") == "measured" for m in SIGNALS):
                continue
            for metric in SIGNALS:
                n = v.get(metric, {}).get("n")
                if isinstance(n, int):  # a signal with no window size is not a bar (it is listed in a note)
                    out[("drift-evidence", row["id"], metric)] = ("value", display(n))
    if path == "/release":
        for row in body("/api/releases")["routes"]:
            d = row["dimensions"]
            if (
                d.get("role") == "current"
                and d.get("release_id")
                and d.get("upstream") in ("http://127.0.0.1:8101", "http://127.0.0.1:8102")
            ):
                out[("route-diagrams", d["case"], "route-generation")] = measure_text(
                    values(row).get("route_generation")
                )
    return out


def compare(
    out: dict[str, Any], answers: dict[str, Any], ledger: dict[tuple[str, str], dict[str, float]]
) -> tuple[list[str], dict[str, int], int]:
    """The problems found when the cells a run wrote are compared with the recorded answers; how many values were
    compared per chart; how many of them were gaps."""
    problems: list[str] = []
    compared: dict[str, int] = {}
    gaps = 0
    for page in out["pages"]:
        expected = expected_cells(page["url"], answers, ledger)
        by_key = {(c["marker"], c["owner"], c["key"]): c for c in page["cells"]}
        for ident, (kind, text) in expected.items():
            cell = by_key.get(ident)
            if cell is None:
                # a chart of a workflow or a search that this page does not draw (a trend of one point): nothing to compare
                if ident[0] in ("stage-flow", "trial-trend") and not any(
                    c["marker"] == ident[0] and c["owner"] == ident[1] for c in page["cells"]
                ):
                    continue
                problems.append(f"{page['url']}: no cell for {ident}")
                continue
            compared[ident[0]] = compared.get(ident[0], 0) + 1
            if kind == "share":
                shown = float(cell["text"].split(" ")[0].lstrip("<>")) if cell["kind"] == "value" else None
                if shown is None or abs(shown - float(str(text).lstrip("<>"))) > 0.0011:
                    problems.append(
                        f"{page['url']} {ident}: the share is {text}% by the API's numbers, the chart {cell['text']!r}"
                    )
            elif kind == "gap":
                gaps += 1
                if cell["kind"] != "gap":
                    problems.append(
                        f"{page['url']} {ident}: not measured in the API, but the chart shows {cell['text']!r}"
                    )
            elif cell["kind"] != "value" or cell["text"].split(" ")[0] != text:
                problems.append(
                    f"{page['url']} {ident}: the API says {text}, the chart {cell['kind']} {cell['text']!r}"
                )
        # nothing in a chart's table that the API does not have
        charts = {m for (m, _o, _k) in expected}
        for ident, cell in by_key.items():
            if (
                ident[0] in charts
                and ident not in expected
                and ident[0] not in ("stage-flow", "trial-trend", "case-stages")
            ):
                problems.append(
                    f"{page['url']}: a chart cell the API has no value for: {ident} {cell['text']!r}"
                )
    return problems, compared, gaps


def test_the_values_of_every_chart_are_the_recorded_answers_values_and_a_value_never_measured_is_a_gap(
    placed: tuple[dict[str, Any], dict[str, Any]], recording: dict[str, Any], project: e2e.FixtureProject
) -> None:
    _report, out = placed
    problems, compared, gaps = compare(out, recording["answers"], ledger_usage(project.paths.control_db))
    assert problems == [], problems[:12]
    for marker, least in (
        ("budget-meter", 20),
        ("job-states", 30),
        ("cases-candidates", 12),
        ("async-status", 7),
        ("inference-latency", 2),
        ("route-diagrams", 1),
    ):
        assert compared.get(marker, 0) >= least, (marker, compared)
    # the run compared gaps too: values that the API did not measure are gaps in the chart
    assert gaps > 0


def test_the_python_comparison_finds_a_changed_number_and_a_gap_drawn_as_a_value(
    placed: tuple[dict[str, Any], dict[str, Any]], recording: dict[str, Any], project: e2e.FixtureProject
) -> None:
    """The comparison is not blind: the same cells with one number changed, or one gap turned into a number (a 0), fail."""
    _report, out = placed
    answers = recording["answers"]
    assert compare(out, answers, ledger_usage(project.paths.control_db))[0] == []
    changed = json.loads(json.dumps(out))
    cell = next(
        c
        for p in changed["pages"]
        for c in p["cells"]
        if c["marker"] == "cases-candidates" and c["kind"] == "value"
    )
    cell["text"] = str(int(cell["text"]) + 1)
    assert any(
        "cases-candidates" in p for p in compare(changed, answers, ledger_usage(project.paths.control_db))[0]
    )
    zeroed = json.loads(json.dumps(out))
    gap = next(
        c for p in zeroed["pages"] for c in p["cells"] if c["marker"] == "stage-flow" and c["kind"] == "gap"
    )
    gap["kind"], gap["text"] = "value", "0"
    assert any(
        "not measured in the API, but the chart shows" in p
        for p in compare(zeroed, answers, ledger_usage(project.paths.control_db))[0]
    )
    dropped = json.loads(json.dumps(out))
    for p in dropped["pages"]:
        p["cells"] = [c for c in p["cells"] if c["marker"] != "budget-meter"]
    assert any(
        "no cell for" in p for p in compare(dropped, answers, ledger_usage(project.paths.control_db))[0]
    )


def notes_of(out: dict[str, Any], url: str, kind: str) -> list[dict[str, Any]]:
    page = next(p for p in out["pages"] if p["url"] == url)
    return [n for n in page["notes"] if n["kind"] == kind]


def test_a_route_that_cannot_be_read_is_said_so_and_is_not_no_route_published(
    placed: tuple[dict[str, Any], dict[str, Any]], recording: dict[str, Any]
) -> None:
    """The backend gives a corrupt route.json and an absent one the same row but a different state of the generation
    (refused `unreadable` / not measured `not_recorded`); the page says which, and never says one for the other."""
    _report, out = placed
    routes = recording["answers"][key_of("/api/releases", None, None)]["body"]["routes"]
    by_case = {r["dimensions"]["case"]: r for r in routes if r["dimensions"]["role"] == "current"}
    generation = {c: r["values"][0] for c, r in by_case.items()}
    assert (generation["vision_demo"]["state"], generation["vision_demo"]["reason"]) == (
        "refused",
        "unreadable",
    )
    assert (generation["forecast_demo"]["state"], generation["forecast_demo"]["reason"]) == (
        "not_measured",
        "not_recorded",
    )
    problems = {n["value"]: n["text"] for n in notes_of(out, "/release", "data-route-problem")}
    assert (
        "The route document of vision_demo could not be read: no diagram can be drawn"
        in problems["unreadable"]
    )
    assert "forecast_demo" not in problems["unreadable"] and "vision_demo" not in problems["absent"]
    assert (
        "No route is published for" in problems["absent"]
        and "forecast_demo" in problems["absent"]
        and "recommendation_demo" in problems["absent"]
    )
    placed_notes = {n["value"]: n["text"] for n in notes_of(out, "/release", "data-chart-unplaced")}
    assert (
        "shares its port" in placed_notes["shared-port"] and "records no slot" in placed_notes["shared-port"]
    )
    assert "names another port" in placed_notes["other-port"]


def test_what_is_held_counts_against_the_limit_in_the_ledger_and_in_the_chart(
    placed: tuple[dict[str, Any], dict[str, Any]], recording: dict[str, Any], project: e2e.FixtureProject
) -> None:
    """A request with 3 committed and 7 held of 10: the ledger's `remaining` is 0, so the meter is not 30% within the limit."""
    _report, out = placed
    usage = ledger_usage(project.paths.control_db)
    full = usage[(scope_label("request:req-y17-full"), "trials")]
    assert full == {"limit": 10.0, "committed": 3.0, "held": 7.0}
    row = next(
        r
        for r in recording["answers"][key_of("/api/ledger/budget", None, None)]["body"]["items"]
        if r["dimensions"].get("scope") == scope_label("request:req-y17-full")
    )
    api = {m["metric"]: m["value"] for m in row["values"]}
    assert {k: api[k] for k in ("limit", "committed", "held", "remaining")} == {
        "limit": 10.0,
        "committed": 3.0,
        "held": 7.0,
        "remaining": 0.0,
    }
    cells = {
        c["key"]: c["text"]
        for c in next(p for p in out["pages"] if p["url"] == "/ledger")["cells"]
        if c["marker"] == "budget-meter"
    }
    assert (
        cells[f"{row['id']}:used"] == "3"
        and cells[f"{row['id']}:held"] == "7"
        and cells[f"{row['id']}:share"] == "100"
    )
    semantics = notes_of(out, "/ledger", "data-chart-semantics")
    assert semantics and "remaining = limit - committed - held" in semantics[0]["text"]


def test_a_chart_of_a_paged_list_says_it_covers_one_page_and_names_the_answers_total(
    placed: tuple[dict[str, Any], dict[str, Any]], recording: dict[str, Any]
) -> None:
    _report, out = placed
    answers = recording["answers"]
    checked = 0
    for url, path in (
        ("/inference", "/api/inference"),
        ("/monitoring", "/api/drift"),
        ("/development", "/api/development"),
    ):
        for page in [p for p in out["pages"] if p["url"].split("?")[0] == url]:
            project, model = selection_of(page["url"])
            body = answers[key_of(path, project, model)]["body"]
            total = body["total"]["value"] if body["total"]["state"] == "measured" else None
            said = "an unmeasured total" if total is None else str(total)
            notes = [n for n in page["notes"] if n["kind"] == "data-chart-page"]
            assert notes, page["url"]
            word = "loops" if url == "/development" else "rows"
            assert f"{len(body['items'])} {word} of {said} in all" in notes[0]["text"], (
                page["url"],
                notes[0]["text"],
            )
            assert "The other pages are not drawn" in notes[0]["text"]
            checked += 1
    assert checked >= 20
    scope = notes_of(out, "/inference", "data-chart-latency-scope")
    assert (
        scope
        and "answered (status ok) only" in scope[0]["text"]
        and "errors, timeouts and rejections" in scope[0]["text"]
    )


def test_the_queue_chart_names_no_figure_the_api_does_not_give(
    placed: tuple[dict[str, Any], dict[str, Any]], recording: dict[str, Any]
) -> None:
    """The five states are not a partition of the total, and the console does not subtract them: the note says the bars need
    not add up, with no number of its own (a second aggregation would be a figure in neither the table nor the API)."""
    _report, out = placed
    rows = recording["answers"][key_of("/api/overview", None, None)]["body"]["jobs"][:6]
    notes = {n["owner"]: n for n in notes_of(out, "/", "data-chart-states-note")}
    assert rows and len(notes) == len(rows)
    for row in rows:
        text = notes[row["id"]]["text"]
        assert "need not add up" in text and not re.search(r"\d", text), (row["id"], text)
    assert notes_of(out, "/", "data-not-in-bars") == []


def test_a_model_selection_does_not_turn_a_retained_route_into_no_route_published(
    placed: tuple[dict[str, Any], dict[str, Any]], recording: dict[str, Any]
) -> None:
    """The real backend filters the route rows by candidate under a Model: the current row can be out while a retained one is
    in. The page draws the retained release and says the current one is not in the response; it never says no route is
    published for a case that has one, and the notes name only cases that have no release row at all."""
    _report, out = placed
    answers = recording["answers"]
    pages = [p for p in out["pages"] if p["url"].startswith("/release?") and "&model=" in p["url"]]
    assert pages, [p["url"] for p in out["pages"]]
    for page in pages:
        project, model = selection_of(page["url"])
        routes = answers[key_of("/api/releases", project, model)]["body"]["routes"]
        by_case: dict[str, list[dict[str, Any]]] = {}
        for r in routes:
            by_case.setdefault(r["dimensions"]["case"], []).append(r)
        said_absent = " ".join(
            n["text"] for n in page["notes"] if n["kind"] == "data-route-problem" and n["value"] == "absent"
        )
        for case, rows in by_case.items():
            has_release = any(r["dimensions"].get("release_id") for r in rows)
            has_current = any(
                r["dimensions"]["role"] == "current" and r["dimensions"].get("release_id") for r in rows
            )
            if has_release:
                assert case not in said_absent, (page["url"], case)
            if has_release and not has_current:
                missing = [
                    n
                    for n in page["notes"]
                    if n["kind"] == "data-route-current-missing" and n["owner"] == case
                ]
                assert missing and "not in this response" in missing[0]["text"], (page["url"], case)


def test_the_api_has_no_series_that_the_inventory_says_it_lacks(recording: dict[str, Any]) -> None:
    """The premises of the inventory, from the real answers: a candidate has no dev metric or interval, a route has no
    weight and no slot name, so the charts say so and draw nothing for them."""
    answers = recording["answers"]
    words = re.compile(r"(?:^|_)(?:ci|interval|metric|weight|slot|dev|baseline)(?:_|$)")

    def names(node: Any) -> set[str]:
        if isinstance(node, dict):
            return set(node) | {n for v in node.values() for n in names(v)}
        if isinstance(node, list):
            return {n for v in node for n in names(v)}
        return set()

    candidates = [
        a["body"] for k, a in answers.items() if k.startswith("GET /api/candidates") and a["status"] == 200
    ]
    assert len(candidates) > 5
    found = sorted(
        {
            n
            for body in candidates
            for n in names(body)
            if words.search(n) and n not in ("metric", "baseline_model")
        }
    )
    assert found == [], (
        found
    )  # `metric` is the name of a measure; its values are the registry's, not a dev metric
    metrics = {
        (m["metric"], k) for k, a in answers.items() if a["status"] == 200 for m in _measures(a["body"])
    }
    # (Y34) the recorded dev values of one experiment loop: exactly these names, and only in the answer of that
    # loop's own screen, which draws them as tables, never a charted series (NO_CHART_FOR.LoopDetail)
    of_one_loop = {"loop_dev_value", "loop_dev_lower_bound", "loop_dev_upper_bound", "loop_dev_row_count"}
    one_loop = re.compile(r"GET /api/development/exploop-[a-z0-9]+(?:-[a-z0-9]+){0,7}-[0-9]{1,4}\|\|")
    assert {m for m, k in metrics if one_loop.fullmatch(k)} >= of_one_loop  # the exception is in use
    assert not sorted(
        (m, k)
        for m, k in metrics
        if re.search(r"dev|interval|ci_|weight|slot", m)
        and m not in ("dev_objective_value", "best_dev_value")
        and not (m in of_one_loop and one_loop.fullmatch(k))
    )
    routes = [
        r for k, a in answers.items() if k.startswith("GET /api/releases|") for r in a["body"]["routes"]
    ]
    assert routes
    for row in routes:
        assert set(row["dimensions"]) <= {
            "case",
            "role",
            "release_id",
            "candidate",
            "upstream",
            "written_at",
        }, row["dimensions"]
        assert {v["metric"] for v in row["values"]} == {"route_generation"}


def _measures(node: Any) -> Iterator[dict[str, Any]]:
    if isinstance(node, dict):
        if "metric" in node and "state" in node:
            yield node
        for v in node.values():
            yield from _measures(v)
    elif isinstance(node, list):
        for v in node:
            yield from _measures(v)


def test_nothing_raw_is_in_what_the_charts_show(
    placed: tuple[dict[str, Any], dict[str, Any]], project: e2e.FixtureProject
) -> None:
    """The cells of every chart hold numbers and the console's own words: none of the canaries, secrets or hostile strings."""
    _report, out = placed
    blob = json.dumps(out["pages"])
    secrets = {name: value for name, value in project.secrets().items() if len(value) >= 6}
    assert [n for n, v in secrets.items() if v in blob] == []
    for hostile in list(e2e.HOSTILE.values()) + list(e2e.CANARIES.values()):
        assert hostile not in blob, hostile
