"""Y18-S2 and Y18-S3 (integration): the links of the console against the REAL backend, and what the
details show.

The project is the one `factory console-e2e` builds (`console.e2echeck.build_fixture_project`: releases and
permits, prediction records, jobs, a budget, pipeline workflows with hostile ids, a parameter search, and
CANARY strings planted where raw data could live), with what a link can lead to added on top of it:
asynchronous and batch inference jobs, an improvement request with a budget scope, and a candidate whose
document was deleted while a permit still names it. It is served by the real console (`create_app`).

S2 (no dead link): the answer of every read route the screens use is RECORDED under every selection (none,
each project, each model of each project), and so is the detail answer (or the 404) of every id that any
answer names, until no new id turns up. The Vitest file `src/links/crawl.test.tsx` is then run on that
recording: it renders every screen, follows every link it finds (also the links of the screens it reaches),
and fails for a link to an address that no route has, to another origin, or to a screen whose read answers
404 or fails. Every link it followed is then REPLAYED against the backend here: its detail route must
answer 200. The run is not vacuous: a recording in which one linked id answers 404, and one in which an
answer is missing, make the same run FAIL; and an unknown id answers 404 (a wrong shape 422) through the
real routes.

S3 (nothing raw, nothing beyond what was readable): every recorded answer is scanned for the canaries, the
absolute paths of the machine, a traceback, a token or an authorization header, and the hostile strings;
the models of the six detail routes pass the response guard (no field that could hold raw data); a detail
answer carries no scope; every id a detail answer names is one that a list answer already names (the
details add no way to reach more); reading needs no credential and writes nothing (a write to a detail
route is refused).

These tests need Node, npm and `console/node_modules` (`make console-setup`); without them they FAIL with
that message (never skip).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.console import e2echeck as e2e
from mlops_factory.console.app import create_app
from mlops_factory.console.readmodels import detail_models
from mlops_factory.console.readmodels.dashboard import ReadModels
from mlops_factory.console.readmodels.scope import ROUTE_CLASSES
from mlops_factory.console.readmodels.vocab import CASE_MODELS
from mlops_factory.console.schemas import app_model_problems, forbidden_field_reason, model_problems
from mlops_factory.console.webcheck import offline_env

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
PORT = 8301
BASE = f"http://127.0.0.1:{PORT}"
PAGE = {"limit": 50, "offset": 0}
NO_SELECTION_SENT = {"/api/kill-switch", "/api/me", "/api/csrf", "/api/health"}
REQUEST = "req-y07-forecast"
DETAIL_ROUTES = {
    "/api/cases/{case}": "case",
    "/api/releases/{release}": "release",
    "/api/permits/{permit}": "permit",
    "/api/pipelines/{workflow}": "workflow",
    "/api/experiments/{request}": "request",
    "/api/jobs/{job}": "job",
    "/api/quick/{run}": "run",
    "/api/tracking/experiments/{experiment}": "mlflow_experiment",
    "/api/tracking/runs/{mlrun}": "mlflow_run",
    "/api/evaluations/{report}": "report",
    "/api/devmetrics/{digest}": "candidate",
    "/api/development/{loop}": "loop",
}
DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
IDS: dict[str, re.Pattern[str]] = {
    "/api/candidates/": DIGEST,
    "/api/releases/": re.compile(r"rel-[0-9a-f]{64}"),
    "/api/permits/": re.compile(r"permit-[0-9a-f]{16}"),
    "/api/pipelines/": re.compile(r"pipeline-(?:" + "|".join(CASES) + r")-[0-9]{10}-[0-9]{10}-[0-9]{9}"),
    "/api/jobs/": re.compile(r"job-[0-9a-f]{16}|ij-[0-9]{10}-[0-9]{10}-[0-9]{9}|bj-[0-9a-f]{16}"),
    "/api/quick/": re.compile(r"[0-9]{8}-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"),
    # an MLflow experiment or run (Y32) is named by the field that holds it (a bare number or hex is no id)
    "/api/tracking/experiments/": re.compile(r'(?<="experiment_id": ")[0-9]{1,19}(?=")'),
    "/api/tracking/runs/": re.compile(r'(?<="run_id": ")[0-9a-f]{32}(?=")'),
    # the Evaluations screens (Y33): a report and a candidate's dev metrics are named by a digest
    "/api/evaluations/": DIGEST,
    "/api/devmetrics/": DIGEST,
    # one experiment loop (Y34), by its id
    "/api/development/": re.compile(r"exploop-[a-z0-9]+(?:-[a-z0-9]+){0,7}-[0-9]{1,4}"),
}
LOOP = re.compile(r"exploop-([a-z0-9]+(?:-[a-z0-9]+){0,7})-[0-9]{1,4}")
# an evaluation report (Y33) is named by the `report` field of an answer (any other digest is not a report)
REPORT_FIELD = re.compile(r'(?<="report": ")sha256:[0-9a-f]{64}(?=")')
ABSOLUTE_PATH = re.compile(r"(?<![A-Za-z0-9_.\-])/(?:Users|home|private|var|tmp|etc|opt|root)/[^\s\"']*")
LEAKS = re.compile(
    r"Traceback|Authorization|Bearer |BEGIN [A-Z ]*PRIVATE KEY|api[_-]?key|passw(?:or)?d", re.I
)


LIST_UNDER_RELEASES = {"operations", "permits", "experiments"}


def is_detail_key(key: str, *, candidates: bool = True) -> bool:
    """Whether a recorded key (`GET <path>|<project>|<model>`) is the answer of a detail route (by id)."""
    path = key.removeprefix("GET ").split("|")[0]
    found = re.fullmatch(
        r"/api/(cases|releases|permits|pipelines|experiments|jobs|candidates|quick|tracking/experiments"
        r"|tracking/runs|evaluations|devmetrics|development)/([^/]+)",
        path,
    )
    if found is None or (found.group(1) == "releases" and found.group(2) in LIST_UNDER_RELEASES):
        return False
    if found.group(1) == "evaluations" and found.group(2) == "intakes":
        return False  # a list
    return candidates or found.group(1) != "candidates"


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


def offline() -> dict[str, str]:
    env: dict[str, str] = dict(offline_env(os.environ, sys.executable))
    env["npm_config_registry"] = "http://127.0.0.1:9/"
    env["HTTP_PROXY"] = env["HTTPS_PROXY"] = "http://127.0.0.1:9"
    for name in ("Y04_LIVE_FIXTURES", "Y09_LIVE_FIXTURES", "Y22_LIVE_FIXTURES", "Y15_LIVE_FIXTURES"):
        env.pop(name, None)
    return env


# ----------------------------------------------------------------------------- the project


def extend(project: e2e.FixtureProject) -> dict[str, str]:
    """What a link can lead to besides the base fixture: inference jobs, a request with a budget scope, and a
    permit that names a candidate whose document is gone. Returns the ids it made."""
    from mlops_factory.control.budget import Budget
    from mlops_factory.control.db import connect
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.serving.jobs import JobLimits, JobStore

    paths = project.paths
    made: dict[str, str] = {}
    store = JobStore.open(paths, limits=JobLimits(max_active_jobs=20, max_active_per_owner=20))
    records = [{"sms_text": e2e.CANARIES["sms"], "history": e2e.CANARIES["history"], "n": 1}]
    done = store.create(
        owner="alice", case="anomaly_demo", records=records, client_key=e2e.CANARIES["secret"]
    )
    store.claim_run(done.record.job_id)
    store.finish_success(
        done.record.job_id,
        json.dumps({"predictions": [{"score": 0.5, "note": e2e.CANARIES["output"]}]}).encode(),
        release_id=project.release_id,
        candidate=project.release_candidate,
        model_version=1,
    )
    failed = store.create(owner="alice", case="anomaly_demo", records=records, client_key="y18-failed")
    store.claim_run(failed.record.job_id)
    store.finish_failure(failed.record.job_id, "upstream_unavailable", 503)
    made["async_done"], made["async_failed"] = done.record.job_id, failed.record.job_id

    digest = "sha256:" + "5" * 64
    conn = connect(paths.control_db)
    try:
        conn.execute(
            "INSERT INTO batch_jobs(job_key, case_id, candidate, release_id, bundle, input_digest, key_json,"
            " n_rows, chunk_rows, n_chunks, row_ids_digest, state, failed_rows, manifest_digest,"
            " manifest_path, last_error, created_at, updated_at, ended_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                "bj-" + "a" * 64,
                "anomaly_demo",
                project.release_candidate,
                project.release_id,
                "bundle",
                digest,
                "{}",
                100,
                50,
                2,
                digest,
                "running",
                None,
                None,
                f"/Users/someone/{e2e.CANARIES['secret']}/manifest.json",
                f"{e2e.CANARIES['exception']} {e2e.CANARIES['sms']}",
                "2026-11-22T01:00:00+00:00",
                "2026-11-22T01:05:00+00:00",
                None,
            ),
        )
        conn.commit()
    finally:
        conn.close()
    made["batch"] = "bj-" + "a" * 16

    with Ledger(paths.control_db) as led:
        led.create_request(REQUEST, "forecast_demo", actor="y18")
        budget = Budget(led)
        scope = f"request:{REQUEST}"
        budget.set_limits(scope, {"trials": 10.0}, source="y18")
        res = budget.reserve([scope], {"trials": 2.0}, key="y18-trial", actor="y18")
        budget.settle(res.reservation_id, {"trials": 2.0}, actor="y18")

    # the third candidate's document is gone (deleted, or never copied) while its permit still names it
    gone = project.candidates[2]
    hexd = gone.removeprefix("sha256:")
    deleted = [p for p in (paths.lineage / "docs").rglob(f"{hexd}.json")]
    assert deleted, "the fixture has no document of the third candidate"
    for path in deleted:
        path.unlink()
    made["deleted_candidate"] = gone
    return made


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Iterator[e2e.FixtureProject]:
    from mlops_factory.testing.kits.approval import shared_template

    built = e2e.build_fixture_project(
        tmp_path_factory.mktemp("y18-world"), template=shared_template(tmp_path_factory), kill_switch=False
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
    """Every list answer under every selection, then the detail answer of every id any answer names."""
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
        text = json.dumps([a["body"] for k, a in answers.items() if a["status"] == 200])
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


def run_crawl(recording: dict[str, Any], tmp: Path) -> tuple[dict[str, Any], dict[str, Any] | None]:
    tmp.mkdir(parents=True, exist_ok=True)
    fixtures, links_out, report_out = tmp / "recorded.json", tmp / "links.json", tmp / "report.json"
    fixtures.write_text(json.dumps(recording), encoding="utf-8")
    env = offline()
    env["Y18_LIVE_FIXTURES"] = str(fixtures)
    env["Y18_LINKS_OUT"] = str(links_out)
    run = subprocess.run(
        [
            "npx",
            "--no-install",
            "vitest",
            "run",
            "--reporter=json",
            f"--outputFile={report_out}",
            "src/links/crawl.test.tsx",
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
    links = json.loads(links_out.read_text(encoding="utf-8")) if links_out.is_file() else None
    return report, links


@pytest.fixture(scope="module")
def crawled(
    recording: dict[str, Any], tmp_path_factory: pytest.TempPathFactory
) -> tuple[dict[str, Any], Any]:
    require_toolchain()
    report, links = run_crawl(recording, tmp_path_factory.mktemp("y18-crawl"))
    assert links is not None, "the crawl wrote no list of the links it followed"
    return report, links


# ----------------------------------------------------------------------------- S2


def test_the_recording_names_every_kind_of_id_and_the_backend_answered_each(
    recording: dict[str, Any], made: dict[str, str], project: e2e.FixtureProject
) -> None:
    answers = recording["answers"]
    details = {k: v for k, v in answers.items() if is_detail_key(k)}
    assert len(details) > 15
    ok = {k for k, v in details.items() if v["status"] == 200}
    # one of each kind of resource really answers 200
    for prefix in ("cases/anomaly_demo", "releases/" + project.release_id, "experiments/" + REQUEST):
        assert any(f"/api/{prefix}|" in k for k in ok), prefix
    for kind in (
        "permits/permit-",
        "pipelines/pipeline-anomaly_demo-",
        "jobs/job-",
        "jobs/ij-",
        "jobs/bj-",
        "candidates/sha256:",
    ):
        assert any(f"/api/{kind}" in k for k in ok), kind
    assert any(f"/api/jobs/{made['batch']}|" in k for k in ok)
    # the ids a screen shows as text (a marker, a hostile name) are not ids: nothing was asked for them
    assert not [k for k in details if "text-sha256" in k or "<" in k]
    # a candidate the ledger names and the store does not hold answers 200 as unreadable, not 404
    gone = answers[key_of(f"/api/candidates/{made['deleted_candidate']}", None, None)]
    assert gone["status"] == 200
    assert gone["body"]["item"]["integrity"] == "unreadable"
    assert gone["body"]["item"]["registry_version"]["state"] == "refused"
    assert gone["body"]["permits"], "the permit that names it is listed"


def test_the_links_of_every_screen_lead_to_screens_that_exist_and_answer_200(
    crawled: tuple[dict[str, Any], Any], client: TestClient
) -> None:
    report, links = crawled
    failed = [
        (t["fullName"], (t["failureMessages"] or [""])[0][:900])
        for t in report["tests"]
        if t["status"] != "passed"
    ]
    assert failed == [], failed
    assert report["exit_code"] == 0
    names = [t["fullName"] for t in report["tests"]]
    for title in (
        "follows every link of every screen and each one leads to a screen that exists and answers",
        "keeps the Project of the address on every link to a detail",
        "every link is one of the kinds the console builds",
        "a link whose target answers 404 FAILS the crawl",
    ):
        assert any(title in n for n in names), title
    assert not [t for t in report["tests"] if t["status"] in ("skipped", "pending", "todo")], (
        "a skipped crawl test"
    )
    assert links["mode"] == "recorded"
    assert links["problems"] == []
    assert len(links["pages"]) > 25, links["pages"]
    followed = links["followed"]
    kinds = {f["kind"] for f in followed}
    assert {"candidate", "case", "job", "permit", "release", "workflow", "experiment"} <= kinds, kinds
    # S2: every link that was followed answers 200 through the real backend (not only in the recording)
    for item in followed:
        answer = client.get(item["api"])
        assert answer.status_code == 200, (item, answer.status_code, answer.text[:200])
    assert len({f["api"] for f in followed}) == len(followed)
    # a model link is a list filtered to the model: the backend answers it too
    models = [p for p in links["pages"] if re.match(r"^/models\?project=[a-z]+_demo&model=", p)]
    assert models
    for page in models[:5]:
        project, model = re.findall(r"project=([a-z]+_demo)&model=([a-z0-9-]+)", page)[0]
        assert client.get("/api/candidates", params={"project": project, "model": model}).status_code == 200


def test_a_link_whose_target_answers_404_makes_the_crawl_fail(
    recording: dict[str, Any], crawled: tuple[dict[str, Any], Any], tmp_path: Path
) -> None:
    require_toolchain()
    _report, links = crawled
    release = next(f for f in links["followed"] if f["kind"] == "release")
    broken = json.loads(json.dumps(recording))
    key = key_of(release["api"], None, None)
    assert broken["answers"][key]["status"] == 200
    broken["answers"][key] = {"status": 404, "body": {"error": "not_found", "reasons": ["no such release"]}}
    report, links_after = run_crawl(broken, tmp_path / "dead")
    failed = [t for t in report["tests"] if t["status"] == "failed"]
    assert report["exit_code"] != 0
    assert any("follows every link of every screen" in t["fullName"] for t in failed), [
        t["fullName"] for t in failed
    ]
    # the run says what it found: the not-found panel of the screen the link led to
    assert links_after is not None
    found = [p for p in links_after["problems"] if "not_found" in p]
    assert found and all(release["id"] in p for p in found), links_after["problems"]


def test_a_request_the_recording_does_not_have_makes_the_crawl_fail(
    recording: dict[str, Any], tmp_path: Path
) -> None:
    require_toolchain()
    short = json.loads(json.dumps(recording))
    del short["answers"][key_of("/api/pipelines", None, None)]
    report, _links = run_crawl(short, tmp_path / "short")
    assert report["exit_code"] != 0
    assert any(t["status"] == "failed" for t in report["tests"])


def test_an_unknown_id_is_a_404_and_a_wrong_shape_a_422_through_the_real_routes(client: TestClient) -> None:
    for route, bad, unknown in (
        ("/api/cases/{}", "Nowhere", "nowhere"),
        ("/api/releases/{}", "rel-1", "rel-" + "0" * 64),
        ("/api/permits/{}", "permit-xyz", "permit-" + "0" * 16),
        ("/api/pipelines/{}", "pipeline-nowhere-1", "pipeline-anomaly_demo-0000000099-0000000099-000000099"),
        ("/api/experiments/{}", "Not A Request", "req-nobody"),
        ("/api/jobs/{}", "job-xyz", "job-" + "0" * 16),
        ("/api/jobs/{}", "ij-1", "ij-0000000099-0000000099-000000099"),
        ("/api/jobs/{}", "bj-1", "bj-" + "0" * 16),
        ("/api/quick/{}", "20261120-xyz", "20261120-00000000-0000-4000-8000-000000000000"),
        ("/api/tracking/experiments/{}", "anomaly_demo", "999999"),
        ("/api/tracking/runs/{}", "abc", "0" * 32),
        ("/api/candidates/{}", "sha256:abc", "sha256:" + "0" * 64),
        ("/api/evaluations/{}", "sha256:abc", "sha256:" + "0" * 64),
        ("/api/devmetrics/{}", "sha256:abc", "sha256:" + "0" * 64),
        ("/api/development/{}", "devloop-Y05-1", "exploop-req-nobody-1"),
    ):
        refused = client.get(route.format(bad))
        assert refused.status_code == 422, (route, bad, refused.status_code)
        assert set(refused.json()) == {"error", "reasons"}
        assert bad not in refused.text or len(bad) < 5  # nothing of the id is echoed
        if unknown is not None:
            missing = client.get(route.format(unknown))
            assert missing.status_code == 404, (route, unknown, missing.status_code, missing.text[:200])
            assert missing.json()["error"] == "not_found"
            assert unknown not in missing.text


def test_a_candidate_that_the_ledger_names_but_the_store_lacks_is_listed_as_unreadable_not_unknown(
    client: TestClient, made: dict[str, str]
) -> None:
    gone = made["deleted_candidate"]
    body = client.get(f"/api/candidates/{gone}").json()
    item = body["item"]
    assert item["candidate"] == gone and item["integrity"] == "unreadable"
    assert item["case"] is None and item["model_id"] is None
    assert all(
        item[k]["state"] == "refused" for k in ("registry_model", "registry_version", "inference_backend")
    )
    assert body["releases"] == [] and len(body["permits"]) >= 1
    # the Candidates list no longer has it, but the permit row names it and links to it
    listed = {i["candidate"] for i in client.get("/api/candidates", params={"limit": 100}).json()["items"]}
    assert gone not in listed
    permits = client.get("/api/releases/permits", params={"limit": 100}).json()["items"]
    assert any(r["dimensions"].get("candidate") == gone for r in permits)
    # one that nothing names is still unknown
    assert client.get("/api/candidates/sha256:" + "9" * 64).status_code == 404


# ----------------------------------------------------------------------------- S3


def test_no_recorded_answer_holds_a_canary_a_secret_a_path_a_trace_or_a_hostile_string(
    recording: dict[str, Any], project: e2e.FixtureProject
) -> None:
    blob = json.dumps(recording["answers"])
    secrets = {name: value for name, value in project.secrets().items() if len(value) >= 6}
    found = sorted(name for name, value in secrets.items() if value in blob)
    assert found == [], found
    assert ABSOLUTE_PATH.findall(blob) == []
    assert str(project.root) not in blob and str(project.root.parent) not in blob
    assert LEAKS.findall(blob) == []
    for hostile in e2e.HOSTILE.values():
        assert hostile not in blob, hostile
    for canary in e2e.CANARIES.values():
        assert canary not in blob, canary


def test_the_detail_answers_name_no_secret_even_when_the_stores_hold_canaries(
    client: TestClient, made: dict[str, str], project: e2e.FixtureProject
) -> None:
    """The jobs hold canary records, a canary key and canary errors: the details show state and counts."""
    secrets = [v for v in project.secrets().values() if len(v) >= 6]
    for job in (made["async_done"], made["async_failed"], made["batch"]):
        answer = client.get(f"/api/jobs/{job}")
        assert answer.status_code == 200
        assert not [s for s in secrets if s in answer.text], job
        item = next(v for v in (answer.json()["async_job"], answer.json()["batch_job"]) if v is not None)
        assert item["integrity"] == "ok"
    done = client.get(f"/api/jobs/{made['async_done']}").json()["async_job"]
    assert done["result_available"] is True and done["deduplicated_by_client"] is True
    assert "result_ref" not in json.dumps(done) and "client_key" not in json.dumps(done)
    released = client.get(f"/api/releases/{project.release_id}").json()
    assert made["async_done"] in released["async_jobs"] and made["batch"] in released["batch_jobs"]


def test_the_detail_models_are_closed_and_have_no_field_that_could_hold_raw_data(client: TestClient) -> None:
    models = [
        detail_models.CaseDetailResponse,
        detail_models.ReleaseDetailResponse,
        detail_models.PermitDetailResponse,
        detail_models.WorkflowDetailResponse,
        detail_models.ExperimentDetailResponse,
        detail_models.JobDetailResponse,
    ]
    for model in models:
        assert model_problems(model) == [], model.__name__
        assert model.model_config.get("extra") == "forbid"
        assert "scope" not in model.model_fields, model.__name__
        for name in model.model_fields:
            assert forbidden_field_reason(name) is None, (model.__name__, name)
    assert app_model_problems(client.app) == []  # type: ignore[arg-type]
    for path in DETAIL_ROUTES:
        assert ROUTE_CLASSES[path] == "by_id"


def test_every_key_of_every_detail_answer_passes_the_name_guard(recording: dict[str, Any]) -> None:
    def keys(node: Any) -> Iterator[str]:
        if isinstance(node, dict):
            for k, v in node.items():
                yield k
                yield from keys(v)
        elif isinstance(node, list):
            for item in node:
                yield from keys(item)

    seen: set[str] = set()
    for key, answer in recording["answers"].items():
        if answer["status"] != 200 or not is_detail_key(key, candidates=False):
            continue
        assert "scope" not in answer["body"], key  # addressed by its id: no Project
        seen |= set(keys(answer["body"]))
    assert len(seen) > 40
    # the keys of a row's dimensions are the registry's names (`DIM_NAMES`), the rest are the models' fields
    from mlops_factory.console.readmodels.vocab import DIM_NAMES

    bad = sorted(k for k in seen if k not in DIM_NAMES and forbidden_field_reason(k) is not None)
    assert bad == [], bad


def names_beyond_the_lists(list_text: str, detail_text: str) -> dict[str, list[str]]:
    """The ids the detail answers name that no list answer names, by the route that would resolve them."""
    out: dict[str, list[str]] = {}
    for prefix, rx in IDS.items():
        if prefix in ("/api/candidates/", "/api/devmetrics/"):
            continue  # a candidate's digest: a digest in a document's own lists is not a resource (a plan
            # digest is one too)
        pattern = REPORT_FIELD if prefix == "/api/evaluations/" else rx
        beyond = sorted(set(pattern.findall(detail_text)) - set(pattern.findall(list_text)))
        if beyond:
            out[prefix] = beyond
    return out


def test_a_detail_adds_no_way_to_reach_what_the_lists_did_not_already_name(recording: dict[str, Any]) -> None:
    """Every id a detail answer names is one a list answer names, or a case, or a request of a listed loop:
    the links of the details lead nowhere that a reader of the lists could not already see."""
    answers = recording["answers"]
    list_text = json.dumps(
        [a["body"] for k, a in answers.items() if a["status"] == 200 and not is_detail_key(k)]
    )
    detail_text = json.dumps(
        [a["body"] for k, a in answers.items() if a["status"] == 200 and is_detail_key(k, candidates=False)]
    )
    assert "pipeline-" in list_text and "permit-" in list_text and "job-" in list_text
    assert REPORT_FIELD.search(list_text) and REPORT_FIELD.search(detail_text)
    assert names_beyond_the_lists(list_text, detail_text) == {}
    assert set(LOOP.findall(detail_text)) - set(LOOP.findall(list_text)) == set()
    # the check sees a report that only a detail names, whatever other digest the lists hold
    unlisted = "sha256:" + "0" * 64
    named = json.dumps([{"report": unlisted}])
    assert names_beyond_the_lists(list_text + unlisted, detail_text + named) == {
        "/api/evaluations/": [unlisted]
    }


def test_reading_needs_no_credential_and_writing_a_detail_route_is_refused(
    client: TestClient, made: dict[str, str]
) -> None:
    for path in ("/api/cases/anomaly_demo", f"/api/jobs/{made['batch']}", "/api/experiments/" + REQUEST):
        answer = client.get(path)  # no cookie, no header: reading is open
        assert answer.status_code == 200
        assert "set-cookie" not in answer.headers
        for method in ("post", "put", "delete", "patch"):
            refused = getattr(client, method)(path)
            assert refused.status_code in (401, 403, 404, 405), (method, path, refused.status_code)
            assert refused.status_code != 200
    schema = client.app.openapi()["paths"]  # type: ignore[attr-defined]
    for route in DETAIL_ROUTES:
        assert set(schema[route]) == {"get"}, route


def test_the_error_of_an_unknown_id_does_not_echo_markup(client: TestClient) -> None:
    routes = ("cases", "releases", "permits", "pipelines", "experiments", "jobs", "candidates", "quick")
    more = ("tracking/experiments", "tracking/runs", "evaluations", "devmetrics", "development")
    for route in (*routes, *more):
        answer = client.get(f"/api/{route}/%3Cimg%20src=x%20onerror=alert(1)%3E")
        assert answer.status_code in (404, 422), (route, answer.status_code)
        assert "onerror" not in answer.text and "<img" not in answer.text


# ----------------------------------------------------------------------------- a small project of its own
# (the cap, the order and the unreadable stores need rows and damage that the shared fixture must not have)


def bare_project(root: Path) -> Any:
    from mlops_factory.control.db import connect, migrate
    from mlops_factory.paths import FactoryPaths

    root.mkdir(parents=True)
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    paths = FactoryPaths(root)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    return paths


def rel_id(n: int) -> str:
    return "rel-" + f"{n:064x}"


def write_releases(paths: Any, case: str, count: int, candidate: str | None = None) -> list[str]:
    """`count` release records of `case`, oldest first; the last one is the current one."""
    from mlops_factory.control.db import write_tx
    from mlops_factory.control.ledger import Ledger

    ids = [rel_id(n) for n in range(1, count + 1)]
    with Ledger(paths.control_db) as led:
        for n, rid in enumerate(ids, start=1):
            with write_tx(led.conn):
                led._append_event(
                    "release",
                    case,
                    "release_recorded",
                    "y18",
                    detail={
                        "release_id": rid,
                        "candidate": candidate or "sha256:" + f"{n:064x}",
                        "permit_id": "permit-" + f"{n:016x}",
                        "route_generation": n,
                        "recorded_at": f"2026-11-20T10:{n:02d}:00Z",
                    },
                )
    return ids


@pytest.fixture
def bare(tmp_path: Path) -> Iterator[tuple[Any, TestClient]]:
    paths = bare_project(tmp_path / "proj")
    app = create_app(paths.root, port=PORT + 1, default_static=False)
    try:
        with TestClient(app, base_url=f"http://127.0.0.1:{PORT + 1}", raise_server_exceptions=False) as c:
            yield paths, c
    finally:
        app.state.console.close()


def reopen(paths: Any) -> Iterator[TestClient]:
    """A new console on the same project (so that what was damaged is read afresh)."""
    app = create_app(paths.root, port=PORT + 2, default_static=False)
    try:
        with TestClient(app, base_url=f"http://127.0.0.1:{PORT + 2}", raise_server_exceptions=False) as c:
            yield c
    finally:
        app.state.console.close()


# -- the cap keeps the NEWEST and says so


def test_the_case_page_lists_the_newest_release_records_newest_first_and_the_current_one_is_first(
    bare: tuple[Any, TestClient],
) -> None:
    paths, client = bare
    ids = write_releases(paths, "fraud_demo", 12)
    page = client.get("/api/cases/fraud_demo").json()
    listed = [r["dimensions"]["release_id"] for r in page["releases"]]
    assert listed == list(reversed(ids))[:10], "the newest ten, newest first (not the oldest ten)"
    assert page["releases"][0]["dimensions"]["current"] == "yes"
    assert [r["dimensions"]["current"] for r in page["releases"][1:]] == ["no"] * 9
    assert page["releases_more"] is True
    # the list screen says the same record is current
    current = [
        r["dimensions"]["release_id"]
        for r in client.get("/api/releases", params={"project": "fraud_demo", "limit": 100}).json()["items"]
        if r["dimensions"].get("current") == "yes"
    ]
    assert current == [ids[-1]] == [listed[0]]
    # exactly the cap is not "more"
    paths2 = bare_project(paths.root.parent / "proj2")
    write_releases(paths2, "fraud_demo", 10)
    for other in reopen(paths2):
        exact = other.get("/api/cases/fraud_demo").json()
        assert len(exact["releases"]) == 10 and exact["releases_more"] is False


def test_every_other_capped_list_of_the_case_page_keeps_the_newest(bare: tuple[Any, TestClient]) -> None:
    import hashlib

    from mlops_factory.canonical import canonical_bytes
    from mlops_factory.control.db import write_tx
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.loops.experiment import store

    paths, client = bare
    digests = []
    for day in range(1, 13):  # twelve candidates, one a day: the newest are the last days
        doc = {
            "schema_version": "factory.candidate/v1",
            "case": "fraud_demo",
            "model_id": "xgboost",
            "created_at": f"2026-11-{day:02d}T09:00:00Z",
            "run": {"mlflow_model_name": "fraud_demo-xgboost", "mlflow_model_version": day},
        }
        data = canonical_bytes(doc)
        digest = "sha256:" + hashlib.sha256(data).hexdigest()
        target = paths.lineage / "docs" / "candidate-v1" / f"{digest.removeprefix('sha256:')}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        digests.append(digest)
    workflows = [f"pipeline-fraud_demo-{n:010d}-{n:010d}-{n:09d}" for n in range(1, 13)]
    with Ledger(paths.control_db) as led:
        for wid in workflows:  # (the ledger lists a workflow by its newest event: later is newer)
            with write_tx(led.conn):
                led._append_event(
                    "pipeline_workflow",
                    wid,
                    "workflow_started",
                    "y18",
                    detail={
                        "run_id": "r",
                        "case": "fraud_demo",
                        "request_digest": "sha256:" + "1" * 64,
                        "attempt": 1,
                    },
                )
        for n in range(1, 13):
            store.create(
                led, f"req-{n}", actor="y18", generation=1, detail={"case": "fraud_demo", "tuning": {}}
            )
    page = client.get("/api/cases/fraud_demo").json()
    assert [c["candidate"] for c in page["candidates"]] == list(reversed(digests))[:10]
    assert page["candidates_more"] is True
    assert [w["workflow_id"] for w in page["workflows"]] == list(reversed(workflows))[:10]
    assert page["workflows_more"] is True
    assert [item["loop_id"] for item in page["loops"]] == [f"exploop-req-{n}-1" for n in range(12, 2, -1)]
    assert page["loops_more"] is True


def test_the_operations_of_a_release_keep_the_newest_fifty_newest_first(bare: tuple[Any, TestClient]) -> None:
    import sqlite3

    paths, client = bare
    (rid,) = write_releases(paths, "fraud_demo", 1)
    conn = sqlite3.connect(paths.control_db)
    try:
        for n in range(1, 56):  # 55 operations on one release; all finished (one active operation per case)
            kind = "rollback" if n == 55 else "deploy"
            conn.execute(
                "INSERT INTO release_operations(op_id, case_id, kind, state, from_release, to_release,"
                " candidate, alias_state, detail_json, owner_pid, owner_create_time, owner_token, lease_s,"
                " lease_expires_epoch, version, created_at, updated_at, started_epoch, ended_epoch)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    f"op-{n:032x}",
                    "fraud_demo",
                    kind,
                    "completed",
                    None,
                    rid,
                    "sha256:" + "1" * 64,
                    "none",
                    "{}",
                    1,
                    1.0,
                    "t",
                    30.0,
                    1.0,
                    0,
                    "2026-11-20T10:00:00Z",
                    "2026-11-20T10:00:00Z",
                    1000.0 + n,
                    1000.0 + n,
                ),
            )
        conn.commit()
    finally:
        conn.close()
    page = client.get(f"/api/releases/{rid}").json()
    ops = [o["dimensions"]["op_id"] for o in page["operations"]]
    assert ops == [f"op-{n:032x}" for n in range(55, 5, -1)], "the newest fifty, newest first"
    assert page["operations"][0]["dimensions"]["kind"] == "rollback"  # the newest is the rollback
    assert page["operations_more"] is True


def test_the_candidate_page_keeps_the_newest_twenty_releases_newest_first(
    bare: tuple[Any, TestClient],
) -> None:
    paths, client = bare
    digest = "sha256:" + "7" * 64
    ids = write_releases(paths, "fraud_demo", 22, candidate=digest)
    body = client.get(
        f"/api/candidates/{digest}"
    ).json()  # named by the releases, its document is not in the store
    assert [r["dimensions"]["release_id"] for r in body["releases"]] == list(reversed(ids))[:20]
    assert body["releases_more"] is True and body["permits_more"] is False
    assert body["item"]["integrity"] == "unreadable"


# -- the slot of a release is what the route says, and unknown when the route could not be read


def test_the_slot_is_unknown_when_the_route_document_is_missing_or_unreadable_not_not_routed(
    bare: tuple[Any, TestClient],
) -> None:
    from mlops_factory.runtime.router import RetainedRelease, publish_route, route_path

    paths, client = bare
    ids = write_releases(paths, "fraud_demo", 3)
    old, mid, new = ids[0], ids[1], ids[2]
    # no route document at all: the newest record is current, and the route cannot say so
    page = client.get(f"/api/releases/{new}").json()
    assert page["entry"]["dimensions"]["current"] == "yes"
    assert page["slot"] == "unknown"
    # a route document that does not parse
    route_path(paths, "fraud_demo").parent.mkdir(parents=True, exist_ok=True)
    route_path(paths, "fraud_demo").write_text("{ not json", encoding="utf-8")
    for other in reopen(paths):
        assert other.get(f"/api/releases/{new}").json()["slot"] == "unknown"
    route_path(paths, "fraud_demo").unlink()
    # a route that was read: current, retained, and one it does not name
    publish_route(
        paths,
        case="fraud_demo",
        generation=1,
        release_id=new,
        candidate="sha256:" + "3" * 64,
        upstream="http://127.0.0.1:8101",
        expected_generation=None,
        retained=[
            RetainedRelease(release_id=mid, candidate="sha256:" + "2" * 64, upstream="http://127.0.0.1:8102")
        ],
    )
    for other in reopen(paths):
        slots = {rid: other.get(f"/api/releases/{rid}").json()["slot"] for rid in (new, mid, old)}
        assert slots == {new: "current", mid: "retained", old: "not_routed"}


# -- an unreadable store is never "not found" and never "none"


def test_a_corrupt_job_store_is_unreadable_not_unknown_and_not_none(bare: tuple[Any, TestClient]) -> None:
    paths, _client = bare
    (rid,) = write_releases(paths, "fraud_demo", 1)
    store = paths.factory / "inference-jobs" / "jobs.sqlite"
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_bytes(b"this is not a database " * 40)
    ij = "ij-0000000001-0000000001-000000001"
    for other in reopen(paths):
        assert other.get("/api/async-jobs").json()["store"] == "unreadable"  # the list says so
        refused = other.get(f"/api/jobs/{ij}")
        assert refused.status_code == 503, refused.text  # (not 404 "no such job")
        assert refused.json()["error"] == "job_unavailable"
        page = other.get(f"/api/releases/{rid}")
        assert page.status_code == 200
        body = page.json()
        assert body["async_jobs"] is None, "unreadable is null, not []"
        assert body["batch_jobs"] == []  # the batch tables were read: they name no job
        # a release that only that store could name is not "unknown" either
        unknown = other.get(f"/api/releases/{rel_id(99)}")
        assert unknown.status_code == 503, unknown.text


def test_a_job_store_without_its_table_is_unreadable(bare: tuple[Any, TestClient]) -> None:
    import sqlite3

    paths, _client = bare
    store = paths.factory / "inference-jobs" / "jobs.sqlite"
    store.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(store)
    conn.execute("CREATE TABLE unrelated (a)")
    conn.commit()
    conn.close()
    for other in reopen(paths):
        assert other.get("/api/jobs/ij-0000000001-0000000001-000000001").status_code == 503
    # (a store that does not exist at all is not damaged: no such job)
    store.unlink()
    for other in reopen(paths):
        assert other.get("/api/jobs/ij-0000000001-0000000001-000000001").status_code == 404


def test_a_ledger_without_its_batch_table_is_unreadable_for_a_batch_job_and_a_release(
    bare: tuple[Any, TestClient],
) -> None:
    import sqlite3

    paths, _client = bare
    (rid,) = write_releases(paths, "fraud_demo", 1)
    conn = sqlite3.connect(paths.control_db)
    conn.execute("DROP TABLE batch_chunks")
    conn.commit()
    conn.close()
    for other in reopen(paths):
        refused = other.get("/api/jobs/bj-" + "a" * 16)
        assert refused.status_code == 503 and refused.json()["error"] == "job_unavailable"
        body = other.get(f"/api/releases/{rid}").json()
        assert body["batch_jobs"] == [] or body["batch_jobs"] is None
        assert body["async_jobs"] == []  # no async store exists: it names no job
    # and with the whole batch_jobs table gone, the release page says the batch jobs could not be read
    conn = sqlite3.connect(paths.control_db)
    conn.execute("DROP TABLE batch_jobs")
    conn.commit()
    conn.close()
    for other in reopen(paths):
        assert other.get(f"/api/releases/{rid}").json()["batch_jobs"] is None


def damage_ledger(paths: Any) -> None:
    paths.control_db.write_bytes(b"not a ledger " * 100)


def test_an_unreadable_ledger_is_a_503_for_every_detail_that_would_have_said_unknown(
    bare: tuple[Any, TestClient],
) -> None:
    paths, other = bare  # (the console started with a good ledger; the ledger is damaged while it runs)
    damage_ledger(paths)
    for route in (
        "/api/releases/" + rel_id(1),
        "/api/permits/permit-" + "0" * 16,
        "/api/jobs/job-" + "0" * 16,
        "/api/jobs/bj-" + "0" * 16,
        "/api/experiments/req-nobody",
        "/api/pipelines/pipeline-fraud_demo-0000000001-0000000001-000000001",
        "/api/candidates/sha256:" + "0" * 64,  # nothing could be read to name it, so it is not "unknown"
    ):
        answer = other.get(route)
        assert answer.status_code == 503, (route, answer.status_code, answer.text[:200])
        assert answer.json()["error"].endswith("_unavailable")
    # a case is a closed vocabulary: its page exists, and what it could not read says so
    case = other.get("/api/cases/fraud_demo")
    assert case.status_code == 200
    body = case.json()
    assert body["workflows"] is None and body["loops"] is None


def test_a_candidate_named_by_nothing_readable_is_unreadable_not_unknown(
    bare: tuple[Any, TestClient],
) -> None:
    """The operations table is gone, no release names the candidate and its document is missing: nothing
    is left to name the candidate, so "no such candidate" would be a claim the console cannot make."""
    import sqlite3

    paths, _client = bare
    conn = sqlite3.connect(paths.control_db)
    conn.execute("DROP TABLE release_operations")
    conn.commit()
    conn.close()
    digest = "sha256:" + "4" * 64
    for other in reopen(paths):
        answer = other.get(f"/api/candidates/{digest}")
        assert answer.status_code == 503, answer.text
        assert answer.json()["error"] == "candidate_unavailable"


def test_an_unreadable_source_of_a_page_that_exists_is_null_never_empty(bare: tuple[Any, TestClient]) -> None:
    import sqlite3

    paths, _client = bare
    (rid,) = write_releases(paths, "fraud_demo", 1)
    conn = sqlite3.connect(paths.control_db)
    conn.execute("DROP TABLE release_operations")
    conn.commit()
    conn.close()
    for other in reopen(paths):
        body = other.get(f"/api/releases/{rid}").json()
        assert body["operations"] is None  # not []: the operations table is gone
        assert body["entry"] is not None and body["permit_read"] in {"unreadable", "absent"}


# -- a detail route is addressed by its id and accepts nothing else


def test_a_route_addressed_by_an_id_refuses_every_query_parameter(
    client: TestClient, made: dict[str, str], project: e2e.FixtureProject
) -> None:
    ids = {
        "/api/cases/{case}": "anomaly_demo",
        "/api/releases/{release}": project.release_id,
        "/api/permits/{permit}": next(iter(project.permits.values())),
        "/api/pipelines/{workflow}": "pipeline-anomaly_demo-0000000007-0000000007-000000007",
        "/api/experiments/{request}": REQUEST,
        "/api/jobs/{job}": made["batch"],
        "/api/quick/{run}": project.quick_run,
        "/api/tracking/experiments/{experiment}": project.tracking_experiment,
        "/api/tracking/runs/{mlrun}": project.tracking_run,
        "/api/candidates/{digest}": project.candidates[0],
        "/api/evaluations/{report}": project.reports[0],
        "/api/devmetrics/{digest}": project.candidates[0],
        "/api/development/{loop}": "exploop-" + REQUEST + "-1",
    }
    assert set(ids) == {p for p, kind in ROUTE_CLASSES.items() if kind == "by_id"}
    for template, value in ids.items():
        path = template.split("{")[0] + value
        assert client.get(path).status_code == 200, path
        for query in (
            "project=anomaly_demo",
            "model=iforest",
            "case=anomaly_demo",
            "project=bogus",
            "limit=10",
            "offset=0",
            "zzz=1",
            "x=%3Cscript%3E",
        ):
            answer = client.get(f"{path}?{query}")
            assert answer.status_code == 422, (path, query, answer.status_code)
            assert answer.json()["error"] == "invalid_request"
            assert "script" not in answer.text.lower()
        # a repeated or empty one is refused too
        assert client.get(f"{path}?project=anomaly_demo&project=fraud_demo").status_code == 422


def test_an_unknown_case_name_is_a_404_like_every_other_id_and_a_wrong_shape_a_422(
    client: TestClient,
) -> None:
    assert client.get("/api/cases/nowhere").status_code == 404
    assert client.get("/api/cases/nowhere").json()["error"] == "not_found"
    for bad in ("Nowhere", "case-1", "a" * 40, "%3Cimg%3E", "anomaly.json"):
        assert client.get(f"/api/cases/{bad}").status_code in (404, 422)
    assert client.get("/api/cases/Nowhere").status_code == 422
    assert client.get("/api/cases/case-1").status_code == 422
    assert client.get("/api/cases/anomaly_demo").status_code == 200
