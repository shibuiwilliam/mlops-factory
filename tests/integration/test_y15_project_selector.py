"""Y15-S1 (integration): the Project and Model selector of the console against the real backend.

The project is the one `factory console-e2e` builds (`console.e2echeck.build_fixture_project`; its
candidates are of the case `anomaly`). It is served by the real console (`create_app`) and:

* the real answers of every read route the client calls are RECORDED under five selections: none, the case
  of the candidates, another case (so it has no candidate), a model of the first case, and another model of
  it; each answer is the one the backend gives to the request the console builds (a route that the console
  reads without a selection, such as the kill switch, only without one);
* the Vitest file `src/projectSelectorLive.test.tsx` is run on them, asserted by name to pass: the typed
  client accepts every real answer (and each answer's `scope` is what was asked), every screen opened on an
  address with the selection shows the notes that the recorded `scope`s say (and none without a selection),
  the Models table has exactly the recorded rows, and a selection made in the page is read under the new
  selection;
* every request the screens made is REPLAYED against the real backend: never a refusal, and each answer's
  `scope` echoes the request (`project`, `model`);
* the backend still refuses what the UI never sends (an unknown project, a model of another project, a model
  with no project, a repeated parameter): the console's fallback and the backend's closed vocabulary say the
  same thing;
* the run is not vacuous: an answer without its `scope` makes the same Vitest run fail, and so does a
  request that the recording does not have.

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
from urllib.parse import parse_qs, urlsplit

import pytest
from fastapi.testclient import TestClient

from mlops_factory.console import e2echeck as e2e
from mlops_factory.console.app import create_app
from mlops_factory.console.readmodels.dashboard import ReadModels
from mlops_factory.console.readmodels.scope import ROUTE_CLASSES
from mlops_factory.console.readmodels.vocab import CASE_MODELS
from mlops_factory.console.screens_generated import NAV_PATHS
from mlops_factory.console.webcheck import offline_env

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
PORT = 8300
BASE = f"http://127.0.0.1:{PORT}"
PAGE = {"limit": 50, "offset": 0}
# the reads the console makes without a selection (one flag for the whole factory; who the operations run as)
NO_SELECTION_SENT = {"/api/kill-switch", "/api/me", "/api/csrf", "/api/health"}


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y15 tests need the frontend toolchain, not a skip: "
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


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Iterator[e2e.FixtureProject]:
    from mlops_factory.testing.kits.approval import shared_template

    built = e2e.build_fixture_project(
        tmp_path_factory.mktemp("y15-world"), template=shared_template(tmp_path_factory), kill_switch=False
    )
    try:
        yield built
    finally:
        built.close()


@pytest.fixture(scope="module")
def client(project: e2e.FixtureProject) -> Iterator[TestClient]:
    app = create_app(project.root, port=PORT, default_static=False)
    app.state.read_models = ReadModels(project.paths, ttl_s=1e9)
    try:
        with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
            yield c
    finally:
        app.state.console.close()


def frontend_get_paths() -> list[str]:
    text = (CONSOLE / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    paths = sorted(
        set(re.findall(r"(?:\bget(?:At)?\(|\bsend\(\s*\"get\",)\s*\"(/api/[a-z0-9/{}\-]+)\"", text))
    )
    assert len(paths) >= 15, paths
    return paths


def takes_page(client: TestClient, path: str) -> bool:
    op = client.app.openapi()["paths"][path]["get"]  # type: ignore[attr-defined]
    return any(p["name"] == "limit" for p in op.get("parameters", []))


def key_of(path: str, project: str | None, model: str | None) -> str:
    return f"GET {path}|{project or ''}|{model or ''}"


def selections_of(client: TestClient) -> list[dict[str, str | None]]:
    """None, the case of the real candidates, another case, a model of it, and another model of it."""
    items = client.get("/api/candidates", params={"limit": 100}).json()["items"]
    verified = [i for i in items if i["integrity"] == "verified" and i["case"] and i["model_id"]]
    assert verified, "the fixture project has no verified candidate"
    case, model = verified[0]["case"], verified[0]["model_id"]
    assert model in CASE_MODELS[case], (case, model)
    other_model = next(m for m in CASE_MODELS[case] if m != model)
    other_case = next(c for c in CASE_MODELS if c != case)
    return [
        {"project": None, "model": None},
        {"project": case, "model": None},
        {"project": other_case, "model": None},
        {"project": case, "model": model},
        {"project": case, "model": other_model},
    ]


def by_id_paths(client: TestClient, project: e2e.FixtureProject) -> dict[str, str]:
    """The concrete path of every route of the `by_id` class (a candidate's, and the six detail routes of
    Y18), with one real id each. What is exempt from "carries a scope" is exactly these paths, derived from
    `ROUTE_CLASSES`."""
    job = client.get("/api/ledger/jobs", params={"limit": 1}).json()["items"][0]["dimensions"]["job_id"]
    ids = {
        "{digest}": project.candidates[0],
        "{case}": next(iter(CASE_MODELS)),
        "{release}": project.release_id,
        "{permit}": next(iter(project.permits.values())),
        "{workflow}": "pipeline-anomaly_demo-0000000007-0000000007-000000007",
        "{run}": project.quick_run,
        "{experiment}": project.tracking_experiment,
        "{mlrun}": project.tracking_run,
        "{report}": project.reports[0],  # (Y33)
        "{request}": "req-y07-forecast",
        "{loop}": "exploop-req-y07-forecast-1",  # (Y34)
        "{job}": job,
    }
    out: dict[str, str] = {}
    for template, kind in ROUTE_CLASSES.items():
        if kind != "by_id":
            continue
        concrete = template
        for placeholder, value in ids.items():
            concrete = concrete.replace(placeholder, value)
        assert "{" not in concrete, template  # a by_id route with an id this test cannot name is a failure
        out[template] = concrete
    return out


def record_real_answers(client: TestClient, project: e2e.FixtureProject) -> dict[str, Any]:
    selections = selections_of(client)
    by_id = by_id_paths(client, project)
    answers: dict[str, Any] = {}
    for path in frontend_get_paths():
        if path == "/api/csrf":
            continue
        kind = ROUTE_CLASSES[path]
        concrete = by_id.get(path, path)
        for sel in selections:
            if (path in NO_SELECTION_SENT or kind == "by_id") and (sel["project"] or sel["model"]):
                continue
            params: dict[str, Any] = dict(PAGE) if takes_page(client, path) else {}
            params.update(
                {
                    k: v
                    for k, v in sel.items()
                    if v is not None and path not in NO_SELECTION_SENT and kind != "by_id"
                }
            )
            answer = client.get(concrete, params=params)
            assert answer.status_code == 200, (path, sel, answer.status_code, answer.text[:200])
            answers[key_of(concrete, sel["project"], sel["model"])] = {"status": 200, "body": answer.json()}
    secrets = sorted({v for v in project.secrets().values() if len(v) >= 6})
    blob = json.dumps(answers)
    assert not [s for s in secrets if s in blob and not s.startswith(("/Users/", "Traceback"))], (
        "a canary in a recorded answer"
    )
    return {
        "selections": selections,
        "answers": answers,
        "canaries": secrets,
        "by_id": sorted(by_id.values()),
    }


def run_live(recording: dict[str, Any], tmp: Path) -> tuple[dict[str, Any], Path]:
    tmp.mkdir(parents=True, exist_ok=True)
    fixtures = tmp / "recorded.json"
    fixtures.write_text(json.dumps(recording), encoding="utf-8")
    requests_out = tmp / "requests.json"
    report_out = tmp / "report.json"
    env = offline()
    env["Y15_LIVE_FIXTURES"] = str(fixtures)
    env["Y15_REQUESTS_OUT"] = str(requests_out)
    run = subprocess.run(
        [
            "npx",
            "--no-install",
            "vitest",
            "run",
            "--reporter=json",
            f"--outputFile={report_out}",
            "src/projectSelectorLive.test.tsx",
        ],
        cwd=CONSOLE,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert report_out.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-800:]}"
    report = json.loads(report_out.read_text(encoding="utf-8"))
    report["exit_code"] = run.returncode
    report["tests"] = [t for s in report["testResults"] for t in s["assertionResults"]]
    return report, requests_out


@pytest.fixture(scope="module")
def recording(client: TestClient, project: e2e.FixtureProject) -> dict[str, Any]:
    return record_real_answers(client, project)


def test_the_recorded_answers_say_what_the_selection_did(recording: dict[str, Any]) -> None:
    """The recording is not vacuous: real answers hold filtered and global scopes that echo the selection."""
    seen: dict[str, set[str]] = {}
    for key, value in recording["answers"].items():
        path, project, model = key.removeprefix("GET ").split("|")
        scope = value["body"].get("scope")
        if path in recording["by_id"] or path in {"/api/me", "/api/health"}:
            assert scope is None, "a resource by id, and who is operating, say nothing about a project"
            continue
        assert scope is not None, key
        assert scope["project"] == (project or None), key
        assert scope["model"] == (model or None), key
        seen.setdefault(scope["applied"], set()).add(path)
        if path in (
            "/api/overview",
            "/api/ledger/budget",
            "/api/kill-switch",
            "/api/quick",
            "/api/tracking",
            "/api/tracking/models",
            "/api/tracking/server",  # Y41
            "/api/temporal/server",  # Y42
            "/api/activity/now",  # Y39
            "/api/tracking/runs",
            "/api/data/manifests",
            "/api/data/cards",
            "/api/data/runs",
            "/api/activity",  # Y37: every recorded run of the factory, and the two Overview counts
            "/api/activity/recent",
        ):
            assert scope["applied"] == "global", key
        elif not project:
            assert scope["applied"] == "none", key
        else:
            assert scope["applied"] in {"filtered", "partial"}, key
    assert {"none", "filtered", "global"} <= set(seen), seen
    # five selections of a project filter really change an answer: the other case has no candidate
    case = recording["selections"][1]["project"]
    other = recording["selections"][2]["project"]
    candidates = recording["answers"]
    assert candidates[key_of("/api/candidates", None, None)]["body"]["items"]
    assert candidates[key_of("/api/candidates", case, None)]["body"]["items"]
    assert candidates[key_of("/api/candidates", other, None)]["body"]["items"] == []


def test_the_screens_show_the_real_answers_under_every_selection_and_the_requests_they_made_are_accepted(
    client: TestClient, recording: dict[str, Any], tmp_path: Path
) -> None:
    require_toolchain()
    report, requests_out = run_live(recording, tmp_path / "live")
    failed = [
        (t["fullName"], (t["failureMessages"] or [""])[0][:700])
        for t in report["tests"]
        if t["status"] != "passed"
    ]
    assert failed == [], failed
    assert report["exit_code"] == 0
    names = [t["fullName"] for t in report["tests"]]
    for title in (
        "the client accepts every real answer under every selection, and each scope echoes what was asked",
        "the Models table shows exactly the candidates of the recorded answer, under every selection",
        "a selection made in the page is read under the new selection, and All projects reads without one",
        "writes the requests of the screens for the backend to replay",
    ):
        assert any(title in n for n in names), title
    # every screen under every selection ran (the declared views x 5 selections), none skipped
    screens = [n for n in names if "opened with the selection" in n]
    assert len(screens) == len(NAV_PATHS) * len(recording["selections"]), len(screens)

    sent = json.loads(requests_out.read_text(encoding="utf-8"))
    assert len(sent) > 20
    with_project = [u for u in sent if "project=" in u]
    assert with_project and any("model=" in u for u in with_project)
    for url in sent:
        answer = client.get(url)
        assert answer.status_code == 200, (url, answer.status_code, answer.text[:300])
        query = parse_qs(urlsplit(url).query)
        scope = answer.json().get("scope")
        if urlsplit(url).path in recording["by_id"] or urlsplit(url).path in {
            "/api/me",
            "/api/health",
        }:
            assert "project" not in query
            continue
        assert scope is not None, url
        assert scope["project"] == (query.get("project") or [None])[0], url
        assert scope["model"] == (query.get("model") or [None])[0], url
    # the kill switch, who the operations run as and a candidate by id never carried a selection
    for url in sent:
        path = urlsplit(url).path
        if path in NO_SELECTION_SENT or path in recording["by_id"]:
            assert "?" not in url or "project" not in url, url


@pytest.mark.parametrize(
    "query",
    [
        "project=nowhere",
        "project=fraud_demo&project=anomaly_demo",
        "model=iforest",
        "project=fraud_demo&model=iforest",
        "project=fraud_demo&model=xgboost&model=lightgbm",
    ],
)
def test_the_backend_refuses_what_the_console_falls_back_from_and_never_sends(
    client: TestClient, query: str
) -> None:
    """The unusable addresses of the unit tests are exactly what the closed vocabulary refuses (422)."""
    for path in ("/api/candidates", "/api/releases", "/api/overview", "/api/cases"):
        answer = client.get(f"{path}?{query}")
        assert answer.status_code == 422, (path, query, answer.status_code)
    # a value the UI would have sent after falling back is accepted
    assert client.get("/api/candidates?project=fraud_demo").status_code == 200
    assert client.get("/api/candidates").status_code == 200


def test_an_answer_without_its_scope_makes_the_live_run_fail(
    recording: dict[str, Any], tmp_path: Path
) -> None:
    """The live run is not vacuous: an answer of the shape before Y14 is not accepted by the typed client."""
    require_toolchain()
    broken = json.loads(json.dumps(recording))
    case = broken["selections"][1]["project"]
    del broken["answers"][key_of("/api/candidates", case, None)]["body"]["scope"]
    report, _out = run_live(broken, tmp_path / "bad")
    failed = [t["fullName"] for t in report["tests"] if t["status"] == "failed"]
    assert report["exit_code"] != 0
    assert any("the client accepts every real answer under every selection" in n for n in failed), failed


def test_a_request_the_recording_does_not_have_makes_the_live_run_fail(
    recording: dict[str, Any], tmp_path: Path
) -> None:
    """The recording is the whole contract: a request it does not have fails the run (no silent default)."""
    require_toolchain()
    short = json.loads(json.dumps(recording))
    case = short["selections"][1]["project"]
    del short["answers"][key_of("/api/inference", case, None)]
    report, _out = run_live(short, tmp_path / "short")
    failed = [t["fullName"] for t in report["tests"] if t["status"] == "failed"]
    assert report["exit_code"] != 0
    assert any(
        "opened with the selection" in n or "the client accepts every real answer" in n for n in failed
    ), failed
