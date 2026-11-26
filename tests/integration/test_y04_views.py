"""Y04-S1: the read-only views, built and served by the real backend over a fixture project.

The fixture project is the Y02 one (`test_y02_read_api.py`'s `world`: released candidates, permits, a
revoked one, prediction records with canary strings, jobs, a budget, the kill switch set, a drift
report, an A/B plan, a Model Card, raw-data files on disk). Here:

* `console-check` (type check, lint, Vitest, build, API drift, bundle scan) passes on a copy of `console/`
  with no registry reachable, and the bundle contains the views;
* the built `dist/` is served by `create_app(root, static_dir=dist)`: the shell loads with the CSP and
  names no external origin;
* every API route the views call (parsed from `console/src/api/client.ts`) exists in the OpenAPI document
  the backend publishes, with a 200 JSON response, the real answer of that route validates against its
  response schema, and the views call exactly the read routes the backend has;
* with no login (ADR-0073) each of those routes answers 200 to any client, with the same shape and no cookie;
* the views are run (Vitest, jsdom) on the REAL answers of every route, recorded from the app: the
  runtime guards accept them, every measure states its state (an unmeasured one shows a reason and no
  value or 0), no canary string appears on any screen, and a dishonest answer (a measured value with no
  value; a canary in a dimension) makes the same run fail.

These tests need Node, npm and `console/node_modules` (`make console-setup`); without them they FAIL
with that message (never skip). npm runs on a copy of `console/` in a temp dir with an unreachable
registry; the repository's `console/` and `console/dist` are not touched.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import jsonschema
import pytest
from fastapi.testclient import TestClient

from mlops_factory.console.app import create_app
from mlops_factory.console.security import CSP
from mlops_factory.console.static import validate_dist
from mlops_factory.console.webcheck import ALL_STEPS, CheckReport, offline_env, run_console_check

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"


def _load_y02() -> Any:
    """The Y02 read-API test module, loaded by path (tests are not a package), for its `world` fixture."""
    path = Path(__file__).with_name("test_y02_read_api.py")
    spec = importlib.util.spec_from_file_location("y04_y02_read_api_fixture", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_y02 = _load_y02()
world = _y02.world  # the module-scoped fixture of the Y02 project (re-exported so pytest finds it here)
PORT = _y02.PORT
BASE = _y02.BASE
ORIGIN = _y02.ORIGIN
CANARIES: dict[str, str] = _y02.CANARIES

# the read routes the backend has (everything under /api that is not the console's own: identity and CSRF)
SESSION_PATHS = {"/api/health", "/api/me", "/api/csrf"}
LIST_QUERY = {"limit": 50, "offset": 0}  # the first page, as the views ask for it
# hosts that may appear as inert text in the React bundles (see test_y03_web_build)
INERT_HOSTS = {"www.w3.org", "react.dev", "reactrouter.com", "localhost"}


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y04 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def no_registry_env() -> dict[str, str]:
    env: dict[str, str] = dict(offline_env(os.environ, sys.executable))
    env["npm_config_registry"] = "http://127.0.0.1:9/"
    env["HTTP_PROXY"] = env["HTTPS_PROXY"] = "http://127.0.0.1:9"
    env.pop("Y04_LIVE_FIXTURES", None)
    return env


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, CheckReport]]:
    """One full `console-check` on a copy of the console (node_modules shared, no registry)."""
    require_toolchain()
    copy = tmp_path_factory.mktemp("y04") / "console"
    shutil.copytree(CONSOLE, copy, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (copy / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    lock_before = (copy / "package-lock.json").read_bytes()
    report = run_console_check(copy, env=no_registry_env(), timeout_s=300)
    assert (copy / "package-lock.json").read_bytes() == lock_before, "console-check touched the lockfile"
    yield copy, report


@pytest.fixture(scope="module")
def app(built: tuple[Path, CheckReport], world: Any) -> Iterator[Any]:
    copy, report = built
    assert report.ok, "the build did not pass; see test_console_check_passes_on_the_views"
    application = create_app(world.paths.root, port=PORT, static_dir=copy / "dist")
    yield application
    application.state.console.close()


@pytest.fixture(scope="module")
def human(app: Any) -> Iterator[TestClient]:
    """A client of the console. There is no login (ADR-0073): the name is kept for the tests that compare it
    with a second, fresh client to show that what a read returns does not depend on who asks."""
    with TestClient(app, base_url=BASE, raise_server_exceptions=False) as client:
        yield client


# ----------------------------------------------------------------------------- the routes the views call


def frontend_paths() -> set[str]:
    """The documented paths the typed client calls (`get`, `getAt` or `send("get", ...)` with a path)."""
    text = (CONSOLE / "src" / "api" / "client.ts").read_text(encoding="utf-8")
    paths = set(re.findall(r"(?:\bget(?:At)?\(|\bsend\(\s*\"get\",)\s*\"(/api/[a-z0-9/{}\-]+)\"", text))
    assert len(paths) >= 15, paths
    return paths


def openapi_get_paths(application: Any) -> dict[str, dict[str, Any]]:
    doc = application.openapi()
    return {p: ops["get"] for p, ops in doc["paths"].items() if "get" in ops}


def takes_page(op: dict[str, Any]) -> bool:
    return any(p["name"] == "limit" for p in op.get("parameters", []))


def sample(client: TestClient, world: Any, path: str) -> tuple[str, int]:
    """The concrete path of a route and the status a GET of it must answer.

    The Y18 detail routes are addressed by an id: Y02's helper gives a real id where the Y02 world has one
    (200) and an id of the right shape that names nothing for a pipeline workflow and an improvement request
    (404: this world has none; those two are probed with real ids by the Y18 tests). The Y04 views call only
    the routes without an id and the candidate's."""
    if "{digest}" in path:  # as before Y18: the first candidate (the recorded key names the same one)
        return path.replace("{digest}", world.candidates[0]), 200
    return _y02.by_id_sample(client, world, path)


def test_console_check_passes_on_the_views(built: tuple[Path, CheckReport]) -> None:
    copy, report = built
    detail = "\n".join(f"{s.name}: {s.status}\n{s.tail}" for s in report.steps)
    assert report.ok, f"reason={report.reason} {report.message}\n{detail}"
    assert [s.name for s in report.steps] == list(ALL_STEPS)
    assert all(s.status == "passed" and s.exit_code == 0 for s in report.steps), detail
    dist = copy / "dist"
    assert validate_dist(dist) == []
    bundle = "".join(p.read_text(encoding="utf-8") for p in (dist / "assets").glob("*.js"))
    # the Y04 views are in the bundle (not only the Y03 scaffold) and the Y05 ones are not
    for marker in (
        "Routes: Blue/Green slots and route generation",
        "Kill switch, read now",
        "Counts, latency and errors",
        "Review queue",
        "Jobs",
        "/api/kill-switch",
        "/api/ledger/jobs",
        "/api/releases/permits",
        "refetchInterval",
    ):
        assert marker in bundle, marker
    assert "Not implemented yet: this view is planned in task Y04" not in bundle


def test_the_shell_loads_with_the_csp_and_names_no_external_origin(
    app: Any, built: tuple[Path, CheckReport]
) -> None:
    dist = built[0] / "dist"
    with TestClient(app, base_url=BASE, raise_server_exceptions=False) as anonymous:
        response = anonymous.get("/")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/html")
        assert response.headers["content-security-policy"] == CSP
        assert "default-src 'self'" in CSP
        assert "set-cookie" not in response.headers
        html = response.text
        assert html == (dist / "index.html").read_text(encoding="utf-8")
        refs = re.findall(r"""(?:src|href)\s*=\s*["']([^"']+)["']""", html)
        assert refs and all(r.startswith("/") and not r.startswith("//") for r in refs), refs
        assert not re.search(
            r"<style\b|\sstyle\s*=|\son[a-z]+\s*=|<script(?![^>]*\ssrc=)", html, re.IGNORECASE
        )
        for ref in refs:
            asset = anonymous.get(ref)
            assert asset.status_code == 200, ref
            assert asset.headers["content-security-policy"] == CSP, ref
            if ref.endswith((".js", ".css")):
                text = asset.text
                hosts = {
                    m.split("/")[2].split(":")[0]
                    for m in re.findall(r"(?:https?|wss?)://[^\s\"'`)<>\\]+", text)
                }
                assert hosts <= INERT_HOSTS, (ref, sorted(hosts - INERT_HOSTS))
        assert validate_dist(dist) == []


def test_every_route_the_views_call_exists_with_a_matching_response_shape(
    app: Any, human: TestClient, world: Any
) -> None:
    called = frontend_paths()
    documented = openapi_get_paths(app)
    # the frontend calls only documented GET routes ...
    assert called <= set(documented), sorted(called - set(documented))
    # ... and every read route of the backend (everything but identity and CSRF) is called by a view
    read_routes = {p for p in documented if p not in SESSION_PATHS}
    assert called - SESSION_PATHS == read_routes, {
        "never called": sorted(read_routes - called),
        "not read routes": sorted(called - SESSION_PATHS - read_routes),
    }
    doc = app.openapi()
    for path in sorted(called):
        op = documented[path]
        ok = op["responses"].get("200")
        assert ok is not None, path
        schema = ok["content"]["application/json"]["schema"]
        url, expected = sample(human, world, path)
        response = human.get(url, params=LIST_QUERY if takes_page(op) else None)
        assert response.status_code == expected, (path, response.status_code, response.text[:200])
        if expected != 200:
            continue  # an id that names nothing in this world: the shape was accepted, nothing was found
        assert response.headers["content-type"].startswith("application/json"), path
        # the real answer validates against the schema the typed client was generated from
        jsonschema.Draft202012Validator({"components": doc["components"], **schema}).validate(response.json())
    # the typed client is generated from the same document the backend publishes now
    snapshot = json.loads((CONSOLE / "openapi.json").read_text(encoding="utf-8"))
    assert snapshot == doc, "console/openapi.json is not the backend's OpenAPI document (run gen:api)"


def test_every_route_the_views_call_answers_any_client_with_no_login(
    app: Any, human: TestClient, world: Any
) -> None:
    """A read needs no login and sets no cookie (ADR-0072, ADR-0073); no raw data is in the answer."""
    doc = app.openapi()
    documented = openapi_get_paths(app)
    with TestClient(app, base_url=BASE, raise_server_exceptions=False) as anonymous:
        variants: list[dict[str, str]] = [{}, dict(ORIGIN)]
        for path in sorted(frontend_paths() - SESSION_PATHS):
            url, expected = sample(human, world, path)
            for headers in variants:
                params = LIST_QUERY if takes_page(documented[path]) else None
                response = anonymous.get(url, headers=headers, params=params)
                assert response.status_code == expected, (path, response.status_code)
                if expected != 200:
                    continue
                assert response.headers["cache-control"] == "no-store", path
                assert "set-cookie" not in response.headers, path
                body = response.text
                assert not any(c in body for c in CANARIES.values()), path
                schema = documented[path]["responses"]["200"]["content"]["application/json"]["schema"]
                jsonschema.Draft202012Validator({"components": doc["components"], **schema}).validate(
                    response.json()
                )
            if expected != 200:
                continue
            same = human.get(url, params=params)
            assert set(same.json()) == set(response.json()), path  # the same fields for every client
        # no session: `/api/me` says who operations run as (or why nobody); `/api/csrf` answers anyone
        me = anonymous.get("/api/me").json()
        assert "authenticated" not in me and set(me) >= {
            "can_operate",
            "actor_id",
            "role",
            "read_only",
            "reason",
        }
        assert me["read_only"] is not me["can_operate"]
        csrf = anonymous.get("/api/csrf")
        assert csrf.status_code == 200 and csrf.json()["header"] == "X-CSRF-Token"
        assert "httponly" in csrf.headers["set-cookie"].lower()
        assert anonymous.get("/api/session").status_code == 404


# ----------------------------------------------------------------------------- the views on real answers


def walk_measures(node: Any) -> Iterator[dict[str, Any]]:
    if isinstance(node, dict):
        if {"metric", "state", "source_ids"} <= node.keys():
            yield node
        for value in node.values():
            yield from walk_measures(value)
    elif isinstance(node, list):
        for value in node:
            yield from walk_measures(value)


PAGE_TWO = {"limit": 2, "offset": 2}
PAGINATED = ("/api/ledger/jobs", "/api/candidates")


def plant_a_refused_candidate(world: Any) -> str:
    """A candidate document whose bytes do not match its digest (the real read model refuses it).

    It is a copy of the first candidate under another name, so the document is valid JSON but its
    SHA-256 is not the digest in its file name: the API lists it with `integrity: digest_mismatch` and
    every value refused. Added to the project of this test module only.
    """
    docs = world.paths.lineage / "docs"
    source = next(
        d / f"{world.candidates[0].removeprefix('sha256:')}.json"
        for d in (docs / "candidate-v1", docs / "candidate-v2")
        if (d / f"{world.candidates[0].removeprefix('sha256:')}.json").is_file()
    )
    forged = "ab" * 32
    (source.parent / f"{forged}.json").write_bytes(source.read_bytes())
    return f"sha256:{forged}"


def record(human: TestClient, world: Any, application: Any) -> dict[str, Any]:
    """Every answer the views ask for, from the real app: `GET /api/x` -> {status, body}."""
    documented = openapi_get_paths(application)
    routes: dict[str, Any] = {}
    me = human.get("/api/me")
    routes["GET /api/me"] = {"status": me.status_code, "body": me.json()}
    for path in sorted(frontend_paths() - SESSION_PATHS):
        url, expected = sample(human, world, path)
        answer = human.get(url, params=LIST_QUERY if takes_page(documented[path]) else None)
        assert answer.status_code == expected, (path, answer.status_code)
        if expected != 200:
            continue  # nothing to record: the views of Y04 do not call a route whose id names nothing here
        key = f"GET {path}".replace("{digest}", world.candidates[0])
        routes[key] = {"status": answer.status_code, "body": answer.json()}
    # the second page of every paginated list the views page through (as the pager asks for it)
    for path in PAGINATED:
        answer = human.get(path, params=PAGE_TWO)
        assert answer.status_code == 200, (path, answer.status_code)
        routes[f"GET {path}?limit=2&offset=2"] = {"status": 200, "body": answer.json()}
    canaries = sorted({*CANARIES.values(), *world.tokens.values()})
    return {"routes": routes, "canaries": canaries, "candidate": world.candidates[0]}


@pytest.fixture(scope="module")
def forged(world: Any) -> str:
    return plant_a_refused_candidate(world)


@pytest.fixture(scope="module")
def recorded(human: TestClient, world: Any, app: Any, forged: str) -> dict[str, Any]:
    return record(human, world, app)


def run_live(copy: Path, recording: dict[str, Any], tmp: Path) -> dict[str, Any]:
    """Run `src/live.test.tsx` (Vitest, jsdom) on the recorded answers; return the JSON report + exit code."""
    tmp.mkdir(parents=True, exist_ok=True)
    fixtures = tmp / "recorded.json"
    fixtures.write_text(json.dumps(recording), encoding="utf-8")
    out = tmp / "report.json"
    env = no_registry_env()
    env["Y04_LIVE_FIXTURES"] = str(fixtures)
    run = subprocess.run(
        [
            "npx",
            "--no-install",
            "vitest",
            "run",
            "src/live.test.tsx",
            "--reporter=json",
            f"--outputFile={out}",
        ],
        cwd=copy,
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert out.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-600:]}"
    report: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    report["exit_code"] = run.returncode
    return report


def test_the_recorded_answers_exercise_every_case_the_views_must_handle(recorded: dict[str, Any]) -> None:
    measures = [m for r in recorded["routes"].values() for m in walk_measures(r["body"])]
    states = {m["state"] for m in measures}
    assert {"measured", "not_measured"} <= states, states
    # an unmeasured value of the real fixture carries a reason and no value (the views must show both)
    unmeasured = [m for m in measures if m["state"] != "measured"]
    assert unmeasured and all(m["value"] is None and m["reason"] for m in unmeasured)
    # a refused measure and a refused candidate are in the recorded set (the views must show them)
    assert any(m["state"] == "refused" and m["value"] is None and m["reason"] for m in measures)
    first = recorded["routes"]["GET /api/candidates"]["body"]
    assert any(i["integrity"] == "digest_mismatch" for i in first["items"])
    # the second page of the paginated lists is a real, different page
    for path in PAGINATED:
        one = recorded["routes"][f"GET {path}"]["body"]
        two = recorded["routes"][f"GET {path}?limit=2&offset=2"]["body"]
        assert two["offset"] == 2 and two["limit"] == 2 and two["items"], path
        assert two["total"]["value"] == one["total"]["value"] > 2, path
        key = "candidate" if path == "/api/candidates" else "id"
        assert not {i[key] for i in two["items"]} & {i[key] for i in one["items"][:2]}, path
    cases = recorded["routes"]["GET /api/cases"]["body"]
    assert len(cases["items"]) == 6
    jobs = recorded["routes"]["GET /api/ledger/jobs"]["body"]
    assert len(jobs["items"]) == 3
    kill = recorded["routes"]["GET /api/kill-switch"]["body"]
    assert kill["kill_switch"]["value"] == "set"
    assert len(recorded["canaries"]) >= len(CANARIES)


def test_the_views_render_the_real_answers_with_every_state_explicit(
    built: tuple[Path, CheckReport], recorded: dict[str, Any], tmp_path: Path
) -> None:
    copy, _ = built
    report = run_live(copy, recorded, tmp_path / "live")
    results = [t for suite in report["testResults"] for t in suite["assertionResults"]]
    summary = [(t["fullName"], t["status"]) for t in results]
    assert results and report["numTotalTests"] == len(results)
    assert report["numPendingTests"] == 0, f"a live test was skipped: {summary}"
    assert report["numFailedTests"] == 0 and report["exit_code"] == 0, summary
    assert report["numPassedTests"] == report["numTotalTests"] >= 15
    names = " | ".join(t["fullName"] for t in results)
    for expected in (
        "the answers pass the guards and every measure states its state",
        "no canary string",
        "shows each recorded candidate as a digest",
        "one row per recorded job",
        "shows every case the API listed",
        "shows the recorded candidate",
        "shows the recorded state",
        "second page of the jobs list",
        "second page of the candidates list",
        "a refused candidate and its refused measures are shown",
    ):
        assert expected in names, expected


def tamper(recording: dict[str, Any], change: Any) -> dict[str, Any]:
    changed: dict[str, Any] = json.loads(json.dumps(recording))
    change(changed)
    return changed


def test_the_live_check_fails_on_a_measure_that_claims_a_value_it_does_not_have(
    built: tuple[Path, CheckReport], recorded: dict[str, Any], tmp_path: Path
) -> None:
    def break_measure(rec: dict[str, Any]) -> None:
        unmeasured = next(
            m
            for m in walk_measures(rec["routes"]["GET /api/overview"]["body"])
            if m["state"] == "not_measured"
        )
        unmeasured["value"] = 0  # a 0 for nothing: the guards must refuse this answer

    report = run_live(built[0], tamper(recorded, break_measure), tmp_path / "bad")
    failed = [
        t["fullName"] for s in report["testResults"] for t in s["assertionResults"] if t["status"] == "failed"
    ]
    assert report["exit_code"] != 0 and failed, "a dishonest measure was accepted by the views"
    assert any("/: the answers pass the guards" in name for name in failed), failed


def test_the_live_check_fails_when_a_canary_reaches_the_screen(
    built: tuple[Path, CheckReport], recorded: dict[str, Any], tmp_path: Path
) -> None:
    canary = CANARIES["sms"]

    def leak(rec: dict[str, Any]) -> None:
        row = rec["routes"]["GET /api/ledger/jobs"]["body"]["items"][0]
        row["dimensions"]["job"] = canary  # raw text that slipped into a dimension

    report = run_live(built[0], tamper(recorded, leak), tmp_path / "leak")
    failed = [
        t["fullName"] for s in report["testResults"] for t in s["assertionResults"] if t["status"] == "failed"
    ]
    assert report["exit_code"] != 0
    assert any("/ledger: no canary string" in name for name in failed), failed
