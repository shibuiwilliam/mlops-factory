"""Y07-S2: every endpoint and every screen of the console, over real HTTP and in a real browser.

The stack is the one `factory console-e2e` builds (`console.e2echeck`): a fixture project with CANARY
strings (fake raw SMS text, image bytes, customer history, evaluation labels, a secret, job payloads,
model outputs, a kill-switch reason) and HOSTILE strings (`<img onerror>`, `<script>` ...) planted where
such data could live, the frontend built from `console/`, and `factory console serve` as its own
process. Requests are plain HTTP over a socket with exactly the headers the test chooses (a hostile Host
or Origin is not something a browser lets a page send); the screens are rendered by chromium.

What is checked:

* COVERAGE. Every route of the application (found in the app object AND in its served OpenAPI document,
  plus the one route that is hidden from that document) has an entry in `COVERAGE`, and every entry is a
  route. A route added without a probe fails `test_every_route_is_covered`.
* NOTHING SECRET. For every route, as a stranger (no CSRF value: there is no login, ADR-0073) and as a page of
  the console (the CSRF value fetched), with valid and invalid queries, paths and bodies: no canary, no actor
  token (right or wrong), no hostile markup, no project path, no traceback in a body, a header or a
  cookie. The
  console's own log holds none either. Every screen as the browser rendered it (text and DOM, attribute values
  included) is scanned the same way (those browser tests run the specs of `console/e2e`).
* HOSTILE DATA IS TEXT. What was planted as markup comes out as a `text-sha256:` marker or not at all;
  the browser ran no script from the data, made no element from it, asked no other origin and reported
  no CSP violation.
* CSRF, ORIGIN, HOST, CORS. Every write route refuses: no Origin, a foreign or `null` Origin, a cross-site
  fetch, a missing, wrong, header-only, cookie-only or foreign CSRF value, a rebinding Host. A hostile page in
  the browser can neither read the console nor change it. No `Access-Control-*` header exists anywhere.
* NO SUBJECT, NO WRITE. A console that cannot resolve an operating subject (several human actors, no `--as`)
  refuses every write with a valid Origin and CSRF value and nothing changes in the ledger; `--as` an agent
  or a service actor does not start; a subject whose token was rotated stops writing.

Limits, stated: one operating system and one browser engine (chromium); the fixture is synthetic; the
scan looks for the strings that were planted and for shapes (tokens, paths, markup), not for every
conceivable leak. `Y07_CONSOLE_DIR` points the tests at another copy of `console/` (a pre-release check
of a patched lockfile); it is honoured only for the repository's `console/` or a directory under a temp
root, and the directory used is printed."""

from __future__ import annotations

import base64
import http.client
import json
import os
import re
import socket
import sqlite3
import sys
import time
import urllib.parse
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from fastapi.routing import APIRoute
from starlette.routing import Mount

from mlops_factory.console import e2echeck as e2e
from mlops_factory.console.app import create_app
from mlops_factory.console.routes import operation_routers

ROOT = Path(__file__).resolve().parents[2]
CONSOLE, CONSOLE_NOTE = e2e.console_dir_from_env(os.environ)
print(CONSOLE_NOTE, file=sys.stderr)  # (shown with `-s`, and in the captured output of a failure)
# Under `--dist loadgroup` this mark keeps the module on one worker. Under the default distribution (`-n
# 4`) its tests are spread over workers and each worker builds its OWN stack (a few seconds of setup),
# so a test must not rely on traffic made by another test.
pytestmark = pytest.mark.xdist_group("y07-security")
LOOPBACK = "127.0.0.1"
EVIL_ORIGIN = "http://evil.test"
WRONG_TOKEN = "fct_wrong-token-0123456789abcdefghijkl"
MARKER = re.compile(r"text-sha256:[0-9a-f]{16}")
# markup the tests send (a query value, a body field); not the planted markup of the fixture project
REQUEST_MARKUP = {
    "script": "<script>window.__xss_request=1</script>",
    "img": '<img src=x onerror="window.__xss_request=1">',
}


# ----------------------------------------------------------------------------- the stack


@dataclass
class Stack:
    project: e2e.FixtureProject
    console: e2e.ConsoleProcess
    work: Path
    human_log: list[str] = field(default_factory=list)

    @property
    def port(self) -> int:
        return int(self.console.port)

    def forbidden(self, *, log: bool = False) -> dict[str, str]:
        """Everything that must appear nowhere: canaries, tokens (right and wrong), hostile markup, the
        path.

        The markup this test SENDS (`REQUEST_*`) must not be echoed in a response; it is in the server's
        log, which records the request line, so the log scan leaves it out. The markup that was PLANTED in
        the
        project is forbidden in the log too."""
        out: dict[str, str] = dict(self.project.secrets())
        if not log:
            out.update({f"request:{k}": v for k, v in REQUEST_MARKUP.items()})
        out["token:wrong"] = WRONG_TOKEN
        out.update({f"hostile:{k}": v for k, v in e2e.HOSTILE.items()})
        out["path:work"] = str(self.work)
        out["generic:sqlite"] = "sqlite3."
        return out


def toolchain_or_fail() -> e2e.Toolchain:
    result = e2e.check_toolchain(CONSOLE, dict(os.environ))
    assert isinstance(result, e2e.Toolchain), (
        f"Y07 needs the browser toolchain, not a skip: reason={result.reason}: {result.text()}"
    )
    return result


@pytest.fixture(scope="module")
def stack(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Stack]:
    from mlops_factory.testing.kits.approval import shared_template

    toolchain_or_fail()
    work = tmp_path_factory.mktemp("y07-sec")
    project: e2e.FixtureProject | None = None
    console: e2e.ConsoleProcess | None = None
    try:
        built = e2e.prepare_stack(
            CONSOLE,
            work,
            base_env=dict(os.environ),
            template=shared_template(tmp_path_factory),
            kill_switch=True,
        )
        assert not isinstance(built, e2e.Refusal), built.text()
        project, console = built
        yield Stack(project, console, work)
    finally:
        if console is not None:
            console.stop()
        if project is not None:
            project.close()


# ----------------------------------------------------------------------------- raw HTTP


class Resp(NamedTuple):
    status: int
    headers: dict[str, str]
    cookies: list[str]
    text: str

    def json(self) -> Any:
        return json.loads(self.text)

    def everything(self) -> str:
        """Body, headers and cookies: all that a scan must read."""
        head = "\n".join(f"{k}: {v}" for k, v in self.headers.items())
        return f"{self.text}\n{head}\n" + "\n".join(self.cookies)


def raw(
    port: int,
    method: str,
    path: str,
    *,
    headers: dict[str, str] | None = None,
    body: Any = None,
    host: str | None = None,
) -> Resp:
    """One request over a socket, the Host (and every other header) exactly as given."""
    hdrs = {"Host": host or f"{LOOPBACK}:{port}", **(headers or {})}
    data: bytes | None
    if body is None:
        data = None
    elif isinstance(body, bytes):
        data = body
    else:
        data = json.dumps(body).encode()
        hdrs.setdefault("Content-Type", "application/json")
    conn = http.client.HTTPConnection(LOOPBACK, port, timeout=30)
    try:
        conn.request(method, path, body=data, headers=hdrs)
        response = conn.getresponse()
        text = response.read().decode("utf-8", "replace")
        cookies = response.headers.get_all("Set-Cookie") or []
        plain = {k.lower(): v for k, v in response.getheaders() if k.lower() != "set-cookie"}
        return Resp(response.status, plain, cookies, text)
    finally:
        conn.close()


class Browser:
    """A page of the console: it fetches the CSRF value (the cookie is kept) and makes the requests a
    script in
    a page could make. There is no login (ADR-0073): `who` only names a registered token the scans look
    for."""

    def __init__(self, stack: Stack, who: str = "human") -> None:
        self.stack, self.who, self.port = stack, who, stack.port
        self.token = stack.project.tokens[who]  # never sent anywhere: the console takes none
        self.origin = f"http://{LOOPBACK}:{self.port}"
        r = raw(self.port, "GET", "/api/csrf")
        assert r.status == 200, (r.status, r.text)
        self.set_cookie = r.cookies
        self.cookie = r.cookies[0].split(";", 1)[0]  # `fct_csrf_<port>=<value>`
        self.csrf = r.json()["csrf"]
        assert self.cookie == f"fct_csrf_{self.port}={self.csrf}"

    def get(self, path: str, **kw: Any) -> Resp:
        return raw(self.port, "GET", path, headers={"Cookie": self.cookie, **kw.pop("headers", {})}, **kw)

    def write(
        self,
        method: str,
        path: str,
        body: Any = None,
        *,
        origin: str | None = "own",
        csrf: str | None = "own",
        cookie: bool = True,
        extra: dict[str, str] | None = None,
        host: str | None = None,
    ) -> Resp:
        headers: dict[str, str] = {}
        if cookie:
            headers["Cookie"] = self.cookie
        if origin is not None:
            headers["Origin"] = self.origin if origin == "own" else origin
        if csrf is not None:
            headers["X-CSRF-Token"] = self.csrf if csrf == "own" else csrf
        headers.update(extra or {})
        return raw(self.port, method, path, headers=headers, body=body, host=host)


@pytest.fixture(scope="module")
def human(stack: Stack) -> Browser:
    return Browser(stack, "human")


# ----------------------------------------------------------------------------- the routes and their probes


@dataclass(frozen=True)
class Probe:
    # public (answers 200 to anyone) | read | write
    kind: str
    paths: tuple[str, ...] = ()  # concrete paths for a templated route
    body: Callable[[Stack], dict[str, Any]] | None = None


def _ops_body(op: str) -> Callable[[Stack], dict[str, Any]]:
    """A well-formed request of each operation (there is no token: the console's subject is the actor). Only
    the operations that change nothing when their target does not exist are sent well formed by the sweeps
    (`SAFE_WELL_FORMED`); the rest of the sweeps use bodies the console refuses."""

    def make(stack: Stack) -> dict[str, Any]:
        shapes: dict[str, dict[str, Any]] = {
            "stop": {"request_id": "y07-stop-0001", "reason": "maintenance window"},
            "resume": {"request_id": "y07-resume-0001", "reason": "maintenance is over"},
            "cancel_job": {
                "request_id": "y07-cjob-0001",
                "reason": "no longer needed",
                "job_id": "job-0123456789abcdef",
            },
            "cancel_workflow": {
                "request_id": "y07-cwf-0001",
                "reason": "the stage is stuck",
                "workflow_id": "pipeline-anomaly_demo-0000000001-0000000001-000000001",
            },
            "review_decide": {
                "request_id": "y07-review-0001",
                "item_id": "ri-0123456789abcdef01234567",
                "expected_revision": 0,
                "action": "hold",
                "reason": "unsure",
            },
        }
        return shapes[op]

    return make


OPS: dict[str, str] = {
    "/api/operations/kill-switch/stop": "stop",
    "/api/operations/kill-switch/resume": "resume",
    "/api/operations/jobs/cancel": "cancel_job",
    "/api/operations/workflows/cancel": "cancel_workflow",
    "/api/operations/review/decide": "review_decide",
}
# a well-formed request of these changes nothing (the job and the item do not exist; the kill switch of the
# fixture is already set). `resume` would clear the switch and `cancel_workflow` asks a Temporal that is not
# there (a 503 in the log, which the log check reads as a fault): those are sent with a reason too short
SAFE_WELL_FORMED = ("stop", "cancel_job", "review_decide")
READS: tuple[str, ...] = (
    "/api/overview",
    "/api/cases",
    "/api/candidates",
    "/api/releases",
    "/api/releases/operations",
    "/api/releases/permits",
    "/api/releases/experiments",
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
    "/api/async-jobs",
    "/api/batch-jobs",
    "/api/quick",  # the Quick screens (Y31): the list, and one run (the `by_id` class) below
    "/api/tracking",  # the Tracking screens (Y32): the MLflow lists; an experiment and a run below
    "/api/tracking/runs",
    "/api/tracking/models",
    "/api/tracking/server",  # Y41
    "/api/temporal/server",  # Y42
    "/api/evaluations",  # the Evaluations screens (Y33): the two lists; a report and dev metrics below
    "/api/evaluations/intakes",
    "/api/data/manifests",  # the Data & Reports screen (Y35): three lists
    "/api/data/cards",
    "/api/data/runs",
    "/api/inference/by-candidate",  # the Inference supplement (Y36): breakdowns, job results, explanations
    "/api/inference/by-release",
    "/api/inference/by-backend",
    "/api/inference/job-summary",
    "/api/inference/explanations",
    "/api/activity",  # the Activity screen (Y37): the time series, and the Overview's two counts
    "/api/activity/recent",
    "/api/activity/now",
    # the detail routes (Y18): one resource by its id (the `by_id` class)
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
    "/api/devmetrics/{digest}",
    "/api/development/{loop}",  # (Y34)
)
DETAIL_ROUTES = tuple(path for path in READS if "{" in path)
COVERAGE: dict[tuple[str, str], Probe] = {
    ("GET", "/api/health"): Probe("public"),
    ("HEAD", "/api/health"): Probe("public"),
    ("GET", "/api/me"): Probe("public"),
    ("GET", "/api/csrf"): Probe("public"),
    ("GET", "/api/openapi.json"): Probe("public"),
    ("GET", "/api/candidates/{digest}"): Probe("read"),
    **{("GET", path): Probe("read") for path in READS},
    **{("POST", path): Probe("write", body=_ops_body(op)) for path, op in OPS.items()},
}
# the queries every list route is asked: the first page, the largest page, a middle page, one too large,
# a name the route does not know, and a filter (accepted by some, refused by the rest: both are scanned)
QUERIES: tuple[dict[str, Any], ...] = (
    {},
    {"limit": 100},
    {"limit": 1, "offset": 1},
    {"limit": 101},
    {"offset": -1},
    {"zzz": "1"},
    {"case": "anomaly_demo"},
    {"state": "failed"},
    {"case": REQUEST_MARKUP["script"]},
)


def digest_paths(stack: Stack) -> tuple[str, ...]:
    real = [f"/api/candidates/{d}" for d in stack.project.candidates]
    return (
        *real,
        f"/api/candidates/sha256:{'0' * 64}",
        "/api/candidates/sha256:xyz",
        "/api/candidates/%3Cscript%3Ewindow.__xss_request%3D1%3C%2Fscript%3E",
        f"/api/candidates/{'a' * 300}",
    )


def detail_ids(stack: Stack) -> dict[str, tuple[str, str, str]]:
    """For each detail route: (an id that exists, a right-shaped id that names nothing, a wrong-shaped id).
    The ids that exist are the fixture project's own: the case, the release and a permit it recorded, a
    pipeline workflow, the improvement request of its parameter search and a job of its ledger."""
    conn = sqlite3.connect(stack.project.paths.control_db)
    try:
        job = conn.execute("SELECT job_id FROM jobs ORDER BY created_at LIMIT 1").fetchone()[0]
    finally:
        conn.close()
    return {
        "/api/cases/{case}": ("anomaly_demo", "nowhere", "Nowhere"),
        "/api/releases/{release}": (stack.project.release_id, "rel-" + "0" * 64, "rel-1"),
        "/api/permits/{permit}": (stack.project.permits["fresh"], "permit-" + "0" * 16, "permit-xyz"),
        "/api/pipelines/{workflow}": (
            "pipeline-anomaly_demo-0000000007-0000000007-000000007",
            "pipeline-anomaly_demo-0000000099-0000000099-000000099",
            "pipeline-nowhere-1",
        ),
        "/api/experiments/{request}": ("req-y07-forecast", "req-nobody", "Not%20A%20Request"),
        "/api/jobs/{job}": (job, "job-" + "0" * 16, "job-xyz"),
        "/api/quick/{run}": (
            stack.project.quick_run,
            "20261120-00000000-0000-4000-8000-000000000000",
            "20261120-xyz",
        ),
        "/api/tracking/experiments/{experiment}": (stack.project.tracking_experiment, "999999", "abc"),
        "/api/tracking/runs/{mlrun}": (stack.project.tracking_run, "0" * 32, "abc"),
        # the Evaluations screens (Y33): a report and a candidate's dev metrics, by digest
        "/api/evaluations/{report}": (stack.project.reports[0], "sha256:" + "0" * 64, "sha256:xyz"),
        "/api/devmetrics/{digest}": (stack.project.candidates[0], "sha256:" + "0" * 64, "sha256:xyz"),
        "/api/development/{loop}": (  # (Y34)
            "exploop-req-y07-forecast-1",
            "exploop-req-nobody-1",
            "devloop-Y05-1",
        ),
    }


def concrete_paths(stack: Stack, path: str) -> tuple[str, ...]:
    """A route with its id filled in: the first is a real one (200), then ones that must be refused.
    A templated route that is not a detail route is a failure (a new one needs its own probe)."""
    if path == "/api/candidates/{digest}":
        return digest_paths(stack)
    if "{" not in path:
        return (path,)
    assert path in DETAIL_ROUTES, f"{path}: a templated route this module has no probe for"
    real, unknown, wrong = detail_ids(stack)[path]
    return (
        path.split("{")[0] + real,
        path.split("{")[0] + unknown,
        path.split("{")[0] + wrong,
        path.split("{")[0] + "%3Cscript%3Ewindow.__xss_request%3D1%3C%2Fscript%3E",
        path.split("{")[0] + "a" * 300,
    )


def served_routes(stack: Stack, human: Browser) -> set[tuple[str, str]]:
    """The routes of the OpenAPI document the running console serves, plus the one it hides from it."""
    doc = human.get("/api/openapi.json").json()
    found = {(m.upper(), p) for p, methods in doc["paths"].items() for m in methods}
    return found | {("GET", "/api/openapi.json")}


def flatten_routes(routes: Any, prefix: str = "") -> set[tuple[str, str]]:
    """Every (method, path) of a router's routes, descending into the routers it includes."""
    found: set[tuple[str, str]] = set()
    for route in routes:
        inner = getattr(route, "original_router", None)  # a router included in this one
        if inner is not None:
            extra = getattr(getattr(route, "include_context", None), "prefix", "") or ""
            found |= flatten_routes(inner.routes, prefix + extra)
        elif isinstance(route, APIRoute):
            found |= {(m, prefix + route.path) for m in route.methods or set()}
        else:
            # the only other thing there may be is the frontend, mounted last; a WebSocket or another
            # mount is a new surface that this scan knows nothing about
            assert isinstance(route, Mount) and route.path == "", f"an unknown kind of route: {type(route)!r}"
    return found


def app_routes(stack: Stack) -> set[tuple[str, str]]:
    """The routes of the application object (as `factory console serve` builds it), every one of them."""
    app = create_app(stack.project.root, port=stack.port, routers=operation_routers())
    try:
        return flatten_routes(app.routes)
    finally:
        app.state.console.close()


def test_every_route_is_covered(stack: Stack, human: Browser) -> None:
    in_app = app_routes(stack)
    in_doc = served_routes(stack, human)
    assert in_app == in_doc, f"the app and its OpenAPI document disagree: {sorted(in_app ^ in_doc)}"
    covered = set(COVERAGE)
    assert in_app - covered == set(), f"routes with no probe in COVERAGE: {sorted(in_app - covered)}"
    assert covered - in_app == set(), f"COVERAGE entries that are no route: {sorted(covered - in_app)}"
    writes = {path for (method, path) in in_app if method not in ("GET", "HEAD")}
    assert writes == set(OPS), "a write route needs a probe of its own kind (and there is no login route)"


# ----------------------------------------------------------------------------- nothing secret in any
# response


def scan(stack: Stack, where: str, resp: Resp, seen: list[str]) -> None:
    seen.extend(e2e.scan_texts({where: resp.everything()}, stack.forbidden()))
    lowered = {k: v for k, v in resp.headers.items()}
    assert not [h for h in lowered if h.startswith("access-control-")], f"CORS header on {where}"
    assert "server" not in lowered, f"a Server header on {where}"
    assert (
        "content-security-policy" in lowered and "default-src 'self'" in lowered["content-security-policy"]
    ), where
    assert lowered.get("x-content-type-options") == "nosniff", where
    assert lowered.get("cache-control") == "no-store", where
    if resp.status >= 400:
        assert lowered.get("content-type", "").startswith("application/json"), (
            where,
            lowered.get("content-type"),
        )
        body = resp.json()
        assert set(body) == {"error", "reasons"}, (where, sorted(body))


def sweep(
    stack: Stack,
    actor: Browser | None,
    label: str,
    *,
    valid_stop: bool,
    reference: Browser | None = None,
) -> tuple[list[str], int]:
    """Every probe of COVERAGE as a page of the console (`actor`) or as a stranger (None: no CSRF value, no
    cookie): the findings and the number of responses. A stranger's read must be answered exactly as the
    page's read of the same request (reading is open and shows no more and no less), and a stranger's write
    is always refused (no CSRF value)."""
    seen: list[str] = []
    n = 0
    port = stack.port
    own = f"http://{LOOPBACK}:{port}"
    for (method, route), probe in sorted(COVERAGE.items()):
        for path in concrete_paths(stack, route):
            if probe.kind == "read":
                for query in QUERIES:
                    qs = "&".join(f"{k}={v}" for k, v in query.items())
                    full = path + (f"?{qs}" if qs else "")
                    resp = raw(port, "GET", full) if actor is None else actor.get(full)
                    scan(stack, f"{label} GET {route} {query}", resp, seen)
                    n += 1
                    if actor is None:
                        assert reference is not None, "a stranger's read needs the page it is compared with"
                        assert resp.cookies == [], f"a read set a cookie: {route}"
                        assert resp.status == reference.get(full).status, (route, query, resp.status)
            elif probe.kind == "public":
                resp = raw(port, method, path, headers=None if actor is None else {"Cookie": actor.cookie})
                assert resp.status == 200, (route, resp.status)
                if route != "/api/csrf":  # the value is the one thing that sets a (CSRF) cookie
                    assert resp.cookies == [], f"{route} set a cookie"
                scan(stack, f"{label} {method} {route}", resp, seen)
                n += 1
            elif probe.kind == "write":
                assert probe.body is not None
                op = OPS[route]
                good = probe.body(stack)
                bodies: list[Any] = [
                    {**good, "reason": "x"},  # too short: refused as invalid
                    {**good, "token": stack.project.tokens["human"]},  # the console takes no token
                    {**good, "token": WRONG_TOKEN},
                ]
                if op in SAFE_WELL_FORMED and (valid_stop or op != "stop"):
                    bodies.append(good)
                for body in bodies:
                    if actor is None:
                        resp = raw(port, "POST", path, headers={"Origin": own}, body=body)
                        assert resp.status == 403 and resp.json()["error"] == "csrf_invalid", (
                            route,
                            resp.status,
                        )
                    else:
                        resp = actor.write("POST", path, body)
                    scan(stack, f"{label} POST {route}", resp, seen)
                    n += 1
                for bad in (
                    b"{",
                    b"[]",
                    b'{"request_id": 1}',
                    json.dumps({"zzz": REQUEST_MARKUP["img"]}).encode(),
                ):
                    resp = (
                        raw(port, "POST", path, headers={"Origin": own}, body=bad)
                        if actor is None
                        else actor.write("POST", path, bad)
                    )
                    scan(stack, f"{label} POST {route} invalid body", resp, seen)
                    n += 1
    return seen, n


NON_STATE = (
    "SELECT name, value, set_by, reason FROM flags ORDER BY name",
    "SELECT job_id, state FROM jobs ORDER BY job_id",
    "SELECT COUNT(*) FROM release_permits",  # no console operation can touch a permit (ADR-0073 decision 4)
    "SELECT COUNT(*) FROM permit_revocations",
    "SELECT item_id, revision, state_after FROM review_decisions ORDER BY item_id, revision",
)


def state_of(stack: Stack, *, events: bool) -> list[Any]:
    """What an operation could change, as comparable values (the audit log is not state)."""
    conn = sqlite3.connect(stack.project.paths.control_db)
    try:
        queries = [*NON_STATE, *(("SELECT COUNT(*) FROM events",) if events else ())]
        return [[tuple(r) for r in conn.execute(q).fetchall()] for q in queries]
    finally:
        conn.close()


@pytest.mark.parametrize("who", ["stranger", "page"])
def test_no_response_of_any_route_holds_a_secret(stack: Stack, human: Browser, who: str) -> None:
    actor = {"stranger": None, "page": human}[who]
    before = state_of(stack, events=False)
    seen, n = sweep(stack, actor, who, valid_stop=who == "page", reference=human)
    assert n >= 150, f"the sweep made only {n} requests"
    assert seen == [], seen[:10]
    if who == "stranger":
        assert state_of(stack, events=False) == before, "a request without the CSRF value changed the ledger"
    else:
        # the page may change things only through the operations. The one valid stop (the switch was already
        # set) marks the running job lost, as a stop does; nothing else (permits, revocations, review
        # decisions) moved: the other well-formed requests name a job, a workflow and an item that do not
        # exist
        after = state_of(stack, events=False)
        assert after[2:] == before[2:], "an operation changed the ledger beyond the kill switch"
        assert [j[1] for j in after[1]] != [] and {j[0] for j in after[1]} == {j[0] for j in before[1]}


def test_every_detail_route_answers_by_shape_and_by_existence_and_echoes_nothing(
    stack: Stack, human: Browser
) -> None:
    """Y18: each of the six detail routes answers 200 for a real id, 404 for a right-shaped id that names
    nothing, 422 for a wrong-shaped one (also markup and 300 characters), and never echoes what it was asked,
    for a page and for a stranger alike; a detail answer carries no scope (addressed by its id)."""
    seen: list[str] = []
    for route in DETAIL_ROUTES:
        real, unknown, wrong, markup, long = concrete_paths(stack, route)
        for who, get in (("page", human.get), ("stranger", lambda p: raw(stack.port, "GET", p))):
            answer = get(real)
            assert answer.status == 200, (who, route, answer.status, answer.text[:200])
            assert "scope" not in answer.json(), route
            assert get(unknown).status == 404, (
                who,
                route,
            )  # (a case name that is not a case is "not found" too)
            # nothing but the id is accepted: a query parameter (also a Project filter) is refused
            for query in ("project=anomaly_demo", "model=iforest", "case=anomaly_demo", "zzz=1"):
                stray = get(f"{real}?{query}")
                assert stray.status == 422 and stray.json()["error"] == "invalid_request", (who, route, query)
            for bad in (wrong, markup, long):
                refused = get(bad)
                assert refused.status in (404, 422), (who, route, bad[:40], refused.status)
                assert set(refused.json()) == {"error", "reasons"}
                tail = bad.rsplit("/", 1)[1]
                assert tail not in refused.text or len(tail) < 5, (route, "the id was echoed")
                assert "script" not in refused.text.lower() and "__xss" not in refused.text
            for path in (real, unknown, wrong, markup, long):
                scan(stack, f"{who} GET {path[:60]}", get(path), seen)
    assert seen == [], seen[:10]


def test_hostile_ledger_data_is_shown_as_a_marker_never_as_itself(stack: Stack, human: Browser) -> None:
    pages = {
        path: human.get(f"{path}?limit=100")
        for path in ("/api/ledger/jobs", "/api/overview", "/api/pipelines", "/api/tuning", "/api/development")
    }
    for path, resp in pages.items():
        assert resp.status == 200, path
        assert e2e.scan_texts({path: resp.text}, {f"hostile:{k}": v for k, v in e2e.HOSTILE.items()}) == []
    # the planted job has its text columns replaced: they are shown as a marker, honest and stable
    assert MARKER.search(pages["/api/ledger/jobs"].text), (
        "the hostile job columns were not replaced by a marker"
    )
    for needle in ("onerror", "onload", "<img", "<svg", "<script", "javascript:"):
        assert needle not in "".join(p.text for p in pages.values()).lower(), needle


def test_the_console_process_output_holds_no_secret(stack: Stack, human: Browser) -> None:
    sweep(stack, None, "log-stranger", valid_stop=False, reference=human)
    log = stack.console.raw_output()
    assert "console listening on http://127.0.0.1:" in log
    assert f"operations run as {e2e.OPERATOR} (model_operator)" in log  # the startup line names the subject
    assert e2e.scan_texts({"console.log": log}, stack.forbidden(log=True)) == []
    errors = [line for line in log.splitlines() if re.search(r"HTTP/1\.1\" 5\d\d", line)]
    assert errors == [], "a server error in the console's log"


# ----------------------------------------------------------------------------- CSRF, Origin, Host, CORS


WRITE_PATHS = tuple(OPS)


def body_of(stack: Stack, path: str, who: Browser | None = None) -> dict[str, Any]:
    probe = COVERAGE[("POST", path)]
    assert probe.body is not None
    return probe.body(stack)


def test_every_write_refuses_a_request_that_is_not_from_the_console_page(
    stack: Stack, human: Browser
) -> None:
    before = state_of(stack, events=True)
    audit_before = human.get("/api/ledger/budget").status
    assert audit_before == 200
    cases: list[tuple[str, dict[str, Any], int, str]] = [
        ("no Origin", {"origin": None}, 403, "origin_required"),
        ("a foreign Origin", {"origin": EVIL_ORIGIN}, 403, "cross_origin"),
        ("Origin: null", {"origin": "null"}, 403, "cross_origin"),
        ("the right host, the wrong port", {"origin": f"http://{LOOPBACK}:1"}, 403, "cross_origin"),
        ("https for the same host", {"origin": f"https://{LOOPBACK}:{stack.port}"}, 403, "cross_origin"),
        ("a cross-site fetch", {"extra": {"Sec-Fetch-Site": "cross-site"}}, 403, "cross_site"),
        ("a same-site fetch", {"extra": {"Sec-Fetch-Site": "same-site"}}, 403, "cross_site"),
        ("the header without the cookie (double submit)", {"cookie": False}, 403, "csrf_invalid"),
        (
            "a bearer token and no cookie",
            {"cookie": False, "extra": {"Authorization": f"Bearer {human.token}"}},
            403,
            "csrf_invalid",
        ),
        ("the cookie without the header", {"csrf": None}, 403, "csrf_invalid"),
        ("a wrong CSRF header", {"csrf": "x" * 43}, 403, "csrf_invalid"),
        ("an empty CSRF header", {"csrf": ""}, 403, "csrf_invalid"),
        (
            "a forged cookie that equals a forged header",
            {"csrf": "z" * 43, "extra": {"Cookie": f"fct_csrf_{stack.port}=" + "z" * 43}},
            403,
            "csrf_invalid",
        ),
        (
            "a cookie of another name",
            {"extra": {"Cookie": f"fct_csrf_{stack.port + 1}={human.csrf}"}},
            403,
            "csrf_invalid",
        ),
    ]
    rows_before, _ = audit_rows(stack)
    for path in WRITE_PATHS:
        for name, kw, status, code in cases:
            seen_rows, _ = audit_rows(stack)
            resp = human.write("POST", path, body_of(stack, path, human), **kw)
            assert (resp.status, resp.json()["error"]) == (status, code), (path, name, resp.status, resp.text)
            assert e2e.scan_texts({path: resp.everything()}, stack.forbidden()) == []
            # a refusal on the Host, Origin or fetch metadata leaves no audit row; one on the CSRF value
            # leaves
            # only the console's own rate-limited `console_refused` row; the chain verifies either way
            audit_unchanged(stack, seen_rows, allow_refusal_rows=code == "csrf_invalid")
    assert state_of(stack, events=True) == before, "a refused request changed the ledger"
    assert audit_rows(stack)[0][: len(rows_before)] == rows_before


def test_a_hostile_host_is_refused_for_every_route(stack: Stack, human: Browser) -> None:
    """DNS rebinding: a page on another name that resolves to 127.0.0.1 must not reach anything."""
    audit_before, _ = audit_rows(stack)
    hosts = (
        "evil.test",
        f"evil.test:{stack.port}",
        LOOPBACK,
        f"{LOOPBACK}:1",
        f"localhost:{stack.port + 1}",
        "",
        "[::1]:99",
    )
    for (method, route), probe in sorted(COVERAGE.items()):
        for path in concrete_paths(stack, route)[:1]:
            for host in hosts:
                # with the page's cookie and CSRF value, and with none: reading is open, so the Host check is
                # what refuses a rebound name, to a page that holds the value and to one that does not
                for session in (human.cookie, None):
                    headers = {"Origin": f"http://{host}" if host else human.origin}
                    if session is not None:
                        headers["Cookie"] = session
                    if probe.kind == "write" and session is not None:
                        headers["X-CSRF-Token"] = human.csrf
                    resp = raw(stack.port, method, path, headers=headers, host=host or "x y")
                    assert resp.status == 403, (method, route, host, session is None, resp.status)
                    if method != "HEAD":
                        assert resp.json()["error"] == "bad_host", (method, route, host, session is None)
                    assert e2e.scan_texts({route: resp.everything()}, stack.forbidden()) == []
    audit_unchanged(stack, audit_before)


def test_there_is_no_cors_anywhere_and_a_preflight_is_refused(stack: Stack, human: Browser) -> None:
    for (_method, route), _probe in sorted(COVERAGE.items()):
        for path in concrete_paths(stack, route)[:1]:
            for origin in (EVIL_ORIGIN, human.origin):
                resp = raw(
                    stack.port,
                    "OPTIONS",
                    path,
                    headers={
                        "Origin": origin,
                        "Access-Control-Request-Method": "POST",
                        "Access-Control-Request-Headers": "content-type,x-csrf-token",
                    },
                )
                assert resp.status >= 400, (route, origin, resp.status)
                assert not [h for h in resp.headers if h.startswith("access-control-")], (route, origin)
            read = human.get(path, headers={"Origin": EVIL_ORIGIN}) if route in dict.fromkeys(READS) else None
            if read is not None:
                assert "access-control-allow-origin" not in read.headers
                assert "access-control-allow-credentials" not in read.headers


def test_a_console_without_an_operating_subject_refuses_every_write(stack: Stack) -> None:
    """Several human actors are registered and no `--as` is given: the console reads, and every write is a 403
    `no_operating_subject`, whatever else is right (Origin, CSRF value, a well-formed body). The agent and the
    service can never be the subject: `--as` one of them (or nobody) does not start."""
    before = state_of(stack, events=True)
    rows_before, _ = audit_rows(stack)
    readonly = e2e.start_console(stack.project, stack.work, operate_as=None, name="y07-readonly")
    try:
        page_stack = Stack(stack.project, readonly, stack.work)
        page = Browser(page_stack, "human")
        me = page.get("/api/me").json()
        assert (
            me["can_operate"] is False and me["actor_id"] is None and me["reason"] == "several_human_actors"
        )
        assert page.get("/api/overview").status == 200  # reading is open
        for path in WRITE_PATHS:
            for body in (body_of(stack, path), {}, {"token": stack.project.tokens["human"]}):
                resp = page.write("POST", path, body)
                assert (resp.status, resp.json()["error"]) == (403, "no_operating_subject"), (path, resp.text)
                assert e2e.scan_texts({path: resp.everything()}, stack.forbidden()) == []
        log = readonly.raw_output()
        assert "READ-ONLY" in log and "--as <actor-id>" in log
    finally:
        readonly.stop()
    for who in ("claude", "svc", "nobody"):
        with pytest.raises(RuntimeError) as err:
            e2e.start_console(stack.project, stack.work, operate_as=who, name=f"y07-as-{who}")
        text = str(err.value)
        assert ("subject_not_human" if who != "nobody" else "subject_unknown") in text, text[:300]
    assert state_of(stack, events=True) == before
    rows, problems = audit_rows(stack)
    assert problems == [], problems  # the refusals left a chain that verifies
    assert rows[: len(rows_before)] == rows_before
    # (the summary row counts the refusals over the per-minute budget: one row for the rest)
    assert {r for r in rows[len(rows_before) :]} <= {
        ("console_refused", "deny"),
        ("console_audit_summary", "recorded"),
    }


def test_there_is_no_login_route_and_the_csrf_cookie_is_hardened_and_never_adopted_from_a_client(
    stack: Stack, human: Browser
) -> None:
    port = stack.port
    own = f"http://{LOOPBACK}:{port}"
    # the removed login and logout: nothing answers them, with a correct Origin, cookie and CSRF value too
    for method in ("POST", "DELETE", "PUT"):
        resp = human.write(method, "/api/session", {"token": stack.project.tokens["human"]})
        assert resp.status in (404, 405), (method, resp.status)
        assert stack.project.tokens["human"] not in resp.everything()
    assert raw(port, "GET", "/api/session").status in (404, 405)
    # the CSRF cookie: HttpOnly, SameSite=Strict, host-only; the value is this start's, whatever the client
    # plants
    first = raw(port, "GET", "/api/csrf")
    planted = raw(port, "GET", "/api/csrf", headers={"Cookie": f"fct_csrf_{port}=planted"})
    assert (
        first.json()["csrf"] == planted.json()["csrf"] == human.csrf
    )  # one value per start; nothing adopted
    assert "planted" not in planted.everything()
    attrs = {a.strip().lower() for a in first.cookies[0].split(";")[1:]}
    assert {"httponly", "samesite=strict", "path=/"} <= attrs, attrs
    assert not any(a == "domain" or a.startswith("domain=") for a in attrs)
    # the token is never accepted where a session used to be expected: sent as a header, a cookie or a query
    # it
    # changes nothing and is never echoed
    token = stack.project.tokens["human"]
    for headers in ({"Authorization": f"Bearer {token}"}, {"X-Actor-Token": token}, {"Cookie": f"x={token}"}):
        got = raw(port, "GET", "/api/me", headers=headers)
        assert got.status == 200 and got.json()["actor_id"] == e2e.OPERATOR and token not in got.everything()
        refused = raw(port, "POST", PROBE, headers={"Origin": own, **headers}, body=body_of(stack, PROBE))
        assert refused.status == 403 and refused.json()["error"] == "csrf_invalid"
    assert raw(port, "GET", f"/api/me?token={token}").json()["actor_id"] == e2e.OPERATOR


def test_the_static_files_hold_no_secret_and_dotfiles_and_maps_are_not_served(stack: Stack) -> None:
    dist = stack.project.root / "console" / "dist"
    seen: list[str] = []
    files = [p for p in dist.rglob("*") if p.is_file()]
    assert any(p.suffix == ".js" for p in files) and (dist / "index.html").is_file()
    for f in files:
        rel = "/" + f.relative_to(dist).as_posix()
        resp = raw(stack.port, "GET", rel)
        assert resp.status == 200, rel
        seen += e2e.scan_texts({rel: resp.everything()}, stack.forbidden())
        assert "default-src 'self'" in resp.headers["content-security-policy"], rel
        assert resp.headers["x-content-type-options"] == "nosniff", rel
        # only the content-hashed files may be cached; the shell (index.html) never is
        assert (resp.headers.get("cache-control") == "no-store") == (not rel.startswith("/assets/")), rel
    assert seen == []
    for path in (
        "/.env",
        "/.git/config",
        "/assets/index.js.map",
        "/../etc/passwd",
        "/%2e%2e/etc/passwd",
        "/console/dist",
    ):
        resp = raw(stack.port, "GET", path)
        assert resp.status in (404, 400), (path, resp.status)
        assert e2e.scan_texts({path: resp.everything()}, stack.forbidden()) == []
    assert raw(
        stack.port, "POST", "/index.html", headers={"Origin": f"http://{LOOPBACK}:{stack.port}"}
    ).status in (401, 403)
    # the project's raw data is on disk and is nowhere under the served directory
    assert not [p for p in dist.rglob("*") if "raw" in p.parts or p.suffix in (".csv", ".png", ".parquet")]


# ------------------------------------------------------------------- every screen, in a real browser


SPECS = ("scan.spec.ts", "attack.spec.ts")


@dataclass
class BrowserRun:
    run: e2e.PlaywrightRun
    read_only_log: str  # what the second console (no `--as`: read-only) wrote while the browser used it


@pytest.fixture(scope="module")
def browser_run(stack: Stack, human: Browser) -> Iterator[BrowserRun]:
    """The scan and the attack specs, against the operating console of `stack` and a second, read-only console
    over the same project (there is no login: the two consoles are the two things a viewer can be shown)."""
    read_only = e2e.start_console(stack.project, stack.work, operate_as=None, name="console-read-only")
    try:
        run = e2e.run_playwright(
            CONSOLE,
            base_url=stack.console.base_url,
            tokens=stack.project.tokens,
            out_dir=stack.work / "playwright",
            specs=SPECS,
            timeout_s=300,
            secrets=stack.project.secrets(),
            read_only_base_url=read_only.base_url,
        )
        yield BrowserRun(run, read_only.raw_output())
    finally:
        read_only.stop()


def test_every_screen_as_rendered_holds_no_secret_and_no_hostile_markup(
    stack: Stack, browser_run: BrowserRun
) -> None:
    run = browser_run.run
    assert run.problems(SPECS) == [], run.output[-3000:]
    assert {r.project for r in run.results} == {"chromium"}
    out = run.out_dir
    dumps = e2e.read_dumps(out)
    views = e2e.nav_routes(CONSOLE)
    assert len(views) >= 13 and "/getting-started" in views, views
    # every view, the candidates and an unknown route, for each of the two consoles a viewer can be shown
    assert len(dumps) >= 2 * (len(views) + 3 + 1), len(dumps)
    assert e2e.scan_texts(dumps, stack.forbidden()) == []
    assert e2e.dump_problems(out, minimum=len(dumps), required=e2e.required_dumps(CONSOLE, SPECS)) == []
    pages = [json.loads(t) for t in dumps.values()]
    routes = {(p["role"], p["route"]) for p in pages}
    assert {role for role, _ in routes} == {"operator", "read_only"}
    for role in ("operator", "read_only"):
        for needle in (*views, e2e.NOT_FOUND_ROUTE):
            assert (role, needle) in routes, (role, needle)
        shown = {route for r, route in routes if r == role and route.startswith("/models/sha256:")}
        assert {f"/models/{d}" for d in stack.project.candidates} <= shown, (
            "a candidate's page was not scanned"
        )
    # there is no login: no screen asks for a token or a password, no screen offers to sign in or out
    for page in pages:
        where = (page["role"], page["route"])
        assert "Actor token" not in page["text"] and "Sign in" not in page["text"], where
        assert "Sign out" not in page["text"] and 'type="password"' not in page["html"], where
        assert "<img" not in page["html"] and "<canvas" not in page["html"], where
        if page["role"] == "operator":
            assert "Operations are open: they run as operator" in page["text"], where
        else:
            # (the bar says so; the Operations screen's own lead line says "Operations are open: anyone ..."
            # even here, a wording defect reported with Y23, so the bar's own sentence is looked for)
            assert "Read-only." in page["text"], where
            assert "Operations are open: they run as" not in page["text"], where
    log = {"console-read-only.log": browser_run.read_only_log}
    assert e2e.scan_texts(log, stack.forbidden(log=True)) == []


def test_hostile_text_was_planted_and_became_a_marker_on_the_screens(
    stack: Stack, browser_run: BrowserRun
) -> None:
    assert browser_run.run.problems(SPECS) == []
    dumps = e2e.read_dumps(browser_run.run.out_dir)
    overview = [json.loads(t) for k, t in dumps.items() if '"route": "/"' in t or '"route":"/"' in t]
    assert len(overview) == 2, "the overview of both consoles"
    # (the screen shows a marker's first 12 hex digits and keeps the whole value in the element's title)
    assert all(MARKER.search(d["html"]) for d in overview), "the planted job columns are shown as markers"
    assert all(re.search(r"text-sha256:[0-9a-f]{12}", d["text"]) for d in overview)
    for d in map(json.loads, dumps.values()):
        assert d["xss_executed"] is False and d["injected_elements"] == 0, d["route"]
        assert d["external_requests"] == [] and d["csp_violations"] == [], d["route"]
        assert d["dialogs"] == []


def test_the_scanner_itself_finds_what_it_is_looking_for(stack: Stack) -> None:
    """A scan that cannot fail proves nothing: plant a canary, a token and markup in fake texts and
    dumps."""
    forbidden = stack.forbidden()
    leaky = {
        "a": f"fine {e2e.CANARIES['sms']}",
        "b": f"token {stack.project.tokens['agent']}",
        "c": f"x {e2e.HOSTILE['img']}",
        "d": "clean text-sha256:0123456789abcdef",
    }
    found = e2e.scan_texts(leaky, forbidden)
    assert (
        "a contains canary:sms" in found
        and "b contains token:agent" in found
        and "c contains hostile:img" in found
    )
    assert not [f for f in found if f.startswith("d ")]
    out = stack.work / "scanner-self-test"
    (out / "dom").mkdir(parents=True)
    for i, page in enumerate(
        (
            {"xss_executed": True},
            {"injected_elements": 2},
            {"external_requests": ["https://example.invalid/x"]},
            {"csp_violations": ["script-src 'self' blocked"]},
            {},
        )
    ):
        (out / "dom" / f"{i:03d}.json").write_text(json.dumps(page), encoding="utf-8")
    problems = e2e.dump_problems(out, minimum=5)
    assert len(problems) == 4, problems
    assert e2e.dump_problems(out, minimum=6), "too few dumps must be a problem"


# ----------------------------------------------------------------------- the guard reads headers exactly


def audit_rows(stack: Stack) -> tuple[list[tuple[str, str]], list[str]]:
    """The approval audit's (kind, outcome) rows in order, and what the hash chain verification found."""
    from mlops_factory.approval.audit import AuditTrail
    from mlops_factory.control.db import connect

    conn = connect(stack.project.paths.control_db)
    try:
        trail = AuditTrail(conn)
        return [(e.kind, e.outcome) for e in trail.entries()], list(trail.verify())
    finally:
        conn.close()


def audit_unchanged(stack: Stack, before: list[tuple[str, str]], *, allow_refusal_rows: bool = False) -> None:
    """The audit chain verifies, and the only rows added (when allowed) are the console's own refusal
    rows."""
    rows, problems = audit_rows(stack)
    assert problems == [], problems
    added = rows[len(before) :]
    assert rows[: len(before)] == before, "an audit row was changed or removed"
    if allow_refusal_rows:
        assert all(r == ("console_refused", "deny") for r in added), added
    else:
        assert added == [], f"a refused request left audit rows: {added}"


def rawsock(port: int, request: bytes, *, read_s: float = 15.0) -> tuple[int | None, str]:
    """One request sent as exactly these bytes; (status or None when the connection was closed
    without one, text)."""
    with socket.create_connection((LOOPBACK, port), timeout=read_s) as conn:
        conn.sendall(request)
        chunks = []
        try:
            while True:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                chunks.append(chunk)
        except TimeoutError:
            pass
    text = b"".join(chunks).decode("utf-8", "replace")
    match = re.match(r"HTTP/1\.[01] (\d{3})", text)
    return (int(match.group(1)) if match else None), text


def request_bytes(method: str, path: str, headers: list[tuple[str, str]], body: bytes = b"") -> bytes:
    lines = [f"{method} {path} HTTP/1.1"] + [f"{k}: {v}" for k, v in headers]
    if body:
        lines.append(f"Content-Length: {len(body)}")
    lines.append("Connection: close")
    return ("\r\n".join(lines) + "\r\n\r\n").encode() + body


def error_of(text: str) -> str | None:
    match = re.search(r'"error":\s*"([a-z_]+)"', text)
    return match.group(1) if match else None


# well formed: it passes the guard and the desk refuses it, so no state changes
PROBE = "/api/operations/review/decide"
GUARD_CODES = {
    "bad_host",
    "origin_required",
    "cross_origin",
    "cross_site",
    "csrf_invalid",
    "no_operating_subject",
    "subject_changed",
}


def test_duplicate_host_origin_cookie_and_csrf_headers_are_never_merged_into_a_pass(
    stack: Stack, human: Browser
) -> None:
    port = stack.port
    own = f"{LOOPBACK}:{port}"
    base = [("Host", own), ("Origin", human.origin), ("Cookie", human.cookie), ("X-CSRF-Token", human.csrf)]
    body = json.dumps(body_of(stack, PROBE, human)).encode()
    ok = rawsock(port, request_bytes("POST", PROBE, [*base, ("Content-Type", "application/json")], body))
    assert error_of(ok[1]) not in GUARD_CODES, ok  # the request itself is well formed: it passes the guard
    before, _ = audit_rows(stack)
    state = state_of(stack, events=True)

    def variant(drop: str, extra: list[tuple[str, str]]) -> list[tuple[str, str]]:
        return [(k, v) for k, v in base if k != drop] + extra

    cases = [
        ("two Host headers", "POST", variant("Host", [("Host", own), ("Host", "evil.test")]), "bad_host"),
        (
            "two Host headers, evil first",
            "POST",
            variant("Host", [("Host", "evil.test"), ("Host", own)]),
            "bad_host",
        ),
        (
            "two Origin headers",
            "POST",
            variant("Origin", [("Origin", human.origin), ("Origin", EVIL_ORIGIN)]),
            "cross_origin",
        ),
        (
            "two Origin headers, evil first",
            "POST",
            variant("Origin", [("Origin", EVIL_ORIGIN), ("Origin", human.origin)]),
            "cross_origin",
        ),
        ("two Cookie headers", "POST", [*base, ("Cookie", "a=b")], "csrf_invalid"),
        (
            "two Cookie headers, the same value twice",
            "POST",
            [*base, ("Cookie", human.cookie)],
            "csrf_invalid",
        ),
        (
            "two CSRF headers",
            "POST",
            variant("X-CSRF-Token", [("X-CSRF-Token", human.csrf), ("X-CSRF-Token", "x")]),
            "csrf_invalid",
        ),
    ]
    for name, method, headers, code in cases:
        status, text = rawsock(
            port, request_bytes(method, PROBE, [*headers, ("Content-Type", "application/json")], body)
        )
        assert (status, error_of(text)) == (403, code), (name, status, text[:200])
        assert e2e.scan_texts({name: text}, stack.forbidden()) == [], name
    # the same for a read: two Host headers are no host (refused even though reading is open)...
    got = rawsock(
        port,
        request_bytes(
            "GET", "/api/overview", [("Host", own), ("Host", "evil.test"), ("Cookie", human.cookie)]
        ),
    )
    assert (got[0], error_of(got[1])) == (403, "bad_host"), got[1][:200]
    # ...and reading never depends on a cookie: the same answer however many are sent, never more than a page
    # without any
    single = rawsock(port, request_bytes("GET", "/api/me", [("Host", own), ("Cookie", human.cookie)]))
    assert single[0] == 200 and f'"actor_id":"{e2e.OPERATOR}"' in single[1].replace(" ", ""), single[1][:200]
    for cookies in ([human.cookie, human.cookie], [human.cookie, "a=b"], ["a=b", human.cookie]):
        got = rawsock(
            port, request_bytes("GET", "/api/me", [("Host", own), *[("Cookie", c) for c in cookies]])
        )
        assert (
            got[0] == 200
            and got[1].replace(" ", "").split("\r\n\r\n", 1)[1]
            == single[1].replace(" ", "").split("\r\n\r\n", 1)[1]
        ), got[1][:200]
        assert human.token not in got[1]
    audit_unchanged(stack, before, allow_refusal_rows=True)  # (the CSRF refusal is a console_refused row)
    assert state_of(stack, events=True) == state


def test_origin_look_alikes_are_all_cross_origin(stack: Stack, human: Browser) -> None:
    port = stack.port
    lookalikes = [
        f"http://{LOOPBACK}:{port}@evil.test",
        f"http://{LOOPBACK}.evil.test:{port}",
        f"http://evil.test@{LOOPBACK}:{port}",
        f"http://{LOOPBACK}.:{port}",
        f"HTTP://{LOOPBACK}:{port}",
        f"http://{LOOPBACK}:{port}/",
        f"http://{LOOPBACK}:{port} ",
        f"http://{LOOPBACK}:{port}.evil.test",
        f"http://{LOOPBACK}:{port}:80",
        f"http://localhost:{port}",  # a different Origin string than the Host's: not "own"
        f"http://LOCALHOST:{port}",
        f"https://{LOOPBACK}:{port}",
        f"//{LOOPBACK}:{port}",
        f"{LOOPBACK}:{port}",
        "",
    ]
    before, _ = audit_rows(stack)
    state = state_of(stack, events=True)
    for origin in lookalikes:
        for path in (PROBE, "/api/operations/kill-switch/stop"):
            resp = human.write("POST", path, body_of(stack, path, human), origin=origin)
            assert (resp.status, resp.json()["error"]) == (403, "cross_origin"), (
                origin,
                path,
                resp.status,
                resp.text,
            )
    audit_unchanged(stack, before)
    assert state_of(stack, events=True) == state


def test_the_allowed_host_names_are_accepted_with_their_own_origin(stack: Stack, human: Browser) -> None:
    port = stack.port
    for host in (f"localhost:{port}", f"[::1]:{port}", f"LOCALHOST:{port}", f"{LOOPBACK}:{port}"):
        assert raw(port, "GET", "/api/health", host=host).status == 200, host
        origin = f"http://{host}"
        resp = raw(
            port,
            "POST",
            PROBE,
            host=host,
            headers={"Origin": origin, "Cookie": human.cookie, "X-CSRF-Token": human.csrf},
            body=body_of(stack, PROBE, human),
        )
        assert resp.json().get("error") not in GUARD_CODES, (host, resp.status, resp.text[:200])
        assert e2e.scan_texts({host: resp.everything()}, stack.forbidden()) == []
    for host in (
        LOOPBACK,
        f"localhost:{port + 1}",
        f"[::1]:{port + 1}",
        f"127.0.0.2:{port}",
        f"0.0.0.0:{port}",
    ):
        assert raw(port, "GET", "/api/health", host=host).status == 403, host


def test_other_methods_and_unknown_paths_are_refused_and_leak_nothing(stack: Stack, human: Browser) -> None:
    port = stack.port
    before, _ = audit_rows(stack)
    state = state_of(stack, events=True)
    seen: list[str] = []
    own_methods: dict[str, set[str]] = {}
    for method, route in COVERAGE:
        own_methods.setdefault(route, set()).add(method)
    for route, methods in sorted(own_methods.items()):
        for path in concrete_paths(stack, route)[:2]:
            for method in ("PUT", "PATCH", "DELETE", "POST", "OPTIONS", "TRACE"):
                if method in methods:
                    continue
                for who in (human,):
                    resp = who.write(method, path, {} if method not in ("OPTIONS", "TRACE") else None)
                    assert resp.status in (403, 404, 405), (who.who, method, route, resp.status)
                    assert resp.status != 200
                    seen += e2e.scan_texts(
                        {f"{who.who} {method} {route}": resp.everything()}, stack.forbidden()
                    )
                stranger = raw(
                    port,
                    method,
                    path,
                    headers={"Origin": human.origin},
                    body={} if method != "OPTIONS" else None,
                )
                assert stranger.status in (403, 404, 405), (method, route, stranger.status)
                seen += e2e.scan_texts(
                    {f"stranger {method} {route}": stranger.everything()}, stack.forbidden()
                )
    unknown = (
        "/api/nope",
        "/api/overview/extra",
        "/api/",
        "/api",
        "/api/%2e%2e/health",
        "/api/overview%00",
        "/api/candidates/",
        "/api/ledger",
        "/api/operations",
        "/api/operations/kill-switch",
        "/api/<script>window.__xss_request=1</script>",
        "/openapi.json",
        "/docs",
        "/redoc",
        "/api/openapi.json/",
    )
    for path in unknown:
        mine = human.get(path)
        theirs = raw(port, "GET", path)
        assert mine.status in (404, 405, 307, 308, 400), (path, mine.status)
        assert theirs.status in (401, 404, 400, 307, 308), (path, theirs.status)
        for label, resp in (("human", mine), ("stranger", theirs)):
            seen += e2e.scan_texts({f"{label} GET {path}": resp.everything()}, stack.forbidden())
            assert resp.headers.get("content-security-policy"), (label, path)
            assert resp.headers.get("access-control-allow-origin") is None
    assert seen == [], seen[:10]
    audit_unchanged(stack, before, allow_refusal_rows=True)
    assert state_of(stack, events=True) == state


def test_every_write_route_answers_413_to_an_oversized_body_before_it_reads_it(
    stack: Stack, human: Browser
) -> None:
    before, _ = audit_rows(stack)
    state = state_of(stack, events=True)
    big = b'{"reason": "' + b"a" * 20_000 + b'"}'
    for path in WRITE_PATHS:
        for resp in (
            human.write("POST", path, big),
            raw(stack.port, "POST", path, headers={"Origin": human.origin}, body=big),  # no CSRF value at all
        ):
            assert resp.status == 413, (path, resp.status, resp.text[:100])
            assert resp.json()["error"] == "payload_too_large"
            assert e2e.scan_texts({path: resp.everything()}, stack.forbidden()) == []
    # a lying Content-Length is refused as well, without waiting for the body
    status, text = rawsock(
        stack.port,
        request_bytes(
            "POST",
            PROBE,
            [("Host", f"{LOOPBACK}:{stack.port}"), ("Origin", human.origin), ("Content-Length", "99999999")],
        ),
        read_s=10,
    )
    assert status == 413, text[:200]
    audit_unchanged(stack, before)
    assert state_of(stack, events=True) == state


def test_a_body_that_does_not_arrive_is_cut_off_before_the_csrf_value_is_checked(
    stack: Stack, human: Browser
) -> None:
    before, _ = audit_rows(stack)
    request = request_bytes(
        "POST",
        PROBE,
        [
            ("Host", f"{LOOPBACK}:{stack.port}"),
            ("Origin", human.origin),
            ("Content-Type", "application/json"),
        ],
        b"",
    )
    request = (
        request.replace(b"Connection: close", b"Content-Length: 500\r\nConnection: close")
        + b'{"candidate": "'
    )
    started = time.monotonic()
    status, text = rawsock(stack.port, request, read_s=30)
    assert status == 408 and error_of(text) == "request_timeout", (status, text[:200])
    assert 5 < time.monotonic() - started < 25
    assert e2e.scan_texts({"408": text}, stack.forbidden()) == []
    audit_unchanged(stack, before)


def test_a_websocket_is_never_upgraded(stack: Stack, human: Browser) -> None:
    key = base64.b64encode(b"y07-websocket-key").decode()
    for path in ("/api/health", "/api/overview", "/", "/api/ws"):
        headers = [
            ("Host", f"{LOOPBACK}:{stack.port}"),
            ("Origin", human.origin),
            ("Cookie", human.cookie),
            ("Upgrade", "websocket"),
            ("Connection", "Upgrade"),
            ("Sec-WebSocket-Key", key),
            ("Sec-WebSocket-Version", "13"),
        ]
        status, text = rawsock(
            stack.port, request_bytes("GET", path, headers).replace(b"Connection: close\r\n", b""), read_s=5
        )
        assert status != 101 and "Sec-WebSocket-Accept" not in text, (path, text[:200])


def test_a_subject_whose_token_is_rotated_or_who_is_removed_no_longer_writes(stack: Stack) -> None:
    """The right to write is the registered actor the console started as. If the registry changes under it
    (its
    token rotated, its role edited) the writes stop with `subject_changed` until the console is restarted;
    reading goes on and says so. (A console of its own, so the stack's operator is not touched.)"""
    from mlops_factory.approval.tokens import register_actor
    from mlops_factory.contracts.base import Role

    paths = stack.project.paths
    register_actor(paths, "y07-temp", Role.model_operator)
    own = e2e.start_console(stack.project, stack.work, operate_as="y07-temp", name="y07-rotate")
    try:
        page = Browser(Stack(stack.project, own, stack.work), "human")
        assert page.get("/api/me").json()["actor_id"] == "y07-temp"
        before, _ = audit_rows(stack)
        resp = page.write(
            "POST", "/api/operations/jobs/cancel", body_of(stack, "/api/operations/jobs/cancel")
        )
        assert resp.json()["error"] == "unknown_job"  # (the write is let through: the job does not exist)
        new_token = register_actor(paths, "y07-temp", Role.model_operator)  # rotated
        resp = page.write(
            "POST", "/api/operations/jobs/cancel", body_of(stack, "/api/operations/jobs/cancel")
        )
        assert (resp.status, resp.json()["error"]) == (403, "subject_changed"), (resp.status, resp.text)
        assert any("restart the console" in r for r in resp.json()["reasons"])
        assert (
            e2e.scan_texts({"rotated": resp.everything()}, {**stack.forbidden(), "token:new": new_token})
            == []
        )
        me = page.get("/api/me").json()
        assert (me["can_operate"], me["reason"], me["actor_id"]) == (False, "subject_changed", None)
        assert page.get("/api/overview").status == 200  # reading goes on
    finally:
        own.stop()
    assert audit_rows(stack)[1] == []
    assert len(audit_rows(stack)[0]) >= len(before)


def test_the_scanner_finds_a_secret_in_any_encoding_and_redaction_removes_it(stack: Stack) -> None:
    secret = e2e.CANARIES["sms"]
    token = stack.project.tokens["agent"]
    forms = {
        "plain": f"x {secret} y",
        "base64": base64.b64encode(f"..{secret}..".encode()).decode(),
        "base64-shifted": base64.b64encode(f".{secret}".encode()).decode(),
        "base64-url": base64.urlsafe_b64encode(f"...{secret}!".encode()).decode().rstrip("="),
        "hex": f"data:{secret.encode().hex()}",
        "hex-upper": secret.encode().hex().upper(),
        "unicode": "".join(f"\\u{ord(c):04x}" for c in secret),
        "url": urllib.parse.quote(secret + " &?", safe=""),
        "entities": "".join(f"&#{ord(c)};" for c in secret),
        "token-b64": base64.b64encode(token.encode()).decode(),
        "token-hex": token.encode().hex(),
        "float": f"holdout={e2e.FLOAT_CANARY}",
        "generic": "see /Users/someone/x or Traceback (most recent call last)",
    }
    for name, text in forms.items():
        assert e2e.scan_texts({name: text}, stack.forbidden()), f"{name} was not found"
        assert e2e.scan_texts({name: e2e.redact(text, stack.forbidden())}, stack.forbidden()) == [], name
    assert e2e.scan_texts({"clean": "text-sha256:0123456789abcdef measured 0.4 usd"}, stack.forbidden()) == []
