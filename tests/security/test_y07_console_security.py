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
* NOTHING SECRET. For every route, as a stranger (no session: the anonymous viewer, since reading is
  open, ADR-0072), a human, the agent and the service, with valid and invalid queries, paths and bodies:
  no canary, no actor token (right or wrong), no hostile markup, no project path, no traceback in a
  body, a header or a cookie. The console's own log holds none either. Every screen as the browser
  rendered it (text and DOM, attribute values included) is scanned the same way, as the anonymous
  viewer (no sign-in, ADR-0072), a human and the agent.
* HOSTILE DATA IS TEXT. What was planted as markup comes out as a `text-sha256:` marker or not at all;
  the browser ran no script from the data, made no element from it, asked no other origin and reported
  no CSP violation.
* CSRF, ORIGIN, HOST, CORS. Every write route refuses: no Origin, a foreign or `null` Origin, a cross-site
  fetch, no session, a missing, wrong or foreign CSRF value, a rebinding Host. A hostile page in
  the browser can neither read the console nor change it. No `Access-Control-*` header exists anywhere.
* THE AGENT AND THE SERVICE are refused by every write route, with valid session, Origin and CSRF, and
  nothing changes in the ledger.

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
NAV_SCREENS = 12  # the navigation's views (console/src/nav.ts); the scan spec asserts it again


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
    """A signed-in client: its cookie and CSRF value, and the requests a script in a page could make."""

    def __init__(self, stack: Stack, who: str) -> None:
        self.stack, self.who, self.port = stack, who, stack.port
        self.token = stack.project.tokens[who]
        self.origin = f"http://{LOOPBACK}:{self.port}"
        r = raw(
            self.port, "POST", "/api/session", headers={"Origin": self.origin}, body={"token": self.token}
        )
        assert r.status == 200, (who, r.status, r.text)
        self.set_cookie = r.cookies
        self.cookie = r.cookies[0].split(";", 1)[0]
        self.csrf = raw(self.port, "GET", "/api/csrf", headers={"Cookie": self.cookie}).json()["csrf"]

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


@pytest.fixture(scope="module")
def agent(stack: Stack) -> Browser:
    return Browser(stack, "agent")


@pytest.fixture(scope="module")
def service(stack: Stack) -> Browser:
    return Browser(stack, "service")


# ----------------------------------------------------------------------------- the routes and their probes


@dataclass(frozen=True)
class Probe:
    # public | login | logout | session (a real session only) | viewer (a session or the anonymous viewer)
    # | read | write
    kind: str
    paths: tuple[str, ...] = ()  # concrete paths for a templated route
    body: Callable[[Stack, str], dict[str, Any]] | None = None


def _ops_body(op: str) -> Callable[[Stack, str], dict[str, Any]]:
    """A well-formed request of each operation, with the given actor token (an attacker has a real
    token)."""

    def make(stack: Stack, token: str) -> dict[str, Any]:
        p = stack.project
        digest, report = p.candidates[0], p.reports[0]
        shapes: dict[str, dict[str, Any]] = {
            "stop": {"token": token, "request_id": "y07-stop-0001", "reason": "maintenance window"},
            "resume": {"token": token, "request_id": "y07-resume-0001", "reason": "maintenance is over"},
            "cancel_job": {
                "token": token,
                "request_id": "y07-cjob-0001",
                "reason": "no longer needed",
                "job_id": "job-0123456789abcdef",
            },
            "cancel_workflow": {
                "token": token,
                "request_id": "y07-cwf-0001",
                "reason": "the stage is stuck",
                "workflow_id": "pipeline-anomaly-0000000001-0000000001-000000001",
            },
            "permit_preview": {
                "request_id": "y07-pprev-0001",
                "candidate": digest,
                "evaluation_report": report,
            },
            "permit_issue": {
                "token": token,
                "request_id": "y07-pissue-0001",
                "candidate": digest,
                "evaluation_report": report,
                "case": e2e.CASE,
                "review": digest,
            },
            "permit_revoke": {
                "token": token,
                "request_id": "y07-prevoke-0001",
                "reason": "candidate withdrawn",
                "permit_id": "permit-0123456789abcdef",
            },
            "review_decide": {
                "token": token,
                "request_id": "y07-review-0001",
                "item_id": "item-0123456789abcdef",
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
    "/api/operations/permits/preview": "permit_preview",
    "/api/operations/permits/issue": "permit_issue",
    "/api/operations/permits/revoke": "permit_revoke",
    "/api/operations/review/decide": "review_decide",
}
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
)
COVERAGE: dict[tuple[str, str], Probe] = {
    ("GET", "/api/health"): Probe("public"),
    ("HEAD", "/api/health"): Probe("public"),
    ("POST", "/api/session"): Probe("login"),
    ("DELETE", "/api/session"): Probe("logout"),
    ("GET", "/api/me"): Probe("viewer"),
    ("GET", "/api/csrf"): Probe("session"),
    ("GET", "/api/openapi.json"): Probe("viewer"),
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
    {"case": "anomaly"},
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


def concrete_paths(stack: Stack, path: str) -> tuple[str, ...]:
    return digest_paths(stack) if path == "/api/candidates/{digest}" else (path,)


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
    assert writes == {"/api/session", *OPS}, "a write route needs a probe of its own kind"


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
    """Every probe of COVERAGE as `actor` (None: a stranger, the anonymous viewer): the findings and the
    number
    of responses. A stranger's read must be answered exactly as the `reference` session answers the same
    request (reading is open and shows no more and no less), and a stranger's write is always 401."""
    seen: list[str] = []
    n = 0
    port = stack.port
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
                        assert reference is not None, (
                            "a stranger's read needs the session it is compared with"
                        )
                        assert resp.cookies == [], f"an anonymous read set a cookie: {route}"
                        assert resp.status == reference.get(full).status, (route, query, resp.status)
            elif probe.kind in ("session", "public", "viewer"):
                resp = raw(port, method, path, headers=None if actor is None else {"Cookie": actor.cookie})
                if actor is None and probe.kind == "session":
                    assert resp.status == 401, (route, resp.status)
                if actor is None and probe.kind == "viewer":
                    assert resp.status == 200 and resp.cookies == [], (route, resp.status)
                if probe.kind == "public":
                    assert resp.status == 200, (route, resp.status)
                scan(stack, f"{label} {method} {route}", resp, seen)
                n += 1
            elif probe.kind == "write":
                assert probe.body is not None
                op = OPS[route]
                good = stack.project.tokens["human"]
                for token in (
                    WRONG_TOKEN,
                    good if (valid_stop and op in ("stop", "permit_preview")) else WRONG_TOKEN,
                ):
                    body = probe.body(stack, token)
                    if actor is None:
                        resp = raw(
                            port, "POST", path, headers={"Origin": f"http://{LOOPBACK}:{port}"}, body=body
                        )
                        assert resp.status == 401, (route, resp.status)
                    else:
                        resp = actor.write("POST", path, body)
                    scan(stack, f"{label} POST {route}", resp, seen)
                    n += 1
                for bad in (
                    b"{",
                    b"[]",
                    b'{"token": 1}',
                    json.dumps({"zzz": REQUEST_MARKUP["img"]}).encode(),
                ):
                    resp = (
                        raw(port, "POST", path, headers={"Origin": f"http://{LOOPBACK}:{port}"}, body=bad)
                        if actor is None
                        else actor.write("POST", path, bad)
                    )
                    scan(stack, f"{label} POST {route} invalid body", resp, seen)
                    n += 1
            elif probe.kind == "logout" and actor is None:
                resp = raw(port, "DELETE", path, headers={"Origin": f"http://{LOOPBACK}:{port}"})
                assert resp.status == 401
                scan(stack, f"{label} DELETE {route}", resp, seen)
                n += 1
            elif probe.kind == "login":
                for body in (
                    {"token": WRONG_TOKEN},
                    {"token": "x"},
                    {},
                    {"token": WRONG_TOKEN, "zzz": REQUEST_MARKUP["img"]},
                ):
                    resp = raw(port, "POST", path, headers={"Origin": f"http://{LOOPBACK}:{port}"}, body=body)
                    assert resp.status in (401, 422), (resp.status, resp.text[:200])
                    assert resp.cookies == []
                    scan(stack, f"{label} POST {route}", resp, seen)
                    n += 1
    return seen, n


NON_STATE = (
    "SELECT name, value, set_by, reason FROM flags ORDER BY name",
    "SELECT job_id, state FROM jobs ORDER BY job_id",
    "SELECT COUNT(*) FROM release_permits",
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


@pytest.mark.parametrize("who", ["stranger", "human", "agent", "service"])
def test_no_response_of_any_route_holds_a_secret(
    stack: Stack, human: Browser, agent: Browser, service: Browser, who: str
) -> None:
    actor = {"stranger": None, "human": human, "agent": agent, "service": service}[who]
    before = state_of(stack, events=False)
    seen, n = sweep(stack, actor, who, valid_stop=who == "human", reference=human)
    assert n >= 150, f"the sweep made only {n} requests"
    assert seen == [], seen[:10]
    if who != "human":
        assert state_of(stack, events=False) == before, "a refused or read-only request changed the ledger"
    else:
        # a human may change things only through the operations. The one valid stop (the switch was already
        # set) marks the running job lost, as a stop does; nothing else (permits, revocations, review
        # decisions) moved on a wrong token
        after = state_of(stack, events=False)
        assert after[2:] == before[2:], "an operation with a wrong token changed the ledger"
        assert [j[1] for j in after[1]] != [] and {j[0] for j in after[1]} == {j[0] for j in before[1]}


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


def test_the_console_process_output_holds_no_secret(stack: Stack, human: Browser, agent: Browser) -> None:
    sweep(stack, None, "log-stranger", valid_stop=False, reference=human)
    log = stack.console.raw_output()
    assert "console listening on http://127.0.0.1:" in log
    assert e2e.scan_texts({"console.log": log}, stack.forbidden(log=True)) == []
    assert re.findall(r"HTTP/1\.1\" 5\d\d", log) == [], "a server error in the console's log"


# ----------------------------------------------------------------------------- CSRF, Origin, Host, CORS


WRITE_PATHS = tuple(OPS)


def body_of(stack: Stack, path: str, who: Browser) -> dict[str, Any]:
    probe = COVERAGE[("POST", path)]
    assert probe.body is not None
    return probe.body(stack, who.token)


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
        ("no session", {"cookie": False}, 401, "not_authenticated"),
        (
            "a bearer token and no session",
            {"cookie": False, "extra": {"Authorization": f"Bearer {human.token}"}},
            401,
            "not_authenticated",
        ),
        ("no CSRF value", {"csrf": None}, 403, "csrf_invalid"),
        ("a wrong CSRF value", {"csrf": "x" * 43}, 403, "csrf_invalid"),
        ("an empty CSRF value", {"csrf": ""}, 403, "csrf_invalid"),
        (
            "a forged session id",
            {"extra": {"Cookie": f"fct_console_{stack.port}=forged"}},
            401,
            "not_authenticated",
        ),
    ]
    rows_before, _ = audit_rows(stack)
    for path in WRITE_PATHS:
        for name, kw, status, code in cases:
            seen_rows, _ = audit_rows(stack)
            resp = human.write("POST", path, body_of(stack, path, human), **kw)
            assert (resp.status, resp.json()["error"]) == (status, code), (path, name, resp.status, resp.text)
            assert e2e.scan_texts({path: resp.everything()}, stack.forbidden()) == []
            # a refusal before authentication leaves no audit row; one after it (a wrong CSRF
            # value) leaves only
            # the console's own rate-limited `console_refused` row; the chain verifies either way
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
                # with the human's session, and with none: reading is open, so the Host check is what
                # refuses
                # a rebound name to an anonymous page too
                for session in (human.cookie, None):
                    headers = {"Origin": f"http://{host}" if host else human.origin}
                    if session is not None:
                        headers["Cookie"] = session
                    if probe.kind in ("write", "logout", "login") and session is not None:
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


def test_every_write_is_refused_for_the_agent_and_the_service_whatever_else_is_right(
    stack: Stack, human: Browser, agent: Browser, service: Browser
) -> None:
    before = state_of(stack, events=True)
    rows_before, _ = audit_rows(stack)
    for who in (agent, service):
        for path in WRITE_PATHS:
            for body in (body_of(stack, path, who), body_of(stack, path, human), {}):
                resp = who.write("POST", path, body)
                assert resp.status == 403 and resp.json()["error"] == "read_only_role", (
                    who.who,
                    path,
                    resp.text,
                )
                assert e2e.scan_texts({path: resp.everything()}, stack.forbidden()) == []
            # even a request that is wrong in other ways is refused for its role first
            resp = who.write("POST", path, body_of(stack, path, who), csrf=None)
            assert resp.status == 403 and resp.json()["error"] == "read_only_role"
        # the one write the role may make is ending its own session
        probe = Browser(stack, "agent" if who is agent else "service")
        assert probe.write("DELETE", "/api/session").status == 200
        ended = probe.get("/api/me")  # the ended session is nobody now: the anonymous viewer
        assert ended.status == 200 and ended.json()["authenticated"] is False
        assert ended.json()["actor_id"] == "(anonymous)" and ended.json()["role"] is None
    assert state_of(stack, events=True) == before
    rows, problems = audit_rows(stack)
    assert problems == [], problems  # the refusals (and the two logouts) left a chain that verifies
    assert rows[: len(rows_before)] == rows_before
    assert {r for r in rows[len(rows_before) :]} <= {
        ("console_refused", "deny"),
        ("console_logout", "recorded"),
        ("console_login", "allow"),
    }


def test_login_is_origin_checked_throttled_and_never_sets_a_script_readable_cookie(
    stack: Stack, human: Browser
) -> None:
    port = stack.port
    own = f"http://{LOOPBACK}:{port}"
    good = {"token": stack.project.tokens["human"]}
    for headers, code in (
        ({}, "origin_required"),
        ({"Origin": EVIL_ORIGIN}, "cross_origin"),
        ({"Origin": "null"}, "cross_origin"),
    ):
        resp = raw(port, "POST", "/api/session", headers=headers, body=good)
        assert resp.status == 403 and resp.json()["error"] == code and resp.cookies == []
        assert stack.project.tokens["human"] not in resp.everything()
    # the route has no GET, for a session and for nobody (reading is open: the guard does not answer first)
    assert raw(port, "GET", "/api/session").status in (404, 405)
    assert human.get("/api/session").status in (404, 405)
    huge = raw(
        port, "POST", "/api/session", headers={"Origin": own}, body=b'{"token": "' + b"a" * 20000 + b'"}'
    )
    assert huge.status == 413 and huge.cookies == []
    ok = raw(
        port,
        "POST",
        "/api/session",
        headers={"Origin": own, "Cookie": f"fct_console_{port}=planted"},
        body=good,
    )
    assert ok.status == 200 and len(ok.cookies) == 1
    assert "(anonymous)" not in ok.text
    cookie = ok.cookies[0]
    assert "planted" not in cookie, "a planted session id was adopted"
    assert good["token"] not in ok.everything(), "the token came back"
    attrs = {a.strip().lower() for a in cookie.split(";")[1:]}
    assert {"httponly", "samesite=strict", "path=/"} <= attrs and any(
        a.startswith("max-age=") for a in attrs
    ), attrs
    assert not any(a == "domain" or a.startswith("domain=") for a in attrs)
    # a session id from before is dead after the next login of the same person (no fixation)
    sid = cookie.split(";", 1)[0]

    def me(headers: dict[str, str] | None = None, query: str = "") -> dict[str, Any]:
        resp = raw(port, "GET", f"/api/me{query}", headers=headers)
        assert resp.status == 200 and resp.cookies == [], (
            resp.status
        )  # (reading is open: 200 is not a session)
        assert good["token"] not in resp.everything()
        return dict(resp.json())

    assert me({"Cookie": sid})["authenticated"] is True
    again = raw(port, "POST", "/api/session", headers={"Origin": own, "Cookie": sid}, body=good)
    assert again.status == 200 and again.cookies[0].split(";", 1)[0] != sid
    # a session id from before is dead: it is the anonymous viewer now, never the human it was
    old = me({"Cookie": sid})
    assert old["authenticated"] is False and old["actor_id"] == "(anonymous)" and old["role"] is None
    # the token is never accepted where a session is expected: sent as a header or a query it is nobody's
    # session,
    # and a write that carries it that way is refused
    for headers in ({"Authorization": f"Bearer {good['token']}"}, {"X-Actor-Token": good["token"]}):
        assert me(headers)["authenticated"] is False
        refused = raw(port, "POST", PREVIEW, headers={"Origin": own, **headers}, body={"candidate": "x"})
        assert refused.status == 401 and refused.json()["error"] == "not_authenticated"
    assert me(query=f"?token={good['token']}")["authenticated"] is False
    assert human.get("/api/me").json()["authenticated"] is True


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


@pytest.fixture(scope="module")
def browser_run(stack: Stack, human: Browser) -> e2e.PlaywrightRun:
    return e2e.run_playwright(
        CONSOLE,
        base_url=stack.console.base_url,
        tokens=stack.project.tokens,
        out_dir=stack.work / "playwright",
        specs=("scan.spec.ts", "attack.spec.ts"),
        timeout_s=300,
    )


def test_every_screen_as_rendered_holds_no_secret_and_no_hostile_markup(
    stack: Stack, browser_run: e2e.PlaywrightRun
) -> None:
    assert browser_run.problems(("scan.spec.ts", "attack.spec.ts")) == [], browser_run.output[-3000:]
    assert {r.project for r in browser_run.results} == {"chromium"}
    out = browser_run.out_dir
    dumps = e2e.read_dumps(out)
    # the navigation's screens + the candidates + an unknown route, for the anonymous viewer (no sign-in:
    # ADR-0072),
    # the human and the agent, and the anonymous viewer's sign-in panel
    assert len(dumps) >= 3 * (NAV_SCREENS + 3 + 1) + 1, len(dumps)
    assert e2e.scan_texts(dumps, stack.forbidden()) == []
    assert (
        e2e.dump_problems(
            out, minimum=len(dumps), required=e2e.required_dumps(CONSOLE, ("scan.spec.ts", "attack.spec.ts"))
        )
        == []
    )
    routes = {(d["role"], d["route"]) for d in map(json.loads, dumps.values())}
    for role in ("anonymous", "human", "agent"):
        for needle in (
            "/",
            "/cases",
            "/models",
            "/release",
            "/inference",
            "/monitoring",
            "/ledger",
            "/operations",
            "/pipelines",
            "/search",
            "/development",
            "/async-jobs",
            "/no-such-view",
        ):
            assert (role, needle) in routes, (role, needle)
        shown = {route for r, route in routes if r == role and route.startswith("/models/sha256:")}
        assert {f"/models/{d}" for d in stack.project.candidates} <= shown, (
            "a candidate's page was not scanned"
        )
    assert ("anonymous", "sign-in-panel") in routes
    assert ("anonymous", "login") not in routes, (
        "the console showed a sign-in wall to a viewer with no session"
    )
    # what the anonymous viewer was shown: the read-only notice and no token field outside the opened panel
    pages = [json.loads(t) for t in dumps.values()]
    for page in (p for p in pages if p["role"] == "anonymous" and p["route"] != "sign-in-panel"):
        assert "Read-only: you are viewing without signing in" in page["text"], page["route"]
        assert "Actor token" not in page["text"], page["route"]


def test_hostile_text_was_planted_and_became_a_marker_on_the_screens(
    stack: Stack, browser_run: e2e.PlaywrightRun
) -> None:
    assert browser_run.problems(("scan.spec.ts",)) == []
    dumps = e2e.read_dumps(browser_run.out_dir)
    overview = [json.loads(t) for k, t in dumps.items() if '"route": "/"' in t or '"route":"/"' in t]
    assert overview, "no overview dump"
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


PREVIEW = "/api/operations/permits/preview"
GUARD_CODES = {
    "bad_host",
    "origin_required",
    "cross_origin",
    "cross_site",
    "csrf_invalid",
    "not_authenticated",
    "read_only_role",
}


def test_duplicate_host_origin_cookie_and_csrf_headers_are_never_merged_into_a_pass(
    stack: Stack, human: Browser
) -> None:
    port = stack.port
    own = f"{LOOPBACK}:{port}"
    base = [("Host", own), ("Origin", human.origin), ("Cookie", human.cookie), ("X-CSRF-Token", human.csrf)]
    body = json.dumps(body_of(stack, PREVIEW, human)).encode()
    ok = rawsock(port, request_bytes("POST", PREVIEW, [*base, ("Content-Type", "application/json")], body))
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
        ("two Cookie headers", "POST", [*base, ("Cookie", "a=b")], "not_authenticated"),
        (
            "two CSRF headers",
            "POST",
            variant("X-CSRF-Token", [("X-CSRF-Token", human.csrf), ("X-CSRF-Token", "x")]),
            "csrf_invalid",
        ),
    ]
    for name, method, headers, code in cases:
        status, text = rawsock(
            port, request_bytes(method, PREVIEW, [*headers, ("Content-Type", "application/json")], body)
        )
        assert (status, error_of(text)) == (403 if code != "not_authenticated" else 401, code), (
            name,
            status,
            text[:200],
        )
        assert e2e.scan_texts({name: text}, stack.forbidden()) == [], name
    # the same for a read: two Host headers are no host (refused even though reading is open)...
    got = rawsock(
        port,
        request_bytes(
            "GET", "/api/overview", [("Host", own), ("Host", "evil.test"), ("Cookie", human.cookie)]
        ),
    )
    assert (got[0], error_of(got[1])) == (403, "bad_host"), got[1][:200]
    # ...and two Cookie headers are no session: the read is answered, as the anonymous viewer (never as the
    # human the
    # single cookie is), while the same cookie sent once is the human
    single = rawsock(port, request_bytes("GET", "/api/me", [("Host", own), ("Cookie", human.cookie)]))
    assert single[0] == 200 and '"authenticated":true' in single[1].replace(" ", ""), single[1][:200]
    for cookies in ([human.cookie, human.cookie], [human.cookie, "a=b"], ["a=b", human.cookie]):
        got = rawsock(
            port, request_bytes("GET", "/api/me", [("Host", own), *[("Cookie", c) for c in cookies]])
        )
        assert got[0] == 200 and '"authenticated":false' in got[1].replace(" ", ""), got[1][:200]
        assert human.token not in got[1] and "operator" not in got[1]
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
        for path in (PREVIEW, "/api/operations/kill-switch/stop"):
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
            PREVIEW,
            host=host,
            headers={"Origin": origin, "Cookie": human.cookie, "X-CSRF-Token": human.csrf},
            body=body_of(stack, PREVIEW, human),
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


def test_other_methods_and_unknown_paths_are_refused_and_leak_nothing(
    stack: Stack, human: Browser, agent: Browser
) -> None:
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
                for who in (human, agent):
                    resp = who.write(method, path, {} if method not in ("OPTIONS", "TRACE") else None)
                    allowed = (403,) if who is agent and method not in ("OPTIONS",) else (404, 405)
                    assert resp.status in (*allowed, 403), (who.who, method, route, resp.status)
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
                assert stranger.status in (401, 403, 404, 405), (method, route, stranger.status)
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
    for path in (*WRITE_PATHS, "/api/session"):
        for resp in (
            human.write("POST", path, big),
            raw(stack.port, "POST", path, headers={"Origin": human.origin}, body=big),  # no session at all
        ):
            assert resp.status == 413, (path, resp.status, resp.text[:100])
            assert resp.json()["error"] == "payload_too_large"
            assert e2e.scan_texts({path: resp.everything()}, stack.forbidden()) == []
    # a lying Content-Length is refused as well, without waiting for the body
    status, text = rawsock(
        stack.port,
        request_bytes(
            "POST",
            PREVIEW,
            [("Host", f"{LOOPBACK}:{stack.port}"), ("Origin", human.origin), ("Content-Length", "99999999")],
        ),
        read_s=10,
    )
    assert status == 413, text[:200]
    audit_unchanged(stack, before)
    assert state_of(stack, events=True) == state


def test_a_body_that_does_not_arrive_is_cut_off_before_any_authentication(
    stack: Stack, human: Browser
) -> None:
    before, _ = audit_rows(stack)
    request = request_bytes(
        "POST",
        PREVIEW,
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


def test_a_session_ends_when_the_actors_token_is_rotated(stack: Stack) -> None:
    from mlops_factory.approval.tokens import register_actor
    from mlops_factory.contracts.base import Role

    paths = stack.project.paths
    own = f"http://{LOOPBACK}:{stack.port}"
    token = register_actor(paths, "y07-temp", Role.reviewer)
    login = raw(stack.port, "POST", "/api/session", headers={"Origin": own}, body={"token": token})
    assert login.status == 200
    cookie = login.cookies[0].split(";", 1)[0]
    csrf = raw(stack.port, "GET", "/api/csrf", headers={"Cookie": cookie}).json()["csrf"]
    assert raw(stack.port, "GET", "/api/me", headers={"Cookie": cookie}).status == 200
    new_token = register_actor(
        paths, "y07-temp", Role.reviewer
    )  # rotated: the old token (and session) are void
    assert new_token != token
    before, _ = audit_rows(stack)
    # a write with the revoked session is refused as revoked (and the session is destroyed by that
    # refusal)...
    resp = raw(
        stack.port,
        "POST",
        PREVIEW,
        headers={"Cookie": cookie, "Origin": own, "X-CSRF-Token": csrf},
        body={"candidate": stack.project.candidates[0]},
    )
    assert (resp.status, resp.json()["error"]) == (401, "session_revoked"), (resp.status, resp.text)
    assert e2e.scan_texts({PREVIEW: resp.everything()}, {**stack.forbidden(), "token:old": token}) == []
    # ...and a read with it is the anonymous viewer, never the actor whose token was rotated (another
    # revoked session shows the same through a read: it is ended there, silently)
    other = register_actor(paths, "y07-temp2", Role.reviewer)
    other_login = raw(stack.port, "POST", "/api/session", headers={"Origin": own}, body={"token": other})
    other_cookie = other_login.cookies[0].split(";", 1)[0]
    register_actor(paths, "y07-temp2", Role.reviewer)
    for read_path in ("/api/me", "/api/overview"):
        revoked_read = raw(stack.port, "GET", read_path, headers={"Cookie": other_cookie})
        assert revoked_read.status == 200 and "y07-temp2" not in revoked_read.text, read_path
        if read_path == "/api/me":  # said outright: the revoked session is nobody, not the actor it was
            profile = revoked_read.json()
            assert profile["authenticated"] is False and profile["actor_id"] == "(anonymous)", profile
            assert profile["role"] is None and profile["read_only"] is True, profile
        assert (
            e2e.scan_texts({read_path: revoked_read.everything()}, {**stack.forbidden(), "token:old": other})
            == []
        )
    again = raw(stack.port, "GET", "/api/me", headers={"Cookie": cookie})
    assert (
        again.status == 200
        and again.json()["authenticated"] is False
        and again.json()["actor_id"] == "(anonymous)"
    )
    assert (
        raw(stack.port, "POST", "/api/session", headers={"Origin": own}, body={"token": token}).status == 401
    )
    assert (
        raw(stack.port, "POST", "/api/session", headers={"Origin": own}, body={"token": new_token}).status
        == 200
    )
    audit_rows(stack)  # (verifies the chain through the helper's own assertion below)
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
