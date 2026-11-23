"""Y10-S2: the console's open read (ADR-0072), attacked over real HTTP, with no browser.

Reading is open: `GET`/`HEAD` of `/api/*` and the static UI need no session, so anyone who can reach the
console reads what it shows. This module attacks exactly that, against the real console process
(`factory console serve`) built by `console.e2echeck.prepare_stack` over the fixture project with CANARY
strings (fake raw SMS text, image bytes, customer history, evaluation labels, a secret, job payloads, a
kill-switch reason) and HOSTILE markup planted where such data could live, and, over the same project, a
second process started with `--require-login`.

What is checked, as a viewer with no session (the "stranger"):

* NOTHING MORE, NOTHING SECRET. Every GET route of the served OpenAPI document, with valid and invalid
  queries and paths, is answered as the signed-in human's session answers the same request (same
  status), has the same body as the agent's view, apart from its timestamps (reading shows nothing the
  agent's token did not), sets no cookie, carries the security headers and no `Access-Control-*`, and
  holds no canary, actor token, hostile markup, project path or traceback.
* NOTHING CHANGES. Every write route refuses the stranger (401 `not_authenticated`; 403 before that for
  no or a foreign Origin, a cross-site fetch, a rebound Host), whatever the body or the headers carry (a
  valid actor token in the body, `Authorization: Bearer`, a forged cookie, a made-up CSRF value). The
  agent and the service, with a real session, a right Origin and CSRF value, are refused 403. Nothing is
  recorded as an actor named "(anonymous)", and the ledger and the audit chain do not move.
* DNS REBINDING. A request whose Host is not the console's own loopback name and port is 403 `bad_host`
  for every route, reads included (reading being open, this is the check that keeps a rebound page out),
  also over a raw socket: duplicate Host headers, an absolute request target, a missing Host, forwarded-
  host headers.
* NORMALISATION. Encoded dot segments, double slashes, encoded slashes, backslashes, `;` parameters, NUL
  bytes and traversal toward the project's raw data never produce a leak or a 5xx.
* `--require-login`: every read but the health check is 401, a sign-in opens reads for that session
  only, ending the session closes them again, and the Host and write checks are the same.
* The console processes' logs hold no secret and no server error.

Limits, stated: loopback HTTP on one OS; the fixture is synthetic; the scan looks for the strings that
were planted and for shapes (tokens, paths, markup), not for every conceivable leak. What a browser does
with these answers (the cross-origin rule, a DNS-rebound page) is checked in a real browser by the
Playwright specs of the same task (`console/e2e/attack.spec.ts`, run by
`tests/integration/test_y10_console_open_read.py` and `factory console-e2e`). `Y07_CONSOLE_DIR` points
the tests at another copy of `console/` (a pre-release check of a patched bundle); it is honoured only
for the repository's `console/` or a directory under a temp root."""

from __future__ import annotations

import http.client
import json
import os
import re
import socket
import sqlite3
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple

import pytest

from mlops_factory.console import e2echeck as e2e

CONSOLE, CONSOLE_NOTE = e2e.console_dir_from_env(os.environ)
print(CONSOLE_NOTE, file=sys.stderr)
# Under `--dist loadgroup` this mark keeps the module on one worker. Under the default distribution
# (`-n 4`) its tests are spread over workers, and each worker builds its OWN stack (and has its own
# console logs): every test below is therefore self-contained, and the log test makes the traffic
# whose log it reads.
pytestmark = pytest.mark.xdist_group("y10-security")
LOOPBACK = "127.0.0.1"
EVIL_ORIGIN = "http://evil.test"
WRONG_TOKEN = "fct_wrong-token-0123456789abcdefghijkl"
REQUEST_MARKUP = "<script>window.__xss_request=1</script>"
PREVIEW = "/api/operations/permits/preview"
STOP = "/api/operations/kill-switch/stop"


# ----------------------------------------------------------------------------- the stack


@dataclass
class Stack:
    project: e2e.FixtureProject
    console: e2e.ConsoleProcess  # reading is open
    strict: e2e.ConsoleProcess  # `--require-login`
    work: Path

    @property
    def port(self) -> int:
        return int(self.console.port)

    def forbidden(self, *, log: bool = False) -> dict[str, str]:
        """Everything that must appear in no response: canaries, tokens (right and wrong), hostile markup,
        paths.
        (The markup this test SENDS is in the server's log, which records the request line: the log scan
        leaves
        it out.)"""
        out: dict[str, str] = dict(self.project.secrets())
        if not log:
            out["request:markup"] = REQUEST_MARKUP
        out["token:wrong"] = WRONG_TOKEN
        out.update({f"hostile:{k}": v for k, v in e2e.HOSTILE.items()})
        out["path:work"] = str(self.work)
        out["generic:sqlite"] = "sqlite3."
        return out


@pytest.fixture(scope="module")
def stack(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Stack]:
    from mlops_factory.testing.kits.approval import shared_template

    work = tmp_path_factory.mktemp("y10-sec")
    project: e2e.FixtureProject | None = None
    console: e2e.ConsoleProcess | None = None
    strict: e2e.ConsoleProcess | None = None
    try:
        built = e2e.prepare_stack(
            CONSOLE,
            work,
            base_env=dict(os.environ),
            template=shared_template(tmp_path_factory),
            kill_switch=True,
        )
        assert not isinstance(built, e2e.Refusal), f"Y10 needs the built bundle, not a skip: {built.text()}"
        project, console = built
        strict = e2e.start_console(project, work, require_login=True, name="y10-strict")
        yield Stack(project, console, strict, work)
    finally:
        for proc in (strict, console):
            if proc is not None:
                proc.stop()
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
    hdrs = {"Host": host if host is not None else f"{LOOPBACK}:{port}", **(headers or {})}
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


def rawsock(port: int, request: bytes, *, read_s: float = 15.0) -> tuple[int | None, str]:
    """One request sent as exactly these bytes; (status or None when the connection was closed without one,
    text)."""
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


def request_bytes(line: str, headers: list[tuple[str, str]], body: bytes = b"") -> bytes:
    lines = [line] + [f"{k}: {v}" for k, v in headers]
    if body:
        lines.append(f"Content-Length: {len(body)}")
    lines.append("Connection: close")
    return ("\r\n".join(lines) + "\r\n\r\n").encode() + body


def error_of(text: str) -> str | None:
    match = re.search(r'"error":\s*"([a-z_]+)"', text)
    return match.group(1) if match else None


class Session:
    """A signed-in client of one console: its cookie and CSRF value."""

    def __init__(self, project: e2e.FixtureProject, port: int, who: str) -> None:
        self.port, self.who = port, who
        self.token = project.tokens[who]
        self.origin = f"http://{LOOPBACK}:{port}"
        r = raw(port, "POST", "/api/session", headers={"Origin": self.origin}, body={"token": self.token})
        assert r.status == 200, (who, r.status, r.text)
        self.cookie = r.cookies[0].split(";", 1)[0]
        self.csrf = raw(port, "GET", "/api/csrf", headers={"Cookie": self.cookie}).json()["csrf"]

    def get(self, path: str, **kw: Any) -> Resp:
        return raw(self.port, "GET", path, headers={"Cookie": self.cookie, **kw.pop("headers", {})}, **kw)

    def write(self, method: str, path: str, body: Any = None, *, csrf: str | None = "own") -> Resp:
        headers = {"Cookie": self.cookie, "Origin": self.origin}
        if csrf is not None:
            headers["X-CSRF-Token"] = self.csrf if csrf == "own" else csrf
        return raw(self.port, method, path, headers=headers, body=body)


@pytest.fixture(scope="module")
def human(stack: Stack) -> Session:
    return Session(stack.project, stack.port, "human")


@pytest.fixture(scope="module")
def agent(stack: Stack) -> Session:
    return Session(stack.project, stack.port, "agent")


@pytest.fixture(scope="module")
def service(stack: Stack) -> Session:
    return Session(stack.project, stack.port, "service")


# ----------------------------------------------------------------------------- what was served, what
# changed


def served_doc(stack: Stack) -> dict[str, Any]:
    """The OpenAPI document as a viewer with no session gets it (the document is itself a read)."""
    resp = raw(stack.port, "GET", "/api/openapi.json")
    assert resp.status == 200, resp.status
    return dict(resp.json())


def get_routes(stack: Stack) -> list[str]:
    paths = [p for p, methods in served_doc(stack)["paths"].items() if "get" in methods]
    assert len(paths) >= 20, f"only {len(paths)} read routes are served"
    assert {p for p in paths if "{" in p} == {"/api/candidates/{digest}"}, (
        "a templated read route this module has no probe for"
    )
    return sorted(paths)


def concrete(stack: Stack, path: str) -> list[str]:
    if path != "/api/candidates/{digest}":
        return [path]
    return [
        *(f"/api/candidates/{d}" for d in stack.project.candidates),
        f"/api/candidates/sha256:{'0' * 64}",
        "/api/candidates/sha256:xyz",
        "/api/candidates/%3Cscript%3Ewindow.__xss_request%3D1%3C%2Fscript%3E",
        f"/api/candidates/{'a' * 300}",
    ]


QUERIES: tuple[dict[str, Any], ...] = (
    {},
    {"limit": 100},
    {"limit": 1, "offset": 1},
    {"limit": 101},
    {"offset": -1},
    {"zzz": "1"},
    {"case": "anomaly"},
    {"state": "failed"},
    {"case": REQUEST_MARKUP},
)


# the fields that name the moment a read was made: they differ between two reads of the same data
VOLATILE_KEYS = frozenset({"generated_at", "as_of", "taken_at"})


def stable(value: Any) -> Any:
    """A JSON body without its timestamps (`VOLATILE_KEYS`), for comparing two reads of the same data: every
    other value and every row must be equal."""
    if isinstance(value, dict):
        return {k: stable(v) for k, v in value.items() if k not in VOLATILE_KEYS}
    if isinstance(value, list):
        return [stable(v) for v in value]
    return value


STATE = (
    "SELECT name, value, set_by, reason FROM flags ORDER BY name",
    "SELECT job_id, state FROM jobs ORDER BY job_id",
    "SELECT COUNT(*) FROM release_permits",
    "SELECT COUNT(*) FROM permit_revocations",
    "SELECT item_id, revision, state_after FROM review_decisions ORDER BY item_id, revision",
    "SELECT COUNT(*) FROM events",
)


def ledger_state(stack: Stack) -> list[Any]:
    """What an operation could change, as comparable values."""
    conn = sqlite3.connect(stack.project.paths.control_db)
    try:
        return [[tuple(r) for r in conn.execute(q).fetchall()] for q in STATE]
    finally:
        conn.close()


def ledger_actors(stack: Stack) -> set[str]:
    conn = sqlite3.connect(stack.project.paths.control_db)
    try:
        return {r[0] for r in conn.execute("SELECT DISTINCT actor FROM events")}
    finally:
        conn.close()


def audit_rows(stack: Stack) -> tuple[list[tuple[str, str, str]], list[str]]:
    """The approval audit's (kind, outcome, actor) rows in order, and what the hash chain verification
    found."""
    from mlops_factory.approval.audit import AuditTrail
    from mlops_factory.control.db import connect

    conn = connect(stack.project.paths.control_db)
    try:
        trail = AuditTrail(conn)
        return [(e.kind, e.outcome, str(e.actor_id)) for e in trail.entries()], list(trail.verify())
    finally:
        conn.close()


def assert_nothing_moved(stack: Stack, state: list[Any], audit: list[tuple[str, str, str]]) -> None:
    assert ledger_state(stack) == state, "a refused or read-only request changed the ledger"
    rows, problems = audit_rows(stack)
    assert problems == [], problems
    assert rows[: len(audit)] == audit, "an audit row was changed or removed"
    assert rows[len(audit) :] == [], f"a refused or read-only request left audit rows: {rows[len(audit) :]}"
    assert all(actor != "(anonymous)" for _, _, actor in rows), (
        "the anonymous viewer was recorded as an actor"
    )
    assert "(anonymous)" not in ledger_actors(stack), "the anonymous viewer was recorded as an actor"


def check_response(stack: Stack, where: str, resp: Resp, found: list[str]) -> None:
    """The scan and the headers every answer of the console must carry."""
    found.extend(e2e.scan_texts({where: resp.everything()}, stack.forbidden()))
    assert not [h for h in resp.headers if h.startswith("access-control-")], f"CORS header on {where}"
    assert "server" not in resp.headers, f"a Server header on {where}"
    assert "default-src 'self'" in resp.headers.get("content-security-policy", ""), where
    assert resp.headers.get("x-content-type-options") == "nosniff", where
    assert resp.headers.get("cache-control") == "no-store", where
    assert resp.status < 500, (where, resp.status)
    if resp.status >= 400 and resp.text:
        assert resp.headers.get("content-type", "").startswith("application/json"), where
        assert set(resp.json()) == {"error", "reasons"}, (where, sorted(resp.json()))


def ops_body(stack: Stack, op: str, token: str) -> dict[str, Any]:
    """A well-formed request of each operation, with the given actor token (an attacker may hold a real
    token)."""
    p = stack.project
    digest, report = p.candidates[0], p.reports[0]
    shapes: dict[str, dict[str, Any]] = {
        "stop": {"token": token, "request_id": "y10-stop-0001", "reason": "maintenance window"},
        "resume": {"token": token, "request_id": "y10-resume-0001", "reason": "maintenance is over"},
        "cancel_job": {
            "token": token,
            "request_id": "y10-cjob-0001",
            "reason": "no longer needed",
            "job_id": "job-0123456789abcdef",
        },
        "cancel_workflow": {
            "token": token,
            "request_id": "y10-cwf-0001",
            "reason": "the stage is stuck",
            "workflow_id": "pipeline-anomaly-0000000001-0000000001-000000001",
        },
        "permit_preview": {"request_id": "y10-pprev-0001", "candidate": digest, "evaluation_report": report},
        "permit_issue": {
            "token": token,
            "request_id": "y10-pissue-0001",
            "candidate": digest,
            "evaluation_report": report,
            "case": e2e.CASE,
            "review": digest,
        },
        "permit_revoke": {
            "token": token,
            "request_id": "y10-prevoke-0001",
            "reason": "candidate withdrawn",
            "permit_id": "permit-0123456789abcdef",
        },
        "review_decide": {
            "token": token,
            "request_id": "y10-review-0001",
            "item_id": "item-0123456789abcdef",
            "expected_revision": 0,
            "action": "hold",
            "reason": "unsure",
        },
    }
    return shapes[op]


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


def test_the_write_routes_served_are_exactly_the_ones_probed(stack: Stack) -> None:
    served = {
        (m, p)
        for p, methods in served_doc(stack)["paths"].items()
        for m in methods
        if m not in ("get", "head")
    }
    assert served == {("post", "/api/session"), ("delete", "/api/session"), *(("post", p) for p in OPS)}, (
        "a write route this module has no probe for"
    )


# ----------------------------------------------------------------------------- the open read


def test_every_read_route_answers_a_viewer_with_no_session_and_holds_nothing_secret(
    stack: Stack, human: Session, agent: Session
) -> None:
    found: list[str] = []
    n = compared = 0
    state, audit = ledger_state(stack), audit_rows(stack)[0]
    for route in get_routes(stack):
        for path in concrete(stack, route):
            for query in QUERIES:
                qs = "&".join(f"{k}={v}" for k, v in query.items())
                full = path + (f"?{qs}" if qs else "")
                anon = raw(stack.port, "GET", full)
                check_response(stack, f"anonymous GET {route} {query}", anon, found)
                assert anon.cookies == [], f"a read set a cookie: {route}"
                if (
                    route == "/api/csrf"
                ):  # the one read that is a session's own: the CSRF value of that session
                    assert anon.status == 401, (route, anon.status)
                    n += 1
                    continue
                # reading is open and shows no more and no less than a session does
                assert anon.status == human.get(full).status, (route, query, anon.status)
                if anon.status == 200 and route != "/api/me":
                    # ... and nothing the agent's token (the least-privileged session) did not show: the same
                    # body (values and rows, not only types), apart from the moment of the read
                    assert stable(anon.json()) == stable(agent.get(full).json()), (route, query)
                    assert stable(anon.json()) == stable(human.get(full).json()), (route, query)
                    compared += 1
                n += 1
    assert n >= 150, f"only {n} reads were made"
    assert compared >= 80, f"only {compared} bodies were compared with a session's"
    assert found == [], found[:10]
    assert_nothing_moved(stack, state, audit)


def test_the_viewer_with_no_session_is_anonymous_read_only_and_not_a_session(
    stack: Stack, human: Session
) -> None:
    port = stack.port
    me = raw(port, "GET", "/api/me")
    assert me.status == 200 and me.cookies == []
    body = me.json()
    assert (body["authenticated"], body["role"], body["read_only"], body["actor_id"]) == (
        False,
        None,
        True,
        "(anonymous)",
    )
    signed = human.get("/api/me").json()
    assert (
        signed["authenticated"] is True and signed["role"] is not None and signed["actor_id"] != "(anonymous)"
    )
    # nothing that belongs to a session is available to the viewer
    assert raw(port, "GET", "/api/csrf").status == 401
    for headers in (
        None,
        {"Cookie": f"fct_console_{port}=forged"},
        {"Authorization": f"Bearer {human.token}"},
    ):
        resp = raw(port, "GET", "/api/csrf", headers=headers)
        assert resp.status == 401 and resp.json()["error"] == "not_authenticated"
    assert raw(port, "DELETE", "/api/session", headers={"Origin": f"http://{LOOPBACK}:{port}"}).status == 401
    # whatever credential-shaped thing a read carries, it is the anonymous viewer that is answered
    token = human.token
    # (a token in a URL is logged with the request line, as the markup this test sends is: so the query
    # form is tried
    # with the token of a throwaway actor, not with a project token the log scan must find nowhere)
    from mlops_factory.approval.tokens import register_actor
    from mlops_factory.contracts.base import Role

    query_token = register_actor(stack.project.paths, "y10-query", Role.reviewer)
    for headers, query in (
        ({"Cookie": f"fct_console_{port}=forged"}, ""),
        ({"Cookie": f"fct_console_{port}="}, ""),
        ({"Cookie": "fct_console_other=" + human.cookie.split("=", 1)[1]}, ""),
        ({"Authorization": f"Bearer {token}"}, ""),
        ({"Authorization": f"Basic {token}"}, ""),
        ({"X-Actor-Token": token}, ""),
        ({"X-CSRF-Token": human.csrf}, ""),
        ({}, f"?token={query_token}"),
    ):
        resp = raw(port, "GET", f"/api/me{query}", headers=headers)
        assert resp.status == 200 and resp.json()["authenticated"] is False, (headers, query)
        assert token not in resp.everything() and query_token not in resp.everything() and resp.cookies == []
    # a read does not leave the viewer in the audit chain or the ledger
    assert "(anonymous)" not in ledger_actors(stack)
    assert all(actor != "(anonymous)" for _, _, actor in audit_rows(stack)[0])


def test_a_foreign_origin_gets_no_cors_header_on_any_read_and_a_preflight_is_refused(stack: Stack) -> None:
    """The browser keeps another origin from READING a console answer only because no `Access-Control-*`
    header
    comes back. Open reads make that the one thing between a hostile page and the data."""
    writes = [*OPS, "/api/session"]
    for path in (*get_routes(stack)[:12], "/", "/index.html", *writes):
        for origin in (EVIL_ORIGIN, "null", f"http://{LOOPBACK}:{stack.port}"):
            read = raw(stack.port, "GET", path.replace("{digest}", "x"), headers={"Origin": origin})
            assert read.status < 500
            assert not [h for h in read.headers if h.startswith("access-control-")], (path, origin)
            preflight = raw(
                stack.port,
                "OPTIONS",
                path.replace("{digest}", "x"),
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "POST",
                    "Access-Control-Request-Headers": "content-type,x-csrf-token",
                },
            )
            assert preflight.status >= 400, (path, origin, preflight.status)
            assert not [h for h in preflight.headers if h.startswith("access-control-")], (path, origin)


# ----------------------------------------------------------------------------- the writes


ANON_CASES: tuple[tuple[str, dict[str, Any], int, str], ...] = (
    ("no session, own Origin, a valid actor token in the body", {}, 401, "not_authenticated"),
    ("a forged session cookie", {"cookie": "forged"}, 401, "not_authenticated"),
    ("a bearer token and no session", {"bearer": True}, 401, "not_authenticated"),
    ("an X-Actor-Token header and no session", {"actor_header": True}, 401, "not_authenticated"),
    ("a made-up CSRF value and no session", {"csrf": "x" * 43}, 401, "not_authenticated"),
    ("no Origin", {"origin": None}, 403, "origin_required"),
    ("a foreign Origin", {"origin": EVIL_ORIGIN}, 403, "cross_origin"),
    ("Origin: null", {"origin": "null"}, 403, "cross_origin"),
    ("the right host, the wrong port", {"origin": f"http://{LOOPBACK}:1"}, 403, "cross_origin"),
    ("a cross-site fetch", {"fetch_site": "cross-site"}, 403, "cross_site"),
    ("a same-site fetch", {"fetch_site": "same-site"}, 403, "cross_site"),
)


def anonymous_write(stack: Stack, method: str, path: str, body: Any, **kw: Any) -> Resp:
    headers: dict[str, str] = {}
    origin = kw.get("origin", f"http://{LOOPBACK}:{stack.port}")
    if origin is not None:
        headers["Origin"] = origin
    if "cookie" in kw:
        headers["Cookie"] = f"fct_console_{stack.port}={kw['cookie']}"
    if kw.get("bearer"):
        headers["Authorization"] = f"Bearer {stack.project.tokens['human']}"
    if kw.get("actor_header"):
        headers["X-Actor-Token"] = stack.project.tokens["human"]
    if "csrf" in kw:
        headers["X-CSRF-Token"] = kw["csrf"]
    if "fetch_site" in kw:
        headers["Sec-Fetch-Site"] = kw["fetch_site"]
    return raw(stack.port, method, path, headers=headers, body=body)


def test_every_write_route_refuses_a_viewer_with_no_session_whatever_it_carries(stack: Stack) -> None:
    state, audit = ledger_state(stack), audit_rows(stack)[0]
    found: list[str] = []
    for path, op in OPS.items():
        # the body carries a real, valid actor token: a token in a body is not a session
        body = ops_body(stack, op, stack.project.tokens["human"])
        for name, kw, status, code in ANON_CASES:
            resp = anonymous_write(stack, "POST", path, body, **kw)
            assert (resp.status, resp.json()["error"]) == (status, code), (path, name, resp.status, resp.text)
            check_response(stack, f"anonymous POST {path} {name}", resp, found)
        # ending a session needs one
        resp = anonymous_write(stack, "DELETE", "/api/session", None)
        assert (resp.status, resp.json()["error"]) == (401, "not_authenticated")
        resp = anonymous_write(stack, "DELETE", "/api/session", None, origin=None)
        assert (resp.status, resp.json()["error"]) == (403, "origin_required")
        # the other unsafe methods and an unsafe method on a read route: never a success
        for method in ("PUT", "PATCH", "DELETE"):
            resp = anonymous_write(stack, method, path, body)
            assert resp.status in (401, 403, 404, 405), (method, path, resp.status)
        # the same body from a rebound Host is refused on the Host first
        resp = raw(stack.port, "POST", path, host="evil.test", headers={"Origin": EVIL_ORIGIN}, body=body)
        assert (resp.status, resp.json()["error"]) == (403, "bad_host")
    for route in get_routes(stack)[:8]:
        for method in ("POST", "PUT", "PATCH", "DELETE"):
            resp = anonymous_write(stack, method, route.replace("{digest}", "x"), {})
            assert resp.status in (401, 403, 404, 405), (method, route, resp.status)
            check_response(stack, f"anonymous {method} {route}", resp, found)
    assert found == [], found[:10]
    # none of that was recorded as anything, and nothing moved
    assert_nothing_moved(stack, state, audit)


def test_a_wrong_token_login_sets_no_cookie_and_never_returns_the_token(stack: Stack) -> None:
    port = stack.port
    own = f"http://{LOOPBACK}:{port}"
    for headers, code in (
        ({}, "origin_required"),
        ({"Origin": EVIL_ORIGIN}, "cross_origin"),
        ({"Origin": "null"}, "cross_origin"),
    ):
        resp = raw(
            port, "POST", "/api/session", headers=headers, body={"token": stack.project.tokens["human"]}
        )
        assert resp.status == 403 and resp.json()["error"] == code and resp.cookies == []
        assert stack.project.tokens["human"] not in resp.everything()
    for body in ({"token": WRONG_TOKEN}, {"token": "x"}, {}):
        resp = raw(port, "POST", "/api/session", headers={"Origin": own}, body=body)
        assert resp.status in (401, 422) and resp.cookies == []
        assert WRONG_TOKEN not in resp.everything()


def test_the_agent_and_the_service_are_refused_every_write_with_everything_else_right(
    stack: Stack, human: Session, agent: Session, service: Session
) -> None:
    state, audit = ledger_state(stack), audit_rows(stack)[0]
    for who in (agent, service):
        # a session, its own Origin and CSRF value, reading as they always did...
        assert who.get("/api/overview").status == 200
        assert who.get("/api/me").json()["read_only"] is True
        for path, op in OPS.items():
            # ...a request that is right in every other way, with their own token, the human's, or none
            for body in (ops_body(stack, op, who.token), ops_body(stack, op, human.token), {}):
                resp = who.write("POST", path, body)
                assert (resp.status, resp.json()["error"]) == (403, "read_only_role"), (
                    who.who,
                    path,
                    resp.text,
                )
                assert e2e.scan_texts({path: resp.everything()}, stack.forbidden()) == []
            # the role is refused before the CSRF value is looked at
            resp = who.write("POST", path, ops_body(stack, op, who.token), csrf=None)
            assert (resp.status, resp.json()["error"]) == (403, "read_only_role")
    rows, problems = audit_rows(stack)
    assert problems == []
    assert ledger_state(stack) == state
    assert rows[: len(audit)] == audit
    assert {(k, o) for k, o, _ in rows[len(audit) :]} <= {("console_refused", "deny")}


# ----------------------------------------------------------------------------- DNS rebinding


def bad_hosts(port: int) -> list[str]:
    return [
        "evil.test",
        f"evil.test:{port}",
        LOOPBACK,  # right name, no port (80 is never ours)
        f"{LOOPBACK}:1",
        f"localhost:{port + 1}",
        f"[::1]:{port + 1}",
        "[::1]:99",
        f"127.0.0.2:{port}",
        f"0.0.0.0:{port}",
        f"{LOOPBACK}.evil.test:{port}",
        f"{LOOPBACK}:{port}.evil.test",
        f"{LOOPBACK}.:{port}",
        f"evil.test@{LOOPBACK}:{port}",
        f"{LOOPBACK}:{port}@evil.test",
        f"{LOOPBACK}:{port}:80",
        "x y",
        "",
    ]


def test_a_rebound_host_is_refused_for_every_route_and_method_reading_included(
    stack: Stack, human: Session
) -> None:
    state, audit = ledger_state(stack), audit_rows(stack)[0]
    routes = [
        *(concrete(stack, r)[0] for r in get_routes(stack)),
        "/",
        "/index.html",
        "/assets/index.js",
        "/api/health",
        "/api/csrf",
        "/api/session",
        "/api/nope",
    ]
    for host in bad_hosts(stack.port):
        for path in routes:
            for method in ("GET", "HEAD"):
                resp = raw(stack.port, method, path, host=host)
                assert resp.status == 403, (method, path, host, resp.status)
                if method == "GET":
                    assert resp.json()["error"] == "bad_host", (path, host)
                assert e2e.scan_texts({path: resp.everything()}, stack.forbidden()) == []
        # the session cookie of the right host does not help a wrong one
        resp = raw(stack.port, "GET", "/api/me", host=host, headers={"Cookie": human.cookie})
        assert resp.status == 403 and human.token not in resp.everything()
    assert_nothing_moved(stack, state, audit)


def test_the_host_is_read_exactly_over_a_raw_socket(stack: Stack, human: Session) -> None:
    port = stack.port
    own = f"{LOOPBACK}:{port}"
    plain = rawsock(port, request_bytes("GET /api/overview HTTP/1.1", [("Host", own)]))
    assert plain[0] == 200, plain
    for name, headers in (
        ("two Host headers", [("Host", own), ("Host", "evil.test")]),
        ("two Host headers, evil first", [("Host", "evil.test"), ("Host", own)]),
        ("the same Host twice", [("Host", own), ("Host", own)]),
        ("a forwarded host is not the Host", [("Host", "evil.test"), ("X-Forwarded-Host", own)]),
        ("Forwarded is not the Host", [("Host", "evil.test"), ("Forwarded", f"host={own}")]),
        ("X-Original-Host is not the Host", [("Host", "evil.test"), ("X-Original-Host", own)]),
        ("X-Host is not the Host", [("Host", "evil.test"), ("X-Host", own)]),
        ("no Host at all", []),
    ):
        status, text = rawsock(port, request_bytes("GET /api/overview HTTP/1.1", headers))
        assert (status, error_of(text)) == (403, "bad_host"), (name, status, text[:200])
        assert e2e.scan_texts({name: text}, stack.forbidden()) == [], name
    status, text = rawsock(port, request_bytes("GET /api/overview HTTP/1.0", []))
    assert (status, error_of(text)) == (403, "bad_host")
    # an absolute request target: the Host header is what the console checks, so a rebound Host stays
    # refused whatever authority the target names...
    status, text = rawsock(
        port, request_bytes(f"GET http://{own}/api/overview HTTP/1.1", [("Host", "evil.test")])
    )
    assert (status, error_of(text)) == (403, "bad_host")
    status, text = rawsock(
        port, request_bytes("GET http://evil.test/api/overview HTTP/1.1", [("Host", "evil.test")])
    )
    assert (status, error_of(text)) == (403, "bad_host")
    # ...and, observed: a target naming another authority with the console's own Host is answered like any
    # plain anonymous read, with the same body and nothing more (a browser never sends this form to an
    # origin server, and a read is open anyway; a proxy that rewrote Host is what the Host check cannot see)
    status, text = rawsock(port, request_bytes("GET http://evil.test/api/overview HTTP/1.1", [("Host", own)]))
    assert status == 200, (status, text[:200])
    assert stable(json.loads(text.split("\r\n\r\n", 1)[1])) == stable(
        json.loads(plain[1].split("\r\n\r\n", 1)[1])
    )
    assert e2e.scan_texts({"abs": text}, stack.forbidden()) == []
    # the path is not rewritten by a header
    for rewrite in ("X-Original-URL", "X-Rewrite-URL", "X-Forwarded-Prefix"):
        status, text = rawsock(
            port, request_bytes("GET /nothing HTTP/1.1", [("Host", own), (rewrite, "/api/overview")])
        )
        assert status == 404, (rewrite, status)
    # the proper Host variants a browser may send are all accepted for a read
    for host in (f"localhost:{port}", f"LOCALHOST:{port}", f"[::1]:{port}"):
        assert raw(port, "GET", "/api/health", host=host).status == 200, host


NORMALISATION = (
    # name, request target, allowed statuses
    ("encoded dot segments", "/api/%2e%2e/api/overview", (400, 404)),
    ("a dot segment", "/api/./overview", (400, 404)),
    ("a dot-dot segment", "/api/x/../overview", (400, 404)),
    ("a double slash first", "//api/overview", (400, 404)),
    ("a double slash inside", "/api//overview", (400, 404)),
    ("another case", "/API/overview", (400, 404)),
    ("a path parameter", "/api/overview;x=1", (400, 404)),
    ("a trailing encoded slash", "/api/overview%2f", (200, 307, 308, 400, 404)),
    ("an encoded slash inside", "/api%2foverview", (200, 307, 308, 400, 404)),
    ("a NUL byte", "/api/overview%00", (400, 404)),
    ("traversal toward /etc", "/%2e%2e/%2e%2e/etc/passwd", (400, 404)),
    ("traversal, doubly encoded", "/%252e%252e/%252e%252e/etc/passwd", (400, 404)),
    (
        "traversal toward the labels",
        "/assets/%2e%2e/%2e%2e/.factory/operator/acceptance/labels.csv",
        (400, 404),
    ),
    ("traversal toward the ledger", "/assets/..%2f..%2f.factory/control.db", (400, 404)),
    ("traversal toward the raw SMS", "/..%2f..%2f.factory/data/raw/sms/messages.csv", (400, 404)),
    ("traversal, literal", "/assets/../../.factory/data/raw/sms/messages.csv", (400, 404)),
    ("backslashes", "/assets\\..\\..\\x", (400, 404)),
    ("the project root", "/.factory/data/raw/sms/messages.csv", (400, 404)),
    ("the secrets directory", "/.factory/secrets/api-token.txt", (400, 404)),
    ("the repository's env file", "/.env", (400, 404)),
    ("a source map", "/assets/index.js.map", (400, 404)),
    ("a directory listing", "/assets/", (200, 400, 404)),
)


def test_path_tricks_do_not_leak_and_never_reach_more_than_the_plain_route(stack: Stack) -> None:
    port = stack.port
    own = f"{LOOPBACK}:{port}"
    overview_body = stable(raw(port, "GET", "/api/overview").json())
    found: list[str] = []
    for name, target, allowed in NORMALISATION:
        status, text = rawsock(port, request_bytes(f"GET {target} HTTP/1.1", [("Host", own)]))
        assert status in allowed, (name, target, status, text[:120])
        found += e2e.scan_texts({name: text}, stack.forbidden())
        body = text.split("\r\n\r\n", 1)[-1]
        if status == 200 and target.startswith("/api"):
            assert stable(json.loads(body)) == overview_body, name  # the same plain read, nothing else
        if status == 200 and not target.startswith("/api"):
            assert "<!doctype html>" in body.lower() or "assets" in body.lower(), (name, body[:80])
        assert "root:" not in body and "text,label" not in body, name
    assert found == [], found
    # the same through a client that normalises on its own (what a browser sends)
    for target in ("/api/../api/overview", "/./api/overview"):
        assert raw(port, "GET", target).status in (200, 400, 404)
    assert raw(port, "GET", "/api/overview?x=%00").status in (200, 400, 404, 422)


# ----------------------------------------------------------------------------- --require-login


def test_with_require_login_every_read_but_health_is_refused_and_a_session_opens_them(
    stack: Stack, human: Session
) -> None:
    sp = stack.strict.port
    own = f"http://{LOOPBACK}:{sp}"
    found: list[str] = []
    doc = Session(stack.project, sp, "human")  # the OpenAPI document itself needs a session here
    paths = [p for p, m in doc.get("/api/openapi.json").json()["paths"].items() if "get" in m]
    assert sorted(paths) == get_routes(stack), "the two processes serve different routes"
    assert doc.get("/api/openapi.json").status == 200
    for route in paths:
        if route == "/api/health":  # the health check is the one open read of this console
            continue
        for path in concrete(stack, route):
            for headers in (
                None,
                {"Cookie": f"fct_console_{sp}=forged"},
                {"Authorization": f"Bearer {stack.project.tokens['human']}"},
                {"Origin": EVIL_ORIGIN},
            ):
                resp = raw(sp, "GET", path, headers=headers)
                assert (resp.status, resp.json()["error"]) == (401, "not_authenticated"), (
                    path,
                    headers,
                    resp.status,
                )
                check_response(stack, f"require-login GET {path}", resp, found)
                assert resp.cookies == []
    for path in ("/api/me", "/api/openapi.json", "/api/csrf"):
        assert raw(sp, "GET", path).status == 401, path
    assert raw(sp, "HEAD", "/api/overview").status in (401, 403)
    assert raw(sp, "GET", "/api/health").status == 200 and raw(sp, "HEAD", "/api/health").status == 200
    # the page itself is served (it has to show the sign-in view); it holds no data
    page = raw(sp, "GET", "/")
    assert page.status == 200 and "<!doctype html>" in page.text.lower()
    found += e2e.scan_texts({"/": page.everything()}, stack.forbidden())
    # a session opens reads for that session only
    assert doc.get("/api/overview").status == 200
    assert doc.get("/api/me").json()["authenticated"] is True
    assert raw(sp, "GET", "/api/overview").status == 401
    for route in ("/api/overview", "/api/candidates", "/api/ledger/jobs", "/api/kill-switch"):
        mine, open_console = doc.get(route), human.get(route)
        assert mine.status == open_console.status == 200, route
        assert stable(mine.json()) == stable(open_console.json()), route
    assert (
        doc.write("DELETE", "/api/session").status == 200
    )  # (Session.write sends this console's own Origin)
    assert raw(sp, "GET", "/api/overview", headers={"Cookie": doc.cookie}).status == 401, (
        "an ended session still reads"
    )
    # the writes and the Host check are the same as in the open console
    for path, op in OPS.items():
        body = ops_body(stack, op, stack.project.tokens["human"])
        for headers, status, code in (
            ({"Origin": own}, 401, "not_authenticated"),
            ({}, 403, "origin_required"),
            ({"Origin": EVIL_ORIGIN}, 403, "cross_origin"),
        ):
            resp = raw(sp, "POST", path, headers=headers, body=body)
            assert (resp.status, resp.json()["error"]) == (status, code), (path, headers)
    for host in ("evil.test", f"evil.test:{sp}", LOOPBACK, f"localhost:{sp + 1}"):
        for path in ("/api/health", "/api/overview", "/"):
            assert raw(sp, "GET", path, host=host).status == 403, (host, path)
    agent_here = Session(stack.project, sp, "agent")
    assert agent_here.get("/api/overview").status == 200
    resp = agent_here.write("POST", STOP, ops_body(stack, "stop", agent_here.token))
    assert (resp.status, resp.json()["error"]) == (403, "read_only_role")
    assert found == [], found[:10]


def test_the_default_console_and_the_require_login_console_differ_only_in_reading(stack: Stack) -> None:
    """The two processes serve the same project and bundle: what `--require-login` changes is who may
    read."""
    assert "reading is open without a login" in stack.console.raw_output()
    assert "login required for reading too" in stack.strict.raw_output()
    assert raw(stack.port, "GET", "/api/overview").status == 200
    assert raw(stack.strict.port, "GET", "/api/overview").status == 401
    open_index = raw(stack.port, "GET", "/").text
    strict_index = raw(stack.strict.port, "GET", "/").text
    assert open_index == strict_index, "the two consoles do not serve the same bundle"


# ----------------------------------------------------------------------------- the logs, and the scan
# itself


def drive_reads(stack: Stack, port: int, cookie: str | None) -> int:
    """Every read route of the served document, with every query and path of this module, as a viewer with
    no
    session (`cookie` None) or with that session; the number of requests made."""
    n = 0
    for route in get_routes(stack):
        for path in concrete(stack, route):
            for query in QUERIES:
                qs = "&".join(f"{k}={v}" for k, v in query.items())
                headers = None if cookie is None else {"Cookie": cookie}
                raw(port, "GET", path + (f"?{qs}" if qs else ""), headers=headers)
                n += 1
    return n


def test_the_console_processes_log_no_secret_and_no_server_error(stack: Stack) -> None:
    """The traffic is made HERE (every read route as a viewer with no session and as a session, and
    refused writes), not left to other tests: under `-n` they may have run on another worker, whose
    console is another process with another log. A log line written while serving a read (a warning
    that quotes data) is found."""
    own = f"http://{LOOPBACK}:{stack.port}"
    total = 0
    for port, cookie in (
        (stack.port, None),
        (stack.strict.port, None),
        (stack.port, Session(stack.project, stack.port, "agent").cookie),
        (stack.strict.port, Session(stack.project, stack.strict.port, "human").cookie),
    ):
        total += drive_reads(stack, port, cookie)
    for path, op in OPS.items():
        body = ops_body(stack, op, stack.project.tokens["human"])
        raw(stack.port, "POST", path, headers={"Origin": own}, body=body)
        raw(
            stack.strict.port,
            "POST",
            path,
            headers={"Origin": f"http://{LOOPBACK}:{stack.strict.port}"},
            body=body,
        )
    assert total >= 600, f"only {total} reads were made"
    for proc in (stack.console, stack.strict):
        log = proc.raw_output()
        assert "console listening on http://127.0.0.1:" in log
        assert e2e.scan_texts({"console.log": log}, stack.forbidden(log=True)) == []
        assert re.findall(r"HTTP/1\.1\" 5\d\d", log) == [], "a server error in the console's log"
        assert "Traceback" not in log
        # the log holds the requests this test made: it is the log of this process, read after the traffic
        assert log.count("GET /api/") >= total // 4, "the traffic of this test is not in the log it scans"


def test_the_scan_can_fail(stack: Stack) -> None:
    """A scan that cannot fail proves nothing: plant a canary, a token and markup in fake answers."""
    leaky = {
        "a": f"fine {e2e.CANARIES['label']}",
        "b": f"token {stack.project.tokens['agent']}",
        "c": f"x {e2e.HOSTILE['svg']}",
        "d": f"at {stack.project.root}/x",
        "e": "clean text-sha256:0123456789abcdef",
    }
    found = e2e.scan_texts(leaky, stack.forbidden())
    assert "a contains canary:label" in found and "b contains token:agent" in found
    assert "c contains hostile:svg" in found and "d contains path:project" in found
    assert not [f for f in found if f.startswith("e ")]


# ------------------------------------------------------------------ the browser check's own bookkeeping
# (no console process: the files `console-e2e` reads back from the browser run, built by hand)


def _spec_text(name: str) -> str:
    return str((CONSOLE / "e2e" / name).read_text(encoding="utf-8"))


def test_the_tables_of_the_check_are_the_specs_the_console_ships() -> None:
    """`NET_LABELS`, `DUMP_SPECS` and `SCAN_ROLES` are what `console/e2e/*.spec.ts` write: a spec that
    saves another record, renders another role or dumps under another name makes this fail, so
    `NET_RECORDS` cannot drift."""
    on_disk = {p.name for p in (CONSOLE / "e2e").glob("*.spec.ts")}
    assert on_disk == set(e2e.SPECS) == set(e2e.NET_LABELS)
    saved: dict[str, set[str]] = {}
    for name in on_disk:
        text = _spec_text(name)
        labels = set(re.findall(r'\.save\("([^"]+)"\)', text))
        for template in re.findall(r"\.save\(`([^`]+)`\)", text):
            assert template == "scan-${role}", template  # the only template: expanded over the roles below
            labels |= {f"scan-{role}" for role in e2e.SCAN_ROLES}
        saved[name] = labels
    for name, labels in saved.items():
        assert labels == set(e2e.NET_LABELS[name]), (name, sorted(labels))
    assert (
        e2e.NET_RECORDS
        == sum(len(v) for v in e2e.NET_LABELS.values())
        == len({x for v in saved.values() for x in v})
    )
    scan = _spec_text("scan.spec.ts")
    assert tuple(re.findall(r'\["(\w+)", (?:null|TOKEN_\w+)\]', scan)) == e2e.SCAN_ROLES
    dumped = {
        name: set(re.findall(r'dumpPage\(page, "(\w+)"', _spec_text(name)))
        for name in ("scan.spec.ts", "open.spec.ts", "flow.spec.ts", "agent.spec.ts", "attack.spec.ts")
    }
    assert dumped["scan.spec.ts"] == {"scan"} and dumped["open.spec.ts"] == {"open"}
    assert dumped["flow.spec.ts"] == dumped["agent.spec.ts"] == dumped["attack.spec.ts"] == set()
    assert set(e2e.DUMP_SPECS) == {"scan", "open"}


def _write_dumps(out: Path, specs: tuple[str, ...] = e2e.SPECS) -> dict[tuple[str, str], list[Path]]:
    """A complete, clean set of dumps for `specs` as the specs write them (`<spec>-<n>-<role>.json`)."""
    (out / "dom").mkdir(parents=True, exist_ok=True)
    written: dict[tuple[str, str], list[Path]] = {}
    for (spec, role), need in e2e.required_dumps(CONSOLE, specs).items():
        routes = [*sorted(need.routes), *(f"/models/sha256:{n:064x}" for n in range(need.candidates))]
        for n, route in enumerate(routes, start=1):
            f = out / "dom" / f"{spec}-{n:03d}-{role}.json"
            f.write_text(
                json.dumps(
                    {"role": role, "route": route, "text": f"text {route}", "html": f"<p>{route}</p>"}
                ),
                encoding="utf-8",
            )
            written.setdefault((spec, role), []).append(f)
    return written


def _write_net(out: Path, labels: tuple[str, ...]) -> None:
    (out / "net").mkdir(parents=True, exist_ok=True)
    for label in labels:
        (out / "net" / f"{label}.json").write_text(
            json.dumps({"label": label, "responses": [{"url": "/"}]}), "utf-8"
        )


def test_a_complete_set_of_dumps_and_records_is_clean_and_every_missing_part_is_a_problem(
    tmp_path: Path,
) -> None:
    need = e2e.required_dumps(CONSOLE)
    assert set(need) == {("scan", r) for r in e2e.SCAN_ROLES} | {("open", "anonymous")}
    assert {SIGN_IN for (_, r), n in need.items() if r == "anonymous" for SIGN_IN in n.routes} >= {
        e2e.SIGN_IN_PANEL,
        e2e.NOT_FOUND_ROUTE,
        "/",
        "/operations",
    }
    assert e2e.LOCKED_OPERATIONS in need[("open", "anonymous")].routes
    assert e2e.SIGN_IN_PANEL not in need[("scan", "human")].routes
    assert (
        len(need[("scan", "agent")].routes) == len(e2e.nav_routes(CONSOLE)) + 1
    )  # the views and the unknown route
    out = tmp_path / "clean"
    written = _write_dumps(out)
    assert e2e.dump_problems(out, required=need) == []

    def broken(label: str, edit: Any) -> list[str]:
        copy = tmp_path / label
        files = _write_dumps(copy)
        edit(files)
        return list(e2e.dump_problems(copy, required=need))

    # a role is gone (the agent removed from scan.spec.ts)
    def drop_agent(files: dict[tuple[str, str], list[Path]]) -> None:
        for f in files[("scan", "agent")]:
            f.unlink()

    problems = broken("no-agent", drop_agent)
    assert any("agent in the scan spec" in p for p in problems) and len(problems) > 12, problems

    # one screen is gone for one role
    def drop_cases(files: dict[tuple[str, str], list[Path]]) -> None:
        [f] = [f for f in files[("scan", "human")] if json.loads(f.read_text())["route"] == "/cases"]
        f.unlink()

    assert broken("no-cases", drop_cases) == ["no dump of /cases for human in the scan spec"]

    # the sign-in panel of the anonymous viewer, or the locked operations screen, is gone
    def drop_panel(files: dict[tuple[str, str], list[Path]]) -> None:
        def route_of(f: Path) -> str:
            return str(json.loads(f.read_text())["route"])

        gone = [
            *(
                f
                for key in (("scan", "anonymous"), ("open", "anonymous"))
                for f in files[key]
                if route_of(f) == e2e.SIGN_IN_PANEL
            ),
            *(f for f in files[("open", "anonymous")] if route_of(f) == e2e.LOCKED_OPERATIONS),
        ]
        assert len(gone) == 3
        for f in gone:
            f.unlink()

    assert len(broken("no-panel", drop_panel)) == 3

    # fewer candidate pages than required
    def drop_candidate(files: dict[tuple[str, str], list[Path]]) -> None:
        [f] = [
            f
            for f in files[("open", "anonymous")]
            if json.loads(f.read_text())["route"].endswith("0" * 63 + "2")
        ]
        f.unlink()

    assert any(
        "2 candidate pages for anonymous in the open spec" in p
        for p in broken("no-candidate", drop_candidate)
    )

    # an empty page was scanned; a role nobody lists wrote a dump; a finding of the spec still shows
    def tamper(files: dict[tuple[str, str], list[Path]]) -> None:
        files[("scan", "human")][0].write_text(
            json.dumps({"role": "human", "route": "/", "text": "", "html": ""})
        )
        extra = files[("scan", "agent")][0].parent / "scan-999-service.json"
        extra.write_text(json.dumps({"role": "service", "route": "/", "text": "x", "html": "x"}))
        files[("open", "anonymous")][1].write_text(
            json.dumps({"role": "anonymous", "route": "/x", "text": "x", "html": "x", "xss_executed": True})
        )

    problems = broken("tamper", tamper)
    assert any("holds no text or no DOM" in p for p in problems)
    assert any("a dump for service in the scan spec" in p for p in problems)
    assert any("script from the data ran" in p for p in problems)
    assert any("no dump of " in p for p in problems), "replacing a dump's route must leave its page missing"
    assert written  # (the clean set was non-empty)


def test_the_network_records_are_required_by_name_and_count(tmp_path: Path) -> None:
    labels = e2e.net_labels()
    assert len(labels) == e2e.NET_RECORDS == len(set(labels))
    assert e2e.net_labels(("flow.spec.ts", "agent.spec.ts")) == (
        "flow-wrong-token",
        "flow-main",
        "agent",
        "agent-anonymous",
    )
    out = tmp_path / "ok"
    _write_net(out, labels)
    assert e2e.network_problems(out, e2e.NET_RECORDS, labels) == []
    # a record is missing
    missing = tmp_path / "missing"
    _write_net(missing, tuple(x for x in labels if x != "scan-agent"))
    problems = e2e.network_problems(missing, e2e.NET_RECORDS, labels)
    assert "the network record scan-agent is missing" in problems and len(problems) == 2, problems
    # one that no spec is listed to write (a spec added without being listed)
    extra = tmp_path / "extra"
    _write_net(extra, (*labels, "scan-service"))
    assert e2e.network_problems(extra, e2e.NET_RECORDS, labels) == [
        "the network record scan-service is not one a spec is listed to write"
    ]
    # a record with no answer in it, or that is not JSON
    empty = tmp_path / "empty"
    _write_net(empty, labels)
    (empty / "net" / "open-anonymous.json").write_text(json.dumps({"label": "x", "responses": []}), "utf-8")
    (empty / "net" / "attack.json").write_text("not json", "utf-8")
    problems = e2e.network_problems(empty, e2e.NET_RECORDS, labels)
    assert "open-anonymous.json holds no response" in problems and "attack.json is not JSON" in problems
    # the old, count-only form still catches a short directory
    assert e2e.network_problems(tmp_path / "none", 1)


def _report(annotations: list[dict[str, str]], status: str = "expected") -> dict[str, Any]:
    test = {"projectName": "chromium", "status": status, "annotations": annotations, "results": []}
    return {
        "suites": [{"file": "x.spec.ts", "specs": [{"file": "x.spec.ts", "title": "t", "tests": [test]}]}]
    }


@pytest.mark.parametrize("kind", ["fail", "skip", "fixme"])
def test_a_test_that_is_annotated_to_fail_or_skip_is_never_a_pass(tmp_path: Path, kind: str) -> None:
    """`test.fail()` turns a failing test into an "expected" one in Playwright's report (and `test.skip()`
    or
    `test.fixme()` in a body can hide a check): the report's annotations are read, and these are refused."""
    path = tmp_path / "report.json"
    path.write_text(json.dumps(_report([{"type": kind}])), "utf-8")
    results = e2e.parse_report(path)
    assert [r.status for r in results] == ["expected"] and results[0].annotations == (kind,)
    problems = e2e.PlaywrightRun(0, results, "", tmp_path).problems(("x.spec.ts",))
    assert problems == [f"x.spec.ts :: t: annotated {kind} (a check that cannot fail)"]
    path.write_text(json.dumps(_report([{"type": "slow"}, {"type": "issue", "description": "x"}])), "utf-8")
    clean = e2e.parse_report(path)
    assert e2e.PlaywrightRun(0, clean, "", tmp_path).problems(("x.spec.ts",)) == []
    path.write_text(json.dumps(_report([])), "utf-8")
    assert e2e.PlaywrightRun(0, e2e.parse_report(path), "", tmp_path).problems(("x.spec.ts",)) == []
