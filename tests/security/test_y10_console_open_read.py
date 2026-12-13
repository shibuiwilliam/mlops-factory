"""Y10-S2: the console's open read (ADR-0072; no login since ADR-0073), attacked over real HTTP, no browser.

Reading is open: `GET`/`HEAD` of `/api/*` and the static UI need nothing (no session, no token: there is no
login), so anyone who can reach the console reads what it shows. This module attacks exactly that, against the
real console process (`factory console serve --as operator`) built by `console.e2echeck.prepare_stack` over
the fixture project with CANARY strings (fake raw SMS text, image bytes, customer history, evaluation
labels, a
secret, job payloads, a kill-switch reason) and HOSTILE markup planted where such data could live.

What is checked, as a stranger (no cookie, no header):

* NOTHING MORE, NOTHING SECRET. Every GET route of the served OpenAPI document, with valid and invalid
  queries and paths, is answered as a page that holds the CSRF cookie (and a request that carries an actor
  token, which is data) is answered: same status, same body apart from its timestamps, no cookie (the CSRF
  value's own route sets its one cookie), the security headers and no `Access-Control-*`, and no canary,
  actor token, hostile markup, project path or traceback.
* NOTHING CHANGES. Every write route refuses the stranger (403 `csrf_invalid`; 403 before that for no or a
  foreign Origin, a cross-site fetch, a rebound Host), whatever the body or the headers carry (a valid actor
  token in the body, `Authorization: Bearer`, a forged cookie, a made-up CSRF value, a made-up CSRF value
  in the header AND the cookie). Nothing is recorded as an actor named "(anonymous)" and the ledger and the
  audit chain do not move (the console's own `console_refused` rows aside).
* DNS REBINDING. A request whose Host is not the console's own loopback name and port is 403 `bad_host`
  for every route, reads included (reading being open, this is the check that keeps a rebound page out),
  also over a raw socket: duplicate Host headers, an absolute request target, a missing Host, forwarded-
  host headers.
* NORMALISATION. Encoded dot segments, double slashes, encoded slashes, backslashes, `;` parameters, NUL
  bytes and traversal toward the project's raw data never produce a leak or a 5xx.
* The console process's log holds no secret and no server error.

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
STOP = "/api/operations/kill-switch/stop"


# ----------------------------------------------------------------------------- the stack


@dataclass
class Stack:
    project: e2e.FixtureProject
    console: e2e.ConsoleProcess  # reading is open; operations run as `e2e.OPERATOR`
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


class Page:
    """A page of the console: it fetched the CSRF value (the cookie is kept), as the frontend does. There is
    no login (ADR-0073); `who` only names a registered token that the scans look for."""

    def __init__(self, project: e2e.FixtureProject, port: int, who: str = "human") -> None:
        self.port, self.who = port, who
        self.token = project.tokens[who]  # never sent anywhere: the console takes none
        self.origin = f"http://{LOOPBACK}:{port}"
        r = raw(port, "GET", "/api/csrf")
        assert r.status == 200, (r.status, r.text)
        self.cookie = r.cookies[0].split(";", 1)[0]
        self.csrf = r.json()["csrf"]

    def get(self, path: str, **kw: Any) -> Resp:
        return raw(self.port, "GET", path, headers={"Cookie": self.cookie, **kw.pop("headers", {})}, **kw)

    def write(self, method: str, path: str, body: Any = None, *, csrf: str | None = "own") -> Resp:
        headers = {"Cookie": self.cookie, "Origin": self.origin}
        if csrf is not None:
            headers["X-CSRF-Token"] = self.csrf if csrf == "own" else csrf
        return raw(self.port, method, path, headers=headers, body=body)


@pytest.fixture(scope="module")
def human(stack: Stack) -> Page:
    return Page(stack.project, stack.port, "human")


# ----------------------------------------------------------------------------- what was served, what
# changed


def served_doc(stack: Stack) -> dict[str, Any]:
    """The OpenAPI document as a stranger gets it (the document is itself a read)."""
    resp = raw(stack.port, "GET", "/api/openapi.json")
    assert resp.status == 200, resp.status
    return dict(resp.json())


def get_routes(stack: Stack) -> list[str]:
    paths = [p for p, methods in served_doc(stack)["paths"].items() if "get" in methods]
    assert len(paths) >= 20, f"only {len(paths)} read routes are served"
    assert {p for p in paths if "{" in p} == {"/api/candidates/{digest}", *DETAIL_ROUTES}, (
        "a templated read route this module has no probe for"
    )
    return sorted(paths)


# the detail routes (Y18): one resource by its id, the `by_id` class of the route table
DETAIL_ROUTES = (
    "/api/cases/{case}",
    "/api/releases/{release}",
    "/api/permits/{permit}",
    "/api/pipelines/{workflow}",
    "/api/experiments/{request}",
    "/api/jobs/{job}",
    "/api/quick/{run}",  # (Y31)
    "/api/tracking/experiments/{experiment}",  # (Y32)
    "/api/tracking/runs/{mlrun}",
    "/api/evaluations/{report}",  # (Y33)
    "/api/devmetrics/{digest}",
    "/api/development/{loop}",  # (Y34)
)


def detail_ids(stack: Stack) -> dict[str, tuple[str, str, str]]:
    """For each detail route: (an id that exists, a right-shaped id that names nothing, a wrong-shaped id)."""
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


def concrete(stack: Stack, path: str) -> list[str]:
    if "{" in path and path != "/api/candidates/{digest}":
        assert path in DETAIL_ROUTES, f"{path}: a templated read route this module has no probe for"
        real, unknown, wrong = detail_ids(stack)[path]
        head = path.split("{")[0]
        return [
            head + real,
            head + unknown,
            head + wrong,
            head + "%3Cscript%3Ewindow.__xss_request%3D1%3C%2Fscript%3E",
            head + "a" * 300,
        ]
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
    {"case": "anomaly_demo"},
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


def same_build(read: Any, other: Any, what: str, tries: int = 5) -> tuple[Any, Any]:
    """Two bodies of one dashboard build. A dashboard read is computed `as_of` its build (cohort maturity
    depends on it), and the console rebuilds after a 2 s TTL; on a loaded machine two reads in a row can come
    from two builds and differ (T16, 2026-12-05). Read both again until their `as_of` agree (bounded); a body
    without `as_of`, or a route that builds afresh for every request (the budget: `fresh=True`), is compared
    as its last pair."""
    a, b = read(), other()
    for _ in range(tries):
        if not (isinstance(a, dict) and isinstance(b, dict)) or a.get("as_of") == b.get("as_of"):
            return a, b
        a, b = read(), other()
    return a, b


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
    assert {(k, o) for k, o, _ in rows[len(audit) :]} <= {
        (
            "console_refused",
            "deny",
        ),  # the console's own rate-limited row of a write refused on its CSRF value
        ("console_audit_summary", "recorded"),
    }, f"a refused or read-only request left audit rows: {rows[len(audit) :]}"
    assert all(actor != "(anonymous)" for _, _, actor in rows), "a reader was recorded as an actor"
    assert "(anonymous)" not in ledger_actors(stack), "a reader was recorded as an actor"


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


def ops_body(stack: Stack, op: str, token: str | None = None) -> dict[str, Any]:
    """A well-formed request of each operation. The console takes no token: when one is given (an attacker may
    hold a real one) it is put in the body as an extra field, which the console refuses as unknown."""
    shapes: dict[str, dict[str, Any]] = {
        "stop": {"request_id": "y10-stop-0001", "reason": "maintenance window"},
        "resume": {"request_id": "y10-resume-0001", "reason": "maintenance is over"},
        "cancel_job": {
            "request_id": "y10-cjob-0001",
            "reason": "no longer needed",
            "job_id": "job-0123456789abcdef",
        },
        "cancel_workflow": {
            "request_id": "y10-cwf-0001",
            "reason": "the stage is stuck",
            "workflow_id": "pipeline-anomaly_demo-0000000001-0000000001-000000001",
        },
        "review_decide": {
            "request_id": "y10-review-0001",
            "item_id": "ri-0123456789abcdef01234567",
            "expected_revision": 0,
            "action": "hold",
            "reason": "unsure",
        },
    }
    body = dict(shapes[op])
    if token is not None:
        body["token"] = token
    return body


OPS: dict[str, str] = {
    "/api/operations/kill-switch/stop": "stop",
    "/api/operations/kill-switch/resume": "resume",
    "/api/operations/jobs/cancel": "cancel_job",
    "/api/operations/workflows/cancel": "cancel_workflow",
    "/api/operations/review/decide": "review_decide",
}


def test_the_write_routes_served_are_exactly_the_ones_probed(stack: Stack) -> None:
    served = {
        (m, p)
        for p, methods in served_doc(stack)["paths"].items()
        for m in methods
        if m not in ("get", "head")
    }
    assert served == {("post", p) for p in OPS}, (
        "a write route this module has no probe for (or a login/permit one)"
    )


# ----------------------------------------------------------------------------- the open read


def test_every_read_route_answers_a_stranger_like_a_page_and_holds_nothing_secret(
    stack: Stack, human: Page
) -> None:
    found: list[str] = []
    n = compared = 0
    state, audit = ledger_state(stack), audit_rows(stack)[0]
    token_headers = {"Authorization": f"Bearer {human.token}", "X-Actor-Token": human.token}
    for route in get_routes(stack):
        for path in concrete(stack, route):
            for query in QUERIES:
                qs = "&".join(f"{k}={v}" for k, v in query.items())
                full = path + (f"?{qs}" if qs else "")
                anon = raw(stack.port, "GET", full)
                check_response(stack, f"stranger GET {route} {query}", anon, found)
                # a read starts nothing; the CSRF value's own route is the one that sets (its) cookie
                assert (anon.cookies != []) == (route == "/api/csrf"), f"cookie on a read: {route}"
                # reading is open and shows no more and no less to a page, or to a request with a token
                assert anon.status == human.get(full).status, (route, query, anon.status)
                if anon.status == 200:
                    page, first = same_build(lambda full=full: human.get(full).json(), anon.json, full)
                    assert stable(page) == stable(first), (route, query)
                    responses: list[Any] = []

                    def token_read(full: str = full, responses: list[Any] = responses) -> Any:
                        responses.append(raw(stack.port, "GET", full, headers=token_headers))
                        return responses[-1].json()

                    token, first = same_build(token_read, anon.json, full)
                    assert stable(token) == stable(first), (route, query)
                    with_token = responses[-1]
                    assert human.token not in with_token.everything()
                    compared += 1
                n += 1
    assert n >= 150, f"only {n} reads were made"
    assert compared >= 80, f"only {compared} bodies were compared"
    assert found == [], found[:10]
    assert_nothing_moved(stack, state, audit)


def test_me_says_who_the_operations_run_as_whatever_credential_a_read_carries(
    stack: Stack, human: Page
) -> None:
    port = stack.port
    me = raw(port, "GET", "/api/me")
    assert me.status == 200 and me.cookies == []
    body = me.json()
    assert (body["can_operate"], body["actor_id"], body["role"], body["read_only"]) == (
        True,
        e2e.OPERATOR,
        "model_operator",
        False,
    )
    assert (body["reason"], body["remedies"], body["auto_selected"]) == (None, [], False)  # `--as operator`
    assert set(body) == {
        "can_operate",
        "actor_id",
        "role",
        "read_only",
        "reason",
        "remedies",
        "auto_selected",
    }
    # no credential changes who that is: it is the subject the console started with, for every reader
    token = human.token
    # (a token in a URL is logged with the request line, as the markup this test sends is: so the query
    # form is tried with the token of a throwaway actor, not with a project token the log scan must find
    # nowhere)
    from mlops_factory.approval.tokens import register_actor
    from mlops_factory.contracts.base import Role

    query_token = register_actor(stack.project.paths, "y10-query", Role.reviewer)
    for headers, query in (
        ({"Cookie": f"fct_console_{port}=forged"}, ""),
        ({"Cookie": f"fct_csrf_{port}=forged"}, ""),
        ({"Authorization": f"Bearer {token}"}, ""),
        ({"Authorization": f"Basic {token}"}, ""),
        ({"X-Actor-Token": token}, ""),
        ({"X-CSRF-Token": human.csrf}, ""),
        ({}, f"?token={query_token}"),
    ):
        resp = raw(port, "GET", f"/api/me{query}", headers=headers)
        assert resp.status == 200 and resp.json() == body, (headers, query)
        assert token not in resp.everything() and query_token not in resp.everything() and resp.cookies == []
    # the removed login: nothing answers it
    assert raw(port, "GET", "/api/session").status in (404, 405)
    # a read does not leave a reader in the audit chain or the ledger
    assert "(anonymous)" not in ledger_actors(stack)
    assert all(actor != "(anonymous)" for _, _, actor in audit_rows(stack)[0])


def test_every_detail_route_answers_by_shape_and_by_existence_and_echoes_nothing(
    stack: Stack, human: Page
) -> None:
    """Y18: a real id answers 200, a right-shaped id that names nothing 404, a wrong-shaped one (also markup
    and 300 characters) 422, never echoed, with the same answer to a page and to a stranger, no scope in a
    detail answer, a rebound Host refused (reading included) and no CORS header on any of them."""
    found: list[str] = []
    for route in DETAIL_ROUTES:
        real, unknown, wrong, markup, long = concrete(stack, route)
        for path, status in (
            (real, 200),
            (unknown, 404),
            (wrong, 422),
        ):
            anon = raw(stack.port, "GET", path)
            check_response(stack, f"GET {route}", anon, found)
            assert anon.status == status, (route, path, anon.status)
            assert anon.status == human.get(path).status
        assert "scope" not in raw(stack.port, "GET", real).json(), route
        for query in (
            "project=anomaly_demo",
            "model=iforest",
            "case=anomaly_demo",
            "zzz=1",
        ):  # nothing but the id is accepted
            stray = raw(stack.port, "GET", f"{real}?{query}")
            assert stray.status == 422 and stray.json()["error"] == "invalid_request", (route, query)
            check_response(stack, f"GET {route}?{query}", stray, found)
        for bad in (wrong, markup, long):
            refused = raw(stack.port, "GET", bad)
            assert refused.status in (404, 422), (route, refused.status)
            tail = bad.rsplit("/", 1)[1]
            assert tail not in refused.text or len(tail) < 5, (route, "the id was echoed")
            assert "script" not in refused.text.lower()
            check_response(stack, f"GET {route} {bad[:30]}", refused, found)
        rebound = raw(stack.port, "GET", real, host="evil.test")
        assert (rebound.status, rebound.json()["error"]) == (403, "bad_host"), route
        foreign = raw(stack.port, "GET", real, headers={"Origin": EVIL_ORIGIN})
        assert not [h for h in foreign.headers if h.startswith("access-control-")], route
        for method in ("POST", "PUT", "PATCH", "DELETE"):
            written = anonymous_write(stack, method, real, {})
            assert written.status in (403, 404, 405), (method, route, written.status)
            check_response(stack, f"stranger {method} {route}", written, found)
    assert found == [], found[:10]


def test_a_foreign_origin_gets_no_cors_header_on_any_read_and_a_preflight_is_refused(stack: Stack) -> None:
    """The browser keeps another origin from READING a console answer only because no `Access-Control-*`
    header
    comes back. Open reads make that the one thing between a hostile page and the data."""
    for path in (*get_routes(stack)[:12], "/", "/index.html", *OPS, "/api/session"):
        for origin in (EVIL_ORIGIN, "null", f"http://{LOOPBACK}:{stack.port}"):
            path = concrete(stack, path)[0] if "{" in path else path
            read = raw(stack.port, "GET", path, headers={"Origin": origin})
            assert read.status < 500
            assert not [h for h in read.headers if h.startswith("access-control-")], (path, origin)
            preflight = raw(
                stack.port,
                "OPTIONS",
                path,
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
    ("own Origin, a valid actor token in the body, no CSRF value", {}, 403, "csrf_invalid"),
    ("a forged cookie of this console's name", {"cookie": "forged"}, 403, "csrf_invalid"),
    ("a bearer token and no CSRF value", {"bearer": True}, 403, "csrf_invalid"),
    ("an X-Actor-Token header and no CSRF value", {"actor_header": True}, 403, "csrf_invalid"),
    ("a made-up CSRF header and no cookie", {"csrf": "x" * 43}, 403, "csrf_invalid"),
    (
        "a made-up CSRF value in the header AND the cookie (double submit of a value this start never made)",
        {"csrf": "x" * 43, "cookie": "x" * 43},
        403,
        "csrf_invalid",
    ),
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
        name = f"fct_csrf_{stack.port}" if "csrf" in kw else f"fct_console_{stack.port}"
        headers["Cookie"] = f"{name}={kw['cookie']}"
    if kw.get("bearer"):
        headers["Authorization"] = f"Bearer {stack.project.tokens['human']}"
    if kw.get("actor_header"):
        headers["X-Actor-Token"] = stack.project.tokens["human"]
    if "csrf" in kw:
        headers["X-CSRF-Token"] = kw["csrf"]
    if "fetch_site" in kw:
        headers["Sec-Fetch-Site"] = kw["fetch_site"]
    return raw(stack.port, method, path, headers=headers, body=body)


def test_every_write_route_refuses_a_stranger_whatever_it_carries(stack: Stack) -> None:
    state, audit = ledger_state(stack), audit_rows(stack)[0]
    found: list[str] = []
    for path, op in OPS.items():
        # the body carries a real, valid actor token: a token in a body is nothing, and no CSRF value is no
        # write
        body = ops_body(stack, op, stack.project.tokens["human"])
        for name, kw, status, code in ANON_CASES:
            resp = anonymous_write(stack, "POST", path, body, **kw)
            assert (resp.status, resp.json()["error"]) == (status, code), (path, name, resp.status, resp.text)
            check_response(stack, f"stranger POST {path} {name}", resp, found)
        # the other unsafe methods: never a success
        for method in ("PUT", "PATCH", "DELETE"):
            resp = anonymous_write(stack, method, path, body)
            assert resp.status in (403, 404, 405), (method, path, resp.status)
        # the same body from a rebound Host is refused on the Host first
        resp = raw(stack.port, "POST", path, host="evil.test", headers={"Origin": EVIL_ORIGIN}, body=body)
        assert (resp.status, resp.json()["error"]) == (403, "bad_host")
    # the removed login and logout: with a correct Origin and no CSRF value a refusal, never a session
    for method in ("POST", "DELETE"):
        resp = anonymous_write(stack, method, "/api/session", {"token": stack.project.tokens["human"]})
        assert (
            resp.status == 403
            and resp.cookies == []
            and stack.project.tokens["human"] not in resp.everything()
        )
    for route in get_routes(stack)[:8]:
        for method in ("POST", "PUT", "PATCH", "DELETE"):
            resp = anonymous_write(stack, method, concrete(stack, route)[0] if "{" in route else route, {})
            assert resp.status in (403, 404, 405), (method, route, resp.status)
            check_response(stack, f"stranger {method} {route}", resp, found)
    assert found == [], found[:10]
    # none of that was recorded as an actor, and nothing moved
    assert_nothing_moved(stack, state, audit)


def test_a_page_with_the_csrf_value_reaches_only_the_operations_not_a_login(
    stack: Stack, human: Page
) -> None:
    """The positive twin: with Origin, cookie and header right, a write reaches the operations (here the
    desk and the job lookup refuse it, which changes nothing), and the removed routes are still nothing."""
    state, audit = ledger_state(stack), audit_rows(stack)[0]
    resp = human.write("POST", "/api/operations/jobs/cancel", ops_body(stack, "cancel_job"))
    assert (resp.status, resp.json()["error"]) == (404, "unknown_job")
    for path in ("/api/session", "/api/operations/permits/issue", "/api/operations/permits/preview"):
        for method in ("POST", "DELETE"):
            assert human.write(method, path, {}).status in (404, 405), (method, path)
    assert ledger_state(stack) == state
    rows = audit_rows(stack)[0][len(audit) :]
    # the refused cancel is an attempt: its intent (written before it acted) and its outcome (the refusal)
    assert [(k, o) for k, o, _ in rows] == [("console_intent", "recorded"), ("console_action", "deny")]
    assert {actor for _, _, actor in rows} == {e2e.OPERATOR}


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
    stack: Stack, human: Page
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


def test_the_host_is_read_exactly_over_a_raw_socket(stack: Stack, human: Page) -> None:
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


# ----------------------------------------------------------------------------- the logs, and the scan
# itself


def drive_reads(stack: Stack, port: int, cookie: str | None) -> int:
    """Every read route of the served document, with every query and path of this module, as a stranger
    (`cookie` None) or as a page that holds the CSRF cookie; the number of requests made."""
    n = 0
    for route in get_routes(stack):
        for path in concrete(stack, route):
            for query in QUERIES:
                qs = "&".join(f"{k}={v}" for k, v in query.items())
                headers = None if cookie is None else {"Cookie": cookie}
                raw(port, "GET", path + (f"?{qs}" if qs else ""), headers=headers)
                n += 1
    return n


def test_the_console_process_logs_no_secret_and_no_server_error(stack: Stack) -> None:
    """The traffic is made HERE (every read route as a stranger and as a page, and refused writes), not left
    to other tests: under `-n` they may have run on another worker, whose console is another process with
    another log. A log line written while serving a read (a warning that quotes data) is found."""
    own = f"http://{LOOPBACK}:{stack.port}"
    total = 0
    for cookie in (None, Page(stack.project, stack.port).cookie):
        total += drive_reads(stack, stack.port, cookie)
    for path, op in OPS.items():
        body = ops_body(stack, op, stack.project.tokens["human"])
        raw(stack.port, "POST", path, headers={"Origin": own}, body=body)
    assert total >= 300, f"only {total} reads were made"
    log = stack.console.raw_output()
    assert "console listening on http://127.0.0.1:" in log
    assert f"operations run as {e2e.OPERATOR} (model_operator)" in log and "no login" in log
    assert e2e.scan_texts({"console.log": log}, stack.forbidden(log=True)) == []
    assert re.findall(r"HTTP/1\.1\" 5\d\d", log) == [], "a server error in the console's log"
    assert "Traceback" not in log
    # the log holds the requests this test made: it is the log of this process, read after the traffic
    assert log.count("GET /api/") >= total // 2, "the traffic of this test is not in the log it scans"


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
        if name == "m9.spec.ts":  # (it saves through `finish(seen, "<label>")`; the theme one conditionally)
            labels = set(re.findall(r'"(m9-[a-z]+)"', text))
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
    assert tuple(re.findall(r'everyScreen\(page, "(\w+)", seen\)', scan)) == e2e.SCAN_ROLES
    dumped = {
        name: set(re.findall(r'dumpPage\(page, "(\w+)"', _spec_text(name))) for name in sorted(e2e.SPECS)
    }
    assert dumped["scan.spec.ts"] == {"scan"} and dumped["open.spec.ts"] == {"open"}
    assert dumped["m9.spec.ts"] == {"m9"} and dumped["m12.spec.ts"] == {"m12"}  # (Y38)
    assert not {d for n in ("flow", "agent", "attack", "m9-self") for d in dumped[f"{n}.spec.ts"]}, (
        "a spec that is not listed in DUMP_SPECS dumps pages"
    )
    assert set(e2e.DUMP_SPECS) == {"scan", "open", "m9", "m12"}
    assert e2e.DUMP_SPECS["m12"] == ("operator",)
    # the screens m9.spec.ts dumps under a Project are the ones the check requires of it
    m9 = _spec_text("m9.spec.ts")
    [listed] = re.findall(r"const PROJECT_ROUTES = \[([^\]]*)\];", m9)
    assert tuple(re.findall(r'"([^"]+)"', listed)) == e2e.M9_PROJECT_ROUTES
    # and the points of the request it saves a network record for are the ones the check requires
    assert set(re.findall(r'"(m9-[a-z]+)"', m9)) - {"m9-self"} == {f"m9-{p}" for p in e2e.M9_POINTS}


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
    assert set(need) == {("scan", r) for r in e2e.SCAN_ROLES} | {("open", r) for r in e2e.SCAN_ROLES} | {
        ("m9", "operator"),
        ("m12", "operator"),
    }
    # the operating console's operations screen in its confirmation step, the read-only console's disabled one
    views = {*e2e.nav_routes(CONSOLE), e2e.NOT_FOUND_ROUTE}
    assert need[("open", "operator")].routes == views | {e2e.CONFIRMATION_STEP}
    assert need[("open", "read_only")].routes == {e2e.LOCKED_OPERATIONS}
    assert need[("open", "read_only")].candidates == 0  # (that console is only looked at there)
    assert need[("scan", "operator")].routes == need[("scan", "read_only")].routes == views
    assert "/getting-started" in views and "/" in views and "/operations" in views
    # M9: every view of the navigation and the screens under a Project, no candidate pages
    assert need[("m9", "operator")].routes == {*e2e.nav_routes(CONSOLE), *e2e.M9_PROJECT_ROUTES}
    assert need[("m9", "operator")].candidates == 0
    # M12 (Y38): its list screens and one pattern per kind of detail screen
    assert need[("m12", "operator")].routes == {*e2e.M12_SCREENS, *e2e.M12_DETAILS}
    assert need[("m12", "operator")].candidates == 0
    out = tmp_path / "clean"
    written = _write_dumps(out)
    assert e2e.dump_problems(out, required=need) == []

    def broken(label: str, edit: Any) -> list[str]:
        copy = tmp_path / label
        files = _write_dumps(copy)
        edit(files)
        return list(e2e.dump_problems(copy, required=need))

    # a role is gone (the read-only console removed from scan.spec.ts)
    def drop_read_only(files: dict[tuple[str, str], list[Path]]) -> None:
        for f in files[("scan", "read_only")]:
            f.unlink()

    problems = broken("no-read-only", drop_read_only)
    assert any("read_only in the scan spec" in p for p in problems) and len(problems) > 12, problems

    # one screen is gone for one role
    def drop_cases(files: dict[tuple[str, str], list[Path]]) -> None:
        [f] = [f for f in files[("scan", "operator")] if json.loads(f.read_text())["route"] == "/cases"]
        f.unlink()

    assert broken("no-cases", drop_cases) == ["no dump of /cases for operator in the scan spec"]

    # a screen of the M9 spec is gone (Getting Started, or one under a Project)
    def drop_m9(files: dict[tuple[str, str], list[Path]]) -> None:
        gone = [
            f
            for f in files[("m9", "operator")]
            if json.loads(f.read_text())["route"] in ("/getting-started", "/models?project=fraud_demo")
        ]
        assert len(gone) == 2
        for f in gone:
            f.unlink()

    assert sorted(broken("no-m9", drop_m9)) == [
        "no dump of /getting-started for operator in the m9 spec",
        "no dump of /models?project=fraud_demo for operator in the m9 spec",
    ]

    # the confirmation step of the operating console, or the read-only console's operations screen, is gone
    def drop_steps(files: dict[tuple[str, str], list[Path]]) -> None:
        def route_of(f: Path) -> str:
            return str(json.loads(f.read_text())["route"])

        gone = [
            *(f for f in files[("open", "operator")] if route_of(f) == e2e.CONFIRMATION_STEP),
            *(f for f in files[("open", "read_only")] if route_of(f) == e2e.LOCKED_OPERATIONS),
        ]
        assert len(gone) == 2
        for f in gone:
            f.unlink()

    assert len(broken("no-steps", drop_steps)) == 2

    # fewer candidate pages than required
    def drop_candidate(files: dict[tuple[str, str], list[Path]]) -> None:
        [f] = [
            f
            for f in files[("open", "operator")]
            if json.loads(f.read_text())["route"].endswith("0" * 63 + "2")
        ]
        f.unlink()

    assert any(
        "2 candidate pages for operator in the open spec" in p for p in broken("no-candidate", drop_candidate)
    )

    # an empty page was scanned; a role nobody lists wrote a dump; a finding of the spec still shows
    def tamper(files: dict[tuple[str, str], list[Path]]) -> None:
        files[("scan", "operator")][0].write_text(
            json.dumps({"role": "operator", "route": "/", "text": "", "html": ""})
        )
        extra = files[("scan", "read_only")][0].parent / "scan-999-service.json"
        extra.write_text(json.dumps({"role": "service", "route": "/", "text": "x", "html": "x"}))
        files[("open", "operator")][1].write_text(
            json.dumps({"role": "operator", "route": "/x", "text": "x", "html": "x", "xss_executed": True})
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
        "flow-token-field",
        "flow-main",
        "agent-read-only",
        "agent-token",
    )
    assert e2e.net_labels(("m9.spec.ts", "m9-self.spec.ts")) == tuple(f"m9-{p}" for p in e2e.M9_POINTS)
    out = tmp_path / "ok"
    _write_net(out, labels)
    assert e2e.network_problems(out, e2e.NET_RECORDS, labels) == []
    # a record is missing
    missing = tmp_path / "missing"
    _write_net(missing, tuple(x for x in labels if x != "scan-read_only"))
    problems = e2e.network_problems(missing, e2e.NET_RECORDS, labels)
    assert "the network record scan-read_only is missing" in problems and len(problems) == 2, problems
    # one that no spec is listed to write (a spec added without being listed)
    extra = tmp_path / "extra"
    _write_net(extra, (*labels, "scan-service"))
    assert e2e.network_problems(extra, e2e.NET_RECORDS, labels) == [
        "the network record scan-service is not one a spec is listed to write"
    ]
    # a record with no answer in it, or that is not JSON
    empty = tmp_path / "empty"
    _write_net(empty, labels)
    (empty / "net" / "open-operating.json").write_text(json.dumps({"label": "x", "responses": []}), "utf-8")
    (empty / "net" / "attack.json").write_text("not json", "utf-8")
    problems = e2e.network_problems(empty, e2e.NET_RECORDS, labels)
    assert "open-operating.json holds no response" in problems and "attack.json is not JSON" in problems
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
