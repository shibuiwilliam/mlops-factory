"""Y23-S2: the console's open writes are attacked over real HTTP against a real console process, and the
screens are scanned in a real browser.

There is no login (ADR-0073), so what stands between a hostile page, a rebinding name or a process that does
not hold the console's CSRF value and the kill switch is, in order: the Host check, the Origin check, the
fetch metadata and the CSRF double submit (a value of this start in the cookie AND in the header). Each attack
below is answered with the refusal that belongs to it (not merely "some 403"), every refusal is checked
together with the absence of its effect (the ledger, the audit's outcome rows), and each is paired with the
same request done right, which the guard lets through, so removing a check turns a test red.

What is checked:

* `attacks()` x the five operations (stop, resume, cancel_job, cancel_workflow, review_decide): a bad Host, a
  foreign, `null`, other-port or other-scheme Origin, no Origin, a cross-site fetch, no CSRF header, a CSRF
  header with no cookie, a mismatched value, a value of another start. All refused with their code; nothing
  changes. The same request with the right Host, Origin and CSRF value passes the guard.
* A write that passes leaves, in the hash-chained audit, an outcome row (and for `resume`, an intent row
  first) that names the operating actor and says `via=console_open`; the chain verifies.
* There is no login, session, token or permit-write route: not in the live OpenAPI document, the static one
  (`console/openapi.json`), the generated client or the built bundle; every such path answers 404 or 405 to
  every method even with the guard satisfied; the only write routes are the five operations; `/api/me` and
  `/api/csrf` carry no token.
* No response of any read route (with and without a Project, with and without the CSRF cookie) and no
  refusal holds a canary, an actor token, hostile markup, a path or a traceback; every screen the browser
  rendered (both consoles: operating and read-only) is scanned the same way.
* The attack matrix is itself attacked: run against stand-ins that skip one check (the Host check, the Origin
  check, the fetch metadata, the CSRF check) it finds exactly that hole, and against a stand-in that accepts
  everything it finds all of them.

Limits, stated: one operating system, chromium for the screens; the stand-ins show that the matrix can detect
a missing check, not that the console has no other hole; the scan looks for the strings planted and for
shapes (tokens, paths, markup), not for every conceivable leak. A process on this Mac that holds the CSRF
value (it can read `/api/csrf` itself) CAN operate as the console's actor: that is the limit ADR-0073
accepts, and the last test states it rather than hides it."""

from __future__ import annotations

import http.client
import itertools
import json
import os
import re
import sqlite3
import sys
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, NamedTuple

import pytest

from mlops_factory.approval.audit import AuditTrail
from mlops_factory.console import actions as act
from mlops_factory.console import e2echeck as e2e
from mlops_factory.control.db import connect

CONSOLE, CONSOLE_NOTE = e2e.console_dir_from_env(os.environ)
print(CONSOLE_NOTE, file=sys.stderr)
# Under the default distribution (`-n 4`) the tests of a module are spread over workers and each worker builds
# its OWN stack, so a test must not rely on traffic made by another test.
pytestmark = pytest.mark.xdist_group("y23-security")
LOOPBACK = "127.0.0.1"
PATHS = {
    "stop": "/api/operations/kill-switch/stop",
    "resume": "/api/operations/kill-switch/resume",
    "cancel_job": "/api/operations/jobs/cancel",
    "cancel_workflow": "/api/operations/workflows/cancel",
    "review_decide": "/api/operations/review/decide",
}
GUARD = {"bad_host", "origin_required", "cross_origin", "cross_site", "csrf_invalid"}
CASES = ("anomaly_demo", "fraud_demo", "forecast_demo", "recommendation_demo", "vision_demo", "nlp_demo")
_ids = itertools.count(1)


def body_of(op: str) -> dict[str, Any]:
    """A well-formed request of the operation (a fresh request id each time: a repeated one is an idempotent
    replay, not a new request)."""
    request_id = f"y23-sec-{op}-{next(_ids):06d}"
    fields: dict[str, dict[str, Any]] = {
        "stop": {"reason": "maintenance window"},
        "resume": {"reason": "maintenance is over"},
        "cancel_job": {"reason": "no longer needed", "job_id": "job-0123456789abcdef"},
        "cancel_workflow": {
            "reason": "the stage is stuck",
            "workflow_id": "pipeline-anomaly-0000000001-0000000001-000000001",
        },
        "review_decide": {
            "reason": "unsure",
            "item_id": "ri-0123456789abcdef01234567",
            "expected_revision": 0,
            "action": "hold",
        },
    }
    return {"request_id": request_id, **fields[op]}


# ----------------------------------------------------------------------------- raw HTTP


class Resp(NamedTuple):
    status: int
    headers: dict[str, str]
    cookies: list[str]
    text: str

    def json(self) -> Any:
        return json.loads(self.text)

    def code(self) -> str | None:
        try:
            body = json.loads(self.text)
        except ValueError:
            return None
        return str(body.get("error")) if isinstance(body, dict) else None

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
    hdrs = {"Host": host or f"{LOOPBACK}:{port}", **(headers or {})}
    data = None if body is None else json.dumps(body).encode()
    if data is not None:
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


class Page:
    """What a page of the console holds: the CSRF value (fetched once; the cookie and the header carry it)."""

    def __init__(self, port: int) -> None:
        self.port = port
        self.origin = f"http://{LOOPBACK}:{port}"
        r = raw(port, "GET", "/api/csrf")
        assert r.status == 200, (r.status, r.text)
        self.cookie = r.cookies[0].split(";", 1)[0]  # `fct_csrf_<port>=<value>`
        self.name, _, self.csrf = self.cookie.partition("=")
        assert r.json() == {"csrf": self.csrf, "header": "X-CSRF-Token"}

    def post(
        self,
        path: str,
        body: Any,
        *,
        host: str | None = None,
        origin: str | None = "own",
        fetch_site: str | None = None,
        csrf: str | None = "own",
        cookie: str | None = "own",
    ) -> Resp:
        headers: dict[str, str] = {}
        if cookie is not None:
            headers["Cookie"] = self.cookie if cookie == "own" else f"{self.name}={cookie}"
        if origin is not None:
            headers["Origin"] = self.origin if origin == "own" else origin
        if fetch_site is not None:
            headers["Sec-Fetch-Site"] = fetch_site
        if csrf is not None:
            headers["X-CSRF-Token"] = self.csrf if csrf == "own" else csrf
        return raw(self.port, "POST", path, headers=headers, body=body, host=host)


# ------------------------------------------------------------------------------ the attack matrix


@dataclass(frozen=True)
class Attack:
    name: str
    code: str  # the refusal that belongs to it
    kwargs: Callable[[int], dict[str, Any]]


def _port_attacks() -> tuple[Attack, ...]:
    return (
        Attack("host:evil", "bad_host", lambda p: {"host": "evil.test"}),
        Attack("host:rebinding", "bad_host", lambda p: {"host": f"rebind.test:{p}"}),
        Attack("host:suffix", "bad_host", lambda p: {"host": f"{LOOPBACK}.evil.test:{p}"}),
        Attack("host:wrong-port", "bad_host", lambda p: {"host": f"{LOOPBACK}:{p + 1}"}),
        Attack("origin:foreign", "cross_origin", lambda p: {"origin": "http://evil.test"}),
        Attack("origin:null", "cross_origin", lambda p: {"origin": "null"}),
        Attack("origin:other-port", "cross_origin", lambda p: {"origin": f"http://{LOOPBACK}:{p + 1}"}),
        Attack("origin:https", "cross_origin", lambda p: {"origin": f"https://{LOOPBACK}:{p}"}),
        Attack("origin:suffix", "cross_origin", lambda p: {"origin": f"http://{LOOPBACK}:{p}.evil.test"}),
        Attack("origin:none", "origin_required", lambda p: {"origin": None}),
        Attack("fetch:cross-site", "cross_site", lambda p: {"fetch_site": "cross-site"}),
        Attack("csrf:no-header", "csrf_invalid", lambda p: {"csrf": None}),
        Attack("csrf:no-cookie", "csrf_invalid", lambda p: {"cookie": None}),
        Attack("csrf:neither", "csrf_invalid", lambda p: {"csrf": None, "cookie": None}),
        Attack("csrf:mismatch", "csrf_invalid", lambda p: {"csrf": "x" * 43}),
        Attack("csrf:other-start", "csrf_invalid", lambda p: {"csrf": "y" * 43, "cookie": "y" * 43}),
        Attack("csrf:empty", "csrf_invalid", lambda p: {"csrf": "", "cookie": ""}),
    )


def attacks(port: int) -> tuple[Attack, ...]:
    return _port_attacks()


def holes(port: int, ops: tuple[str, ...] = tuple(PATHS)) -> dict[str, list[str]]:
    """Every (attack, operation) the target did NOT refuse with the refusal that belongs to the attack: the
    holes in its guard (an empty result: none). Each request is sent from a page that holds a CSRF value."""
    page = Page(port)
    found: dict[str, list[str]] = {}
    for attack in attacks(port):
        for op in ops:
            resp = page.post(PATHS[op], body_of(op), **attack.kwargs(port))
            if not (resp.status == 403 and resp.code() == attack.code):
                found.setdefault(attack.name, []).append(f"{op}: {resp.status} {resp.code()}")
    return found


# ----------------------------------------------------------------------------- the stack


@dataclass
class Stack:
    project: e2e.FixtureProject
    console: e2e.ConsoleProcess
    work: Path

    @property
    def port(self) -> int:
        return int(self.console.port)

    def forbidden(self, *, log: bool = False) -> dict[str, str]:
        out = dict(self.project.secrets())
        out.update({f"hostile:{k}": v for k, v in e2e.HOSTILE.items()})
        out["path:work"] = str(self.work)
        out["generic:sqlite"] = "sqlite3."
        return out

    def state(self) -> dict[str, Any]:
        """What a write could change: flags, jobs, review decisions, permits, and the events table."""
        conn = sqlite3.connect(self.project.paths.control_db)
        try:
            return {
                q: [tuple(r) for r in conn.execute(q).fetchall()]
                for q in (
                    "SELECT name, value, set_by, reason FROM flags ORDER BY name",
                    "SELECT job_id, state, version FROM jobs ORDER BY job_id",
                    "SELECT COUNT(*) FROM release_permits",
                    "SELECT COUNT(*) FROM permit_revocations",
                    "SELECT COUNT(*) FROM review_decisions",
                    "SELECT COUNT(*) FROM events",
                )
            }
        finally:
            conn.close()

    def audit(self) -> list[Any]:
        conn = connect(self.project.paths.control_db)
        try:
            trail = AuditTrail(conn)
            assert trail.verify() == [], "the audit hash chain does not verify"
            return list(trail.entries())
        finally:
            conn.close()


def toolchain_or_fail() -> e2e.Toolchain:
    result = e2e.check_toolchain(CONSOLE, dict(os.environ))
    assert isinstance(result, e2e.Toolchain), (
        f"Y23 needs the browser toolchain, not a skip: reason={result.reason}: {result.text()}"
    )
    return result


@pytest.fixture(scope="module")
def stack(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Stack]:
    from mlops_factory.testing.kits.approval import shared_template

    toolchain_or_fail()
    work = tmp_path_factory.mktemp("y23-sec")
    project: e2e.FixtureProject | None = None
    console: e2e.ConsoleProcess | None = None
    try:
        built = e2e.prepare_stack(
            CONSOLE, work, base_env=dict(os.environ), template=shared_template(tmp_path_factory)
        )
        assert not isinstance(built, e2e.Refusal), built.text()
        project, console = built
        yield Stack(project, console, work)
    finally:
        if console is not None:
            console.stop()
        if project is not None:
            project.close()


def outcome_rows(rows: list[Any]) -> list[tuple[str, str, str | None]]:
    """The audit rows that say an operation happened or was about to (not the refusals the guard writes)."""
    return [(e.kind, e.outcome, e.actor_id) for e in rows if e.kind in (act.AUDIT_KIND, act.INTENT_KIND)]


# ---------------------------------------------------------------- S2: the attacks, with no effect


def test_every_attack_is_refused_with_its_own_code_for_every_operation_and_changes_nothing(
    stack: Stack,
) -> None:
    before, rows_before = stack.state(), outcome_rows(stack.audit())
    found = holes(stack.port)
    assert found == {}, f"the guard let these through: {found}"
    assert stack.state() == before, "a refused write changed the ledger"
    assert outcome_rows(stack.audit()) == rows_before, "a refused write left an operation row"
    # the attacks were many, and each was a real request that reached the guard
    assert len(attacks(stack.port)) * len(PATHS) >= 85
    # a refusal is a fixed sentence of a code: it carries nothing the client sent
    page = Page(stack.port)
    seen: list[str] = []
    for op in PATHS:
        body = body_of(op)
        resp = page.post(PATHS[op], body, origin="http://evil.test")
        assert resp.status == 403 and resp.code() == "cross_origin"
        assert body["request_id"] not in resp.text and "maintenance" not in resp.text
        seen.append(resp.everything())
    # every refusal, with its headers, is scanned too: it is what an attacker sees
    for attack in attacks(stack.port):
        resp = page.post(PATHS["stop"], body_of("stop"), **attack.kwargs(stack.port))
        seen.append(resp.everything())
    assert e2e.scan_texts({f"refusal {i}": t for i, t in enumerate(seen)}, stack.forbidden()) == []


def test_the_same_requests_done_right_pass_the_guard(stack: Stack) -> None:
    """The positive twin of every attack: with the right Host, Origin and CSRF value the guard lets the
    request through (the operation itself may then refuse: a target that does not exist, a Temporal that is
    not there). Without this twin a guard that refused everything would pass the tests above."""
    page = Page(stack.port)
    for op, expected in AFTER_THE_GUARD.items():
        resp = page.post(PATHS[op], body_of(op))
        assert (resp.status, resp.code()) == expected, (op, resp.status, resp.text[:200])
        assert resp.code() not in GUARD
    for host in (f"{LOOPBACK}:{stack.port}", f"localhost:{stack.port}"):
        origin = f"http://{host}"
        resp = page.post(PATHS["cancel_job"], body_of("cancel_job"), host=host, origin=origin)
        assert resp.code() not in GUARD, (host, resp.status, resp.text[:200])
    # and the attacks above would be seen: a request with the wrong Origin differs from this one
    wrong = page.post(PATHS["cancel_job"], body_of("cancel_job"), origin="http://evil.test")
    assert wrong.status == 403 and wrong.code() == "cross_origin"


def test_a_write_that_passes_leaves_via_console_open_in_a_verifying_audit(stack: Stack) -> None:
    before = len(stack.audit())
    page = Page(stack.port)
    stop = page.post(PATHS["stop"], body_of("stop"))
    assert stop.status == 200 and stop.json()["operation"] == "stop", stop.text
    resume = page.post(PATHS["resume"], body_of("resume"))
    assert resume.status == 200 and resume.json()["operation"] == "resume", resume.text
    assert e2e.scan_texts({"stop": stop.everything(), "resume": resume.everything()}, stack.forbidden()) == []
    added = stack.audit()[before:]  # (`audit()` asserted that the hash chain verifies)
    done = [e for e in added if e.kind in (act.AUDIT_KIND, act.INTENT_KIND)]
    assert [(e.kind, e.outcome, e.detail["operation"]) for e in done] == [
        (act.AUDIT_KIND, "allow", "stop"),  # (`stop` is fail-open: no intent row, only its outcome)
        (act.INTENT_KIND, "recorded", "resume"),
        (act.AUDIT_KIND, "allow", "resume"),
    ]
    for entry in done:
        assert entry.detail["via"] == "console_open"
        assert entry.actor_id == e2e.OPERATOR and entry.actor_role == "model_operator"
    # the last of them says what ran: the kill switch is clear again
    flag = sqlite3.connect(stack.project.paths.control_db).execute(
        "SELECT value FROM flags WHERE name='stop'"
    )
    assert flag.fetchone() == ("0",)
    # a repeat of the same request id is a replay of the first answer, not a second action
    rid = done[-1].detail["request_id"]
    again = page.post(PATHS["resume"], {**body_of("resume"), "request_id": rid})
    assert again.status == 200 and again.json()["outcome"] == "replayed"
    assert again.json()["operation"] == "resume" and again.json()["result"] == resume.json()["result"]
    events = stack.state()["SELECT COUNT(*) FROM events"]
    same = [
        e for e in stack.audit()[before:] if e.kind == act.AUDIT_KIND and e.detail.get("request_id") == rid
    ]
    # (the resend is written down as what it is, a replay, next to the outcome of the first request)
    assert [e.detail.get("outcome") for e in same] == ["done", "replayed"], [e.detail for e in same]
    assert all(e.detail["via"] == "console_open" for e in same)
    again = page.post(PATHS["resume"], {**body_of("resume"), "request_id": rid})
    assert again.json()["outcome"] == "replayed"
    assert stack.state()["SELECT COUNT(*) FROM events"] == events, "a replay changed the ledger"


# ------------------------------------------------- S2: no login, no session, no permit write, no token

NOT_ROUTES = (
    "/api/session",
    "/api/login",
    "/api/logout",
    "/api/auth",
    "/api/auth/token",
    "/api/token",
    "/api/tokens",
    "/api/operations/session",
    "/api/operations/permits/issue",
    "/api/operations/permits/revoke",
    "/api/operations/permits/preview",
    "/api/operations/permit/issue",
    "/api/operations/permit/revoke",
    "/api/operations/permit/preview",
    "/api/permits/issue",
    "/api/permits/revoke",
    "/api/permits/preview",
    "/api/permits",
    "/api/release-permits/issue",
)
FORBIDDEN_WORDS = re.compile(r"session|login|logout|signin|sign-in|passw|credential|bearer|/auth\b", re.I)


def test_the_live_and_the_static_openapi_documents_have_no_login_session_or_permit_write(
    stack: Stack,
) -> None:
    live = raw(stack.port, "GET", "/api/openapi.json").json()
    static = json.loads((CONSOLE / "openapi.json").read_text(encoding="utf-8"))
    for name, doc in (("live", live), ("static", static)):
        for path, methods in doc["paths"].items():
            assert not FORBIDDEN_WORDS.search(path), (name, path)
            if "permit" in path:
                assert set(methods) <= {"get", "head"}, (name, path, sorted(methods))
    writes = {path for path, methods in live["paths"].items() if set(methods) - {"get", "head"}}
    assert writes == set(PATHS.values()), writes
    assert all(set(live["paths"][p]) == {"post"} for p in writes)
    assert not [p for p, m in static["paths"].items() if set(m) - {"get", "head"}], (
        "the static document is read-only"
    )
    # no token, session or password field in any schema of either document
    for name, doc in (("live", live), ("static", static)):
        properties = {
            prop
            for schema in doc.get("components", {}).get("schemas", {}).values()
            for prop in schema.get("properties", {})
        }
        assert not [
            p for p in properties if re.search(r"token|session|password|secret|credential", p, re.I)
        ], (
            name,
            sorted(properties),
        )
    # the generated client of the frontend and the built bundle agree
    client = (CONSOLE / "src" / "api" / "generated" / "schema.d.ts").read_text(encoding="utf-8")
    assert not FORBIDDEN_WORDS.search(" ".join(re.findall(r'"/api/[^"]*"', client)))
    dist = stack.project.root / "console" / "dist"
    bundle = "\n".join(f.read_text(encoding="utf-8", errors="replace") for f in dist.rglob("*.js"))
    assert bundle, "the bundle has script"
    for needle in ("/api/session", "/api/operations/permits", "/api/operations/permit/", "--require-login"):
        assert needle not in bundle, f"the bundle still names {needle}"


@pytest.mark.parametrize("method", ["GET", "POST", "PUT", "PATCH", "DELETE"])
def test_no_method_finds_a_login_session_token_or_permit_write_route(stack: Stack, method: str) -> None:
    page = Page(stack.port)
    before, rows = stack.state(), outcome_rows(stack.audit())
    for path in NOT_ROUTES:
        headers = {"Origin": page.origin, "Cookie": page.cookie, "X-CSRF-Token": page.csrf}
        resp = raw(
            stack.port,
            method,
            path,
            headers=headers,
            body={"token": "x", "reason": "y"} if method != "GET" else None,
        )
        # the guard is satisfied, so only routing decides: nothing is there (or, for a path that is a prefix
        # of a read route, that method is not allowed); never a success and never a session cookie
        if method == "GET" and re.fullmatch(r"/api/permits/[a-z]+", path):
            # (the permit detail route reads `/api/permits/<id>`: a word that is no permit id is refused so)
            assert resp.status == 422 and resp.code() == "invalid_permit", (
                path,
                resp.status,
                resp.text[:150],
            )
        else:
            assert resp.status in (404, 405), (method, path, resp.status, resp.text[:150])
        assert not [c for c in resp.cookies if not c.startswith("fct_csrf_")], (method, path, resp.cookies)
        assert e2e.scan_texts({f"{method} {path}": resp.everything()}, stack.forbidden()) == []
    assert stack.state() == before and outcome_rows(stack.audit()) == rows


def test_the_profile_and_the_csrf_answers_carry_no_token_and_no_session(stack: Stack) -> None:
    me = raw(stack.port, "GET", "/api/me")
    assert me.status == 200 and not me.cookies
    assert set(me.json()) == {
        "actor_id",
        "auto_selected",
        "can_operate",
        "read_only",
        "reason",
        "remedies",
        "role",
    }
    assert me.json()["can_operate"] is True and me.json()["actor_id"] == e2e.OPERATOR
    csrf = raw(stack.port, "GET", "/api/csrf")
    assert set(csrf.json()) == {"csrf", "header"} and len(csrf.cookies) == 1
    assert csrf.cookies[0].startswith(f"fct_csrf_{stack.port}=")
    cookie = csrf.cookies[0].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    # a token sent anywhere is not a credential: a header, a cookie or a query changes nothing. (The real
    # tokens go in the header and the cookie only: a request line is written to the console's log, which is
    # scanned.)
    fake = "fct_not-a-real-token-0123456789abcdef"
    for token in (*stack.project.tokens.values(), fake):
        query = f"?token={fake}"
        headers = {"Authorization": f"Bearer {token}", "Cookie": f"actor={token}"}
        with_token = raw(stack.port, "GET", f"/api/me{query}", headers=headers)
        assert with_token.json() == me.json() and not with_token.cookies
        assert token not in with_token.everything()
    assert e2e.scan_texts({"me": me.everything(), "csrf": csrf.everything()}, stack.forbidden()) == []


# --------------------------------------------- S2: nothing secret in any answer, and none on any screen


def read_paths(stack: Stack) -> list[str]:
    """Every read route, concrete: the ones without a parameter with each Project and none, and the detail
    routes with the ids the console's own lists give."""
    doc = raw(stack.port, "GET", "/api/openapi.json").json()
    plain = [p for p, m in doc["paths"].items() if "get" in m and "{" not in p and p != "/api/csrf"]
    projects = [None, *CASES]
    out = []
    for path in plain:
        for project in projects:
            out.append(path if project is None else f"{path}?project={project}")
    candidates = raw(stack.port, "GET", "/api/candidates?limit=100").json()["items"]
    out += [f"/api/candidates/{c['candidate']}" for c in candidates]
    out += [f"/api/cases/{c}" for c in CASES]
    releases = raw(stack.port, "GET", "/api/releases?limit=100").json()["items"]
    out += [f"/api/releases/{r['release_id']}" for r in releases if "release_id" in r]
    permits = raw(stack.port, "GET", "/api/releases/permits?limit=100").json()["items"]
    out += [f"/api/permits/{p['permit_id']}" for p in permits if "permit_id" in p]
    flows = raw(stack.port, "GET", "/api/pipelines?limit=100").json()["items"]
    out += [f"/api/pipelines/{w['workflow_id']}" for w in flows if "workflow_id" in w]
    jobs = raw(stack.port, "GET", "/api/ledger/jobs?limit=100").json()["items"]
    out += [f"/api/jobs/{j['job_id']}" for j in jobs if "job_id" in j]
    return out


def test_no_response_holds_a_canary_a_token_hostile_markup_a_path_or_a_traceback(stack: Stack) -> None:
    page = Page(stack.port)
    paths = read_paths(stack)
    assert len(paths) >= 60, len(paths)
    problems: list[str] = []
    ok = 0
    for who, headers in (("stranger", {}), ("page", {"Cookie": page.cookie})):
        for path in paths:
            resp = raw(stack.port, "GET", path, headers=headers)
            assert resp.status in (200, 404, 422), (path, resp.status)
            ok += resp.status == 200
            problems += e2e.scan_texts({f"{who} {path}": resp.everything()}, stack.forbidden())
            assert not [h for h in resp.headers if h.startswith("access-control-")], path
    assert problems == []
    assert ok >= 80, f"only {ok} reads answered 200"
    log = stack.console.raw_output()
    assert e2e.scan_texts({"console.log": log}, stack.forbidden(log=True)) == []
    # the one 5xx the log may hold is the positive twin of `cancel_workflow`, which asks a Temporal that is
    # not running in this stack (the console answers 503); no other route and no traceback
    server_errors = re.findall(r'"(\w+) (\S+) HTTP/1\.1" (5\d\d)', log)
    assert all(e == ("POST", PATHS["cancel_workflow"], "503") for e in server_errors), server_errors
    assert "Traceback" not in log
    assert f"operations run as {e2e.OPERATOR} (model_operator)" in log and "no login" in log


def test_every_screen_the_browser_rendered_holds_no_raw_data_secret_token_or_hostile_markup(
    stack: Stack,
) -> None:
    read_only = e2e.start_console(stack.project, stack.work, operate_as=None, name="console-read-only")
    try:
        run = e2e.run_playwright(
            CONSOLE,
            base_url=stack.console.base_url,
            tokens=stack.project.tokens,
            out_dir=stack.work / "playwright",
            specs=("scan.spec.ts",),
            timeout_s=300,
            secrets=stack.project.secrets(),
            read_only_base_url=read_only.base_url,
        )
        read_only_log = read_only.raw_output()
    finally:
        read_only.stop()
    assert run.problems(("scan.spec.ts",)) == [], run.output[-3000:]
    assert {r.project for r in run.results} == {"chromium"}
    out = run.out_dir
    texts = {**e2e.read_dumps(out), **e2e.read_network(out), "console-read-only.log": read_only_log}
    views = e2e.nav_routes(CONSOLE)
    assert "/getting-started" in views and len(texts) >= 2 * (len(views) + 3 + 1) + 2
    assert e2e.scan_texts(texts, stack.forbidden()) == []
    required = e2e.required_dumps(CONSOLE, ("scan.spec.ts",))
    assert e2e.dump_problems(out, minimum=len(e2e.read_dumps(out)), required=required) == []
    for page in (json.loads(t) for t in e2e.read_dumps(out).values()):
        assert page["xss_executed"] is False and page["injected_elements"] == 0, page["route"]
        assert "Actor token" not in page["text"] and 'type="password"' not in page["html"], page["route"]


# ------------------------------------------------ S2: the attack matrix can find a missing check


class StandIn(BaseHTTPRequestHandler):
    """A stand-in for the console's write guard that can skip one check. It answers `/api/csrf` like the
    console and any write like the guard does (the refusal's `error` code), or accepts it (200) when its
    check is off."""

    checks: set[str] = set()  # which of host, origin, fetch, csrf this stand-in performs
    token = "z" * 43

    def log_message(self, *_args: Any) -> None:
        pass

    def _send(self, status: int, body: dict[str, Any], cookie: str | None = None) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        port = self.server.server_address[1]
        self._send(
            200,
            {"csrf": self.token, "header": "X-CSRF-Token"},
            f"fct_csrf_{port}={self.token}; HttpOnly; SameSite=Strict",
        )

    def do_POST(self) -> None:
        port = self.server.server_address[1]
        length = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(length)
        cls = type(self)
        host, origin = self.headers.get("Host", ""), self.headers.get("Origin")
        cookie = {
            k: v for k, _, v in (c.strip().partition("=") for c in self.headers.get("Cookie", "").split(";"))
        }
        if "host" in cls.checks and host not in (f"{LOOPBACK}:{port}", f"localhost:{port}"):
            return self._send(403, {"error": "bad_host"})
        if "origin" in cls.checks:
            if origin is None:
                return self._send(403, {"error": "origin_required"})
            if origin not in (f"http://{LOOPBACK}:{port}", f"http://localhost:{port}"):
                return self._send(403, {"error": "cross_origin"})
        if "fetch" in cls.checks and self.headers.get("Sec-Fetch-Site") == "cross-site":
            return self._send(403, {"error": "cross_site"})
        if "csrf" in cls.checks:
            header = self.headers.get("X-CSRF-Token")
            if not header or header != cookie.get(f"fct_csrf_{port}") or header != cls.token:
                return self._send(403, {"error": "csrf_invalid"})
        self._send(200, {"ok": True})


def stand_in(checks: set[str]) -> tuple[HTTPServer, int]:
    handler = type("Configured", (StandIn,), {"checks": set(checks)})
    server = HTTPServer((LOOPBACK, 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, int(server.server_address[1])


@pytest.mark.parametrize(
    ("skipped", "caught"),
    [
        ("host", {"host:evil", "host:rebinding", "host:suffix", "host:wrong-port"}),
        (
            "origin",
            {
                "origin:foreign",
                "origin:null",
                "origin:other-port",
                "origin:https",
                "origin:suffix",
                "origin:none",
            },
        ),
        ("fetch", {"fetch:cross-site"}),
        (
            "csrf",
            {
                "csrf:no-header",
                "csrf:no-cookie",
                "csrf:neither",
                "csrf:mismatch",
                "csrf:other-start",
                "csrf:empty",
            },
        ),
    ],
)
def test_the_matrix_finds_exactly_the_check_a_stand_in_leaves_out(skipped: str, caught: set[str]) -> None:
    server, port = stand_in({"host", "origin", "fetch", "csrf"} - {skipped})
    try:
        found = holes(port)
    finally:
        server.shutdown()
        server.server_close()
    assert set(found) == caught, found
    assert all(len(v) == len(PATHS) for v in found.values()), "every operation was attacked"


def test_the_matrix_is_silent_on_a_full_stand_in_and_finds_everything_on_one_that_checks_nothing() -> None:
    server, port = stand_in({"host", "origin", "fetch", "csrf"})
    try:
        assert holes(port) == {}
    finally:
        server.shutdown()
        server.server_close()
    server, port = stand_in(set())
    try:
        found = holes(port)
    finally:
        server.shutdown()
        server.server_close()
    assert set(found) == {a.name for a in attacks(port)}, (
        "an attack was not noticed on a server that accepts everything"
    )


# --------------------------------------------------------- S2: what the open write does not defend against


def test_the_limit_adr_0073_accepts_is_stated_and_it_is_the_only_one(stack: Stack) -> None:
    """A process on this Mac that holds the console's CSRF value operates as the console's actor: that is
    the decision ADR-0073 records (D-3), not a hole this module can close. What it still cannot do: the
    operations are the five of the policy, the actor is the one resolved at start, and a permit is not among
    them."""
    page = Page(stack.port)  # the process fetches the value like any page does
    ok = page.post(PATHS["cancel_job"], body_of("cancel_job"))
    assert ok.code() not in GUARD  # it is let through to the operation
    assert raw(stack.port, "GET", "/api/me").json()["actor_id"] == e2e.OPERATOR
    for path in ("/api/operations/permits/issue", "/api/operations/permits/revoke"):
        assert page.post(path, {"request_id": "y23-limit-0001"}).status in (404, 405)
    bar = (CONSOLE / "src" / "components" / "OperationsBar.tsx").read_text(encoding="utf-8")
    catalog = (CONSOLE / "src" / "i18n" / "messages" / "en" / "components.ts").read_text(encoding="utf-8")
    assert '"components.ops.open"' in bar and "Anyone who can reach this port can operate." in catalog, (
        "the bar no longer states the limit"
    )


# what each operation that passes the guard answers in this stack, and why: the answers are deterministic
AFTER_THE_GUARD = {
    # no job has this id
    "cancel_job": (404, "unknown_job"),
    # no Temporal server is supervised in the fixture stack
    "cancel_workflow": (503, "temporal_unavailable"),
    # the policy: the console's actor is a model_operator, and only a reviewer may decide a review item
    "review_decide": (403, "forbidden"),
}


@pytest.mark.parametrize("op", list(AFTER_THE_GUARD))
def test_an_operation_that_reaches_its_operation_is_audited_via_console_open_whatever_it_answers(
    stack: Stack, op: str
) -> None:
    page = Page(stack.port)
    before = len(stack.audit())
    body = body_of(op)
    resp = page.post(PATHS[op], body)
    assert (resp.status, resp.code()) == AFTER_THE_GUARD[op], (op, resp.status, resp.text[:200])
    assert resp.code() not in GUARD  # (it got past the guard; the operation, or the policy, answered)
    rows = [e for e in stack.audit()[before:] if e.detail.get("operation") == op]
    # the intent row comes first, then the outcome row (a refusal by the operation is written as a denial)
    assert [(e.kind, e.outcome) for e in rows] == [(act.INTENT_KIND, "recorded"), (act.AUDIT_KIND, "deny")], [
        (e.kind, e.outcome) for e in rows
    ]
    for entry in rows:
        assert entry.detail["via"] == "console_open", (op, entry.kind)
        assert entry.actor_id == e2e.OPERATOR and entry.actor_role == "model_operator"
        assert entry.detail["request_id"] == body["request_id"]
    # nothing about the target changed: the ledger moved by the audit only
    assert stack.state()["SELECT COUNT(*) FROM review_decisions"] == [(0,)]
