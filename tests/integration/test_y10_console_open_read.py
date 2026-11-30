"""Y10-S1: the console opens at once with no sign-in, in a REAL browser (Playwright, chromium), against a real
console process.

ADR-0072 opened reading; ADR-0073 removed the login altogether. The stack is the one `factory console-e2e`
builds (`console.e2echeck`): a fixture project (a released candidate, permits, prediction records, jobs, a
budget, a pipeline workflow, a parameter search, canary strings and hostile strings where raw data could
live), the frontend built fresh from `console/`, and `factory console serve --as operator` as its own
process, plus a second console over the same project started with no `--as` (it resolves nobody, so it is
read-only). Chromium runs `open.spec.ts` of `console/e2e/`:

* against the operating console, in a browser that has never been anywhere: every screen of the navigation,
  each candidate's page, the detail screens and an unknown route, at once, with the bar that says the
  operations are open and who they run as, no sign-in of any kind, no write while only looking, and no
  cookie and no storage; the operations screen enabled with its confirmation step and no permit control;
* against the read-only console: the bar says read-only and why, every control is disabled, a forced click
  sends nothing, and reading is unchanged.

The browser made no request to another origin, reported no CSP violation, no console error and no script
error.

Then, in Python, from the files the browser run wrote: every screen's text and DOM and every answer the
browser received, scanned for the canaries (raw SMS, image, customer history, evaluation labels, a
secret, job payloads, model outputs), the actor tokens, hostile markup and project paths; the ledger and
the audit chain, which a read-only visit must not move.

What this does not show: other engines (Firefox, WebKit), another operating system, a console reached
over anything but loopback. The tests need Node, `console/node_modules` with `@playwright/test` and the
chromium Playwright pins in its browser cache (a human fetched it once, with the network). Without them
they FAIL with the reason (never skip). `Y07_CONSOLE_DIR` points them at another copy of `console/` (a
pre-release check of a patched bundle); it is honoured only for the repository's `console/` or a
directory under a temp root."""

from __future__ import annotations

import json
import os
import re
import sys
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.console import e2echeck as e2e

CONSOLE, CONSOLE_NOTE = e2e.console_dir_from_env(os.environ)
print(CONSOLE_NOTE, file=sys.stderr)
# Under `--dist loadgroup` this mark keeps the module on one worker. Under the default distribution (`-n
# 4`) its tests are spread over workers and each worker builds its OWN stack (about 17 s of setup
# measured on the Mac, with the browser runs of the module-scoped fixture), so a test must not rely on
# traffic made by another test.
pytestmark = pytest.mark.xdist_group("y10-e2e")

OPEN_SPEC = ("open.spec.ts",)
ROUTES = (
    "/getting-started",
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
    "/quick",
    "/tracking",
    "/evaluations",
    "/data",
    "/activity",
)
TITLES = (
    "every screen is shown at once with no sign-in, the bar says the operations are open",
    "the detail screens are reached through links",
    "the operations screen is enabled, asks for a confirmation before anything is sent",
    "a console that resolved nobody is read-only",
)


def toolchain_or_fail() -> e2e.Toolchain:
    result = e2e.check_toolchain(CONSOLE, dict(os.environ))
    assert isinstance(result, e2e.Toolchain), (
        f"Y10 needs the browser toolchain, not a skip: reason={result.reason}: {result.text()}"
    )
    return result


@dataclass
class Ledger:
    state: list[Any]
    audit: list[tuple[str, str, str]]


@dataclass
class Visit:
    project: e2e.FixtureProject
    console: e2e.ConsoleProcess
    read_only: e2e.ConsoleProcess  # the same project, started with no `--as`: it resolves nobody
    toolchain: e2e.Toolchain
    work: Path
    opened: e2e.PlaywrightRun  # open.spec.ts against the console
    before: Ledger
    after_open: Ledger


def ledger_of(project: e2e.FixtureProject) -> Ledger:
    import sqlite3

    from mlops_factory.approval.audit import AuditTrail
    from mlops_factory.control.db import connect

    conn = sqlite3.connect(project.paths.control_db)
    try:
        state = [
            [tuple(r) for r in conn.execute(q).fetchall()]
            for q in (
                "SELECT name, value, set_by, reason FROM flags ORDER BY name",
                "SELECT job_id, state FROM jobs ORDER BY job_id",
                "SELECT COUNT(*) FROM release_permits",
                "SELECT COUNT(*) FROM permit_revocations",
                "SELECT COUNT(*) FROM review_decisions",
                "SELECT COUNT(*) FROM events",
            )
        ]
    finally:
        conn.close()
    audit_conn = connect(project.paths.control_db)
    try:
        trail = AuditTrail(audit_conn)
        assert trail.verify() == []
        rows = [(e.kind, e.outcome, e.actor_id) for e in trail.entries()]
    finally:
        audit_conn.close()
    return Ledger(state, rows)


@pytest.fixture(scope="module")
def visit(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Visit]:
    from mlops_factory.testing.kits.approval import shared_template

    tool = toolchain_or_fail()
    work = tmp_path_factory.mktemp("y10-e2e")
    project: e2e.FixtureProject | None = None
    console: e2e.ConsoleProcess | None = None
    read_only: e2e.ConsoleProcess | None = None
    try:
        built = e2e.prepare_stack(
            CONSOLE, work, base_env=dict(os.environ), template=shared_template(tmp_path_factory)
        )
        assert not isinstance(built, e2e.Refusal), built.text()
        project, console = built
        read_only = e2e.start_console(project, work, operate_as=None, name="console-read-only")
        before = ledger_of(project)
        opened = e2e.run_playwright(
            CONSOLE,
            base_url=console.base_url,
            tokens=project.tokens,
            out_dir=work / "playwright-open",
            specs=OPEN_SPEC,
            timeout_s=300,
            secrets=project.secrets(),
            read_only_base_url=read_only.base_url,
        )
        after_open = ledger_of(project)
        yield Visit(project, console, read_only, tool, work, opened, before, after_open)
    finally:
        if read_only is not None:
            read_only.stop()
        if console is not None:
            console.stop()
        if project is not None:
            project.close()


# ----------------------------------------------------------------------------- S1: every screen, no sign-in


def test_the_navigation_this_test_expects_is_the_navigation_of_the_console() -> None:
    nav = (CONSOLE / "src" / "nav.ts").read_text(encoding="utf-8")
    assert tuple(re.findall(r'path: "([^"]+)"', nav)) == ROUTES, (
        "a screen was added or removed: update this test"
    )


def test_a_real_chromium_opens_the_console_with_no_sign_in_and_every_screen_is_shown(visit: Visit) -> None:
    run = visit.opened
    assert run.problems(OPEN_SPEC) == [], run.output[-3000:]
    for start in TITLES:
        assert any(r.title.startswith(start) for r in run.results), (start, [r.title for r in run.results])
    assert len(run.results) == len(TITLES)
    # the engine is the real chromium of Playwright's browser cache, not a DOM emulation
    assert {r.project for r in run.results} == {"chromium"}
    assert visit.toolchain.chromium == e2e._browser_revisions(CONSOLE)["chromium"]
    assert (
        visit.toolchain.browsers / f"chromium-{visit.toolchain.chromium}" / "INSTALLATION_COMPLETE"
    ).is_file()
    assert "Running" in run.output and "passed" in run.output


def test_every_screen_the_browser_rendered_is_there_at_once_with_the_bar_and_no_wall(visit: Visit) -> None:
    out = visit.opened.out_dir
    dumps = e2e.read_dumps(out)
    pages = [json.loads(t) for t in dumps.values()]
    seen = {(p["role"], p["route"]) for p in pages}
    assert {role for role, _ in seen} == {"operator", "read_only"}
    for route in ROUTES:
        assert ("operator", route) in seen, route
    assert ("operator", "/no-such-view") in seen
    assert ("operator", e2e.CONFIRMATION_STEP) in seen and ("read_only", e2e.LOCKED_OPERATIONS) in seen
    candidates = {route for role, route in seen if role == "operator" and route.startswith("/models/sha256:")}
    assert {f"/models/{d}" for d in visit.project.candidates} <= candidates, (
        "a candidate's page was not rendered"
    )
    # the detail screens the links lead to
    for detail in ("/cases/anomaly", "/releases/<id>"):
        assert ("operator", detail) in seen, detail
    assert any(r.startswith("/permits/permit-") for _, r in seen) and any(
        r.startswith("/jobs/job-") for _, r in seen
    )
    for page in pages:
        where = (page["role"], page["route"])
        # no login: not a token field, not a password field, not a sign-in or sign-out button
        assert "Actor token" not in page["text"] and "Sign in" not in page["text"], where
        assert "Sign out" not in page["text"] and 'type="password"' not in page["html"], where
        assert "<img" not in page["html"] and "<canvas" not in page["html"], where
        if page["role"] == "operator":
            assert "Operations are open: they run as operator (" in page["text"], where
            assert "Anyone who can reach this port can operate." in page["text"], where
        else:
            assert "Read-only." in page["text"], where
            assert "Operations are open: they run as" not in page["text"], where
    # the data is on the screens, not just a frame
    by_route = {p["route"]: p["text"] for p in pages if p["role"] == "operator"}
    assert "sha256:" in by_route["/models"] and re.search(r"rel-[0-9a-f]{16}", by_route["/release"])
    assert "Operating actor\noperator" in by_route["/"]
    assert "Getting Started" in by_route["/getting-started"]
    # no script ran, no element came from data, no external request; every screen is there for both consoles
    assert e2e.dump_problems(out, minimum=len(dumps), required=e2e.required_dumps(CONSOLE, OPEN_SPEC)) == []


def test_the_browser_asked_only_the_console_and_changed_nothing(visit: Visit) -> None:
    assert visit.opened.problems(OPEN_SPEC) == []
    records = {k: json.loads(v) for k, v in e2e.read_network(visit.opened.out_dir).items()}
    assert set(records) == {"net/open-operating.json", "net/open-operations.json", "net/open-read-only.json"}
    assert e2e.network_problems(visit.opened.out_dir, minimum_files=3, labels=e2e.net_labels(OPEN_SPEC)) == []
    writes = []
    for name, record in records.items():
        assert record["console_errors"] == [], (name, record["console_errors"])
        assert not [
            m for m in record["console"] if re.search(r"content security policy|refused to", m, re.I)
        ], name
        for r in record["responses"]:
            if "x-e2e-unread" in r["headers"]:  # (the page closed while its headers were being read)
                continue
            assert "access-control-allow-origin" not in r["headers"], r["url"]
            assert "default-src 'self'" in r["headers"].get("content-security-policy", ""), r["url"]
            assert "set-cookie" not in r["headers"], f"the console set a cookie to a viewer: {r['url']}"
            if r["method"] == "GET":
                assert r["status"] in (200, 304), (r["url"], r["status"])
            else:
                writes.append((r["method"], r["url"], r["status"]))
    # looking at the screens made no write (the writes the specs make come from other pages, and their answers
    # are asserted in the specs themselves)
    assert writes == [], writes

    def profiles(label: str) -> list[dict[str, Any]]:
        return [json.loads(r["body"]) for r in records[label]["responses"] if r["url"] == "/api/me"]

    operating = profiles("net/open-operating.json")
    assert operating and all(m["can_operate"] is True and m["actor_id"] == "operator" for m in operating)
    read_only = profiles("net/open-read-only.json")
    assert read_only and all(m["can_operate"] is False and m["actor_id"] is None for m in read_only)
    # nothing about the visit is in the ledger or the audit chain (a reader is not an actor)
    assert visit.after_open.state == visit.before.state, "a visit changed the ledger"
    # (the one thing the spec does that is not looking: it POSTs and DELETEs the removed session
    # route; the guard refuses both and writes each down as a refusal with no actor)
    audit = visit.after_open.audit
    assert audit[: len(visit.before.audit)] == visit.before.audit, "the audit chain was changed"
    added = audit[len(visit.before.audit) :]
    assert added == [("console_refused", "deny", None)] * 2, added


def test_no_raw_data_secret_token_or_hostile_markup_reached_the_screens_the_wire_or_the_logs(
    visit: Visit,
) -> None:
    assert visit.opened.problems(OPEN_SPEC) == []
    forbidden = visit.project.secrets()
    forbidden.update({f"hostile:{k}": v for k, v in e2e.HOSTILE.items()})
    texts: dict[str, str] = {}
    for name, text in {
        **e2e.read_dumps(visit.opened.out_dir),
        **e2e.read_network(visit.opened.out_dir),
    }.items():
        texts[f"open/{name}"] = text
    texts["console.log"] = visit.console.raw_output()
    texts["console-read-only.log"] = visit.read_only.raw_output()
    assert len(texts) >= 25
    assert e2e.scan_texts(texts, forbidden) == []
    # the planted markup is shown as a marker or not at all
    marked = "".join(t for k, t in texts.items() if k.startswith("open/dom/"))
    assert re.search(r"text-sha256:[0-9a-f]{12}", marked), "the planted job columns are shown as markers"
    for log in (visit.console.raw_output(), visit.read_only.raw_output()):
        assert re.findall(r"HTTP/1\.1\" 5\d\d", log) == [] and "Traceback" not in log


def test_the_playwright_reports_are_the_evidence_not_the_exit_code_alone(visit: Visit) -> None:
    report = json.loads((visit.opened.out_dir / "report.json").read_text(encoding="utf-8"))
    stats = report["stats"]
    assert stats["unexpected"] == 0 and stats["flaky"] == 0 and stats["skipped"] == 0
    assert stats["expected"] == len(visit.opened.results) == len(TITLES)
    assert report["config"]["projects"][0]["name"] == "chromium"


# -------------------------------- the spec can fail: against a console that misbehaves, or is not there

LOGIN_PAGE = (
    b"<!doctype html><title>console</title><body><h1>MLOps Factory console</h1>"
    b'<label>Actor token <input type="password"></label><button>Sign in</button></body>'
)


class LoginWall(BaseHTTPRequestHandler):
    """A stand-in for a console that shows a login field on every page and has no operations bar or API."""

    def do_GET(self) -> None:
        body = LOGIN_PAGE if not self.path.startswith("/api/") else b'{"error":"not_found"}'
        self.send_response(200 if not self.path.startswith("/api/") else 404)
        self.send_header("Content-Type", "text/html" if body is LOGIN_PAGE else "application/json")
        self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: Any) -> None:
        pass


FIRST_TEST = ("open.spec.ts", "--grep", "every screen is shown at once with no sign-in")


def test_open_spec_fails_against_a_console_that_shows_a_login_field_and_no_bar(
    visit: Visit, tmp_path: Path
) -> None:
    server = HTTPServer((e2e.LOOPBACK, 0), LoginWall)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://{e2e.LOOPBACK}:{server.server_address[1]}"
        run = e2e.run_playwright(
            CONSOLE,
            base_url=url,
            tokens={},
            out_dir=tmp_path / "wall",
            specs=FIRST_TEST,
            timeout_s=200,
            read_only_base_url=url,
        )
    finally:
        server.shutdown()
        server.server_close()
    assert run.returncode != 0
    assert [r.status for r in run.results] == ["unexpected"], [r.status for r in run.results]
    assert any("unexpected" in p for p in run.problems(("open.spec.ts",)))
    # it failed for the reason it should: the bar that says the operations are open is not there
    assert "operations-bar" in run.output
    # and the same spec against the real console passes (the control)
    good = e2e.run_playwright(
        CONSOLE,
        base_url=visit.console.base_url,
        tokens={},
        out_dir=tmp_path / "good",
        specs=FIRST_TEST,
        timeout_s=200,
        read_only_base_url=visit.read_only.base_url,
    )
    assert good.problems(("open.spec.ts",)) == [] and len(good.results) == 1


def test_open_spec_fails_when_the_console_is_not_there_and_never_skips(visit: Visit, tmp_path: Path) -> None:
    nowhere = f"http://{e2e.LOOPBACK}:{e2e.free_port()}"
    run = e2e.run_playwright(
        CONSOLE,
        base_url=nowhere,
        tokens={},
        out_dir=tmp_path / "nowhere",
        specs=OPEN_SPEC,
        timeout_s=250,
        read_only_base_url=nowhere,
    )
    assert run.returncode != 0
    assert {r.status for r in run.results} == {"unexpected"} and len(run.results) == len(TITLES)
    assert not [r for r in run.results if r.status == "skipped"]
    assert run.problems(OPEN_SPEC)


def test_open_spec_fails_when_it_is_given_no_read_only_console_and_never_skips(
    visit: Visit, tmp_path: Path
) -> None:
    """The spec of the read-only console needs that console's address: without it, that test FAILS (it does
    not skip), and the others still run against the console they were given."""
    run = e2e.run_playwright(
        CONSOLE,
        base_url=visit.console.base_url,
        tokens={},
        out_dir=tmp_path / "no-read-only",
        specs=OPEN_SPEC,
        timeout_s=250,
        read_only_base_url=None,
    )
    by_title = {r.title: r.status for r in run.results}
    assert len(by_title) == len(TITLES) and "skipped" not in by_title.values()
    failed = [t for t, status in by_title.items() if status == "unexpected"]
    assert len(failed) == 1 and failed[0].startswith("a console that resolved nobody is read-only"), by_title
    assert "E2E_BASE_URL_READ_ONLY is not set" in run.output
    assert run.returncode != 0 and run.problems(OPEN_SPEC)
