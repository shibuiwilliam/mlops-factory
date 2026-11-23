"""Y10-S1: the console opens with no sign-in, in a REAL browser (Playwright, chromium), against a real
console process.

ADR-0072: reading is open. The stack is the one `factory console-e2e` builds (`console.e2echeck`): a
fixture project (a released candidate, permits, prediction records, jobs, a budget, a pipeline workflow,
a parameter search, canary strings and hostile strings where raw data could live), the frontend built
fresh from `console/`, and `factory console serve` as its own process; plus a second process over the
same project started with `--require-login`. Chromium runs two specs of `console/e2e/`:

* `open.spec.ts` (against the default console): a browser that has never signed in opens the console and
  sees every screen of the navigation, each candidate's page and an unknown route, read-only, with the
  notice that says so and no sign-in wall; the operations are shown locked with the reason and nothing
  can be typed or sent; "Sign in" opens a panel and Escape or Cancel closes it. The browser made no
  request to another origin, reported no CSP violation, no console error and no script error, wrote
  nothing, and stored nothing (no cookie, no storage).
* `require-login.spec.ts` (against the `--require-login` console): every read is 401, the whole page is
  the sign-in view, and signing in opens the console and signing out closes it again.

Then, in Python, from the files the browser run wrote: every screen's text and DOM and every answer the
browser received, scanned for the canaries (raw SMS, image, customer history, evaluation labels, a
secret, job payloads, model outputs), the actor tokens, hostile markup and project paths; the ledger and
the audit chain, which an anonymous visit must not move. And the specs are shown to discriminate: each
is run against the OTHER console and must fail (an open console is not a wall; a walled console is not
open).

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
from collections.abc import Iterator
from dataclasses import dataclass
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
STRICT_SPEC = ("require-login.spec.ts",)
ROUTES = (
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
)
NOTICE = "Read-only: you are viewing without signing in"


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
    strict: e2e.ConsoleProcess
    toolchain: e2e.Toolchain
    work: Path
    opened: e2e.PlaywrightRun  # open.spec.ts against the default console
    walled: e2e.PlaywrightRun  # require-login.spec.ts against the --require-login console
    before: Ledger
    after_open: Ledger
    after_walled: Ledger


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
    strict: e2e.ConsoleProcess | None = None
    try:
        built = e2e.prepare_stack(
            CONSOLE, work, base_env=dict(os.environ), template=shared_template(tmp_path_factory)
        )
        assert not isinstance(built, e2e.Refusal), built.text()
        project, console = built
        strict = e2e.start_console(project, work, require_login=True, name="y10-strict")
        before = ledger_of(project)
        opened = e2e.run_playwright(
            CONSOLE,
            base_url=console.base_url,
            tokens=project.tokens,
            out_dir=work / "playwright-open",
            specs=OPEN_SPEC,
            timeout_s=300,
            secrets=project.secrets(),
        )
        after_open = ledger_of(project)
        walled = e2e.run_playwright(
            CONSOLE,
            base_url=console.base_url,
            tokens=project.tokens,
            out_dir=work / "playwright-walled",
            specs=STRICT_SPEC,
            timeout_s=300,
            secrets=project.secrets(),
            login_url=strict.base_url,
        )
        after_walled = ledger_of(project)
        yield Visit(project, console, strict, tool, work, opened, walled, before, after_open, after_walled)
    finally:
        for proc in (strict, console):
            if proc is not None:
                proc.stop()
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
    titles = {r.title for r in run.results}
    assert any(t.startswith("with no sign-in, every screen is shown read-only") for t in titles), titles
    assert any(t.startswith("operations are shown locked with the reason") for t in titles), titles
    assert any(t.startswith("Sign in opens a panel over the view") for t in titles), titles
    # the engine is the real chromium of Playwright's browser cache, not a DOM emulation
    assert {r.project for r in run.results} == {"chromium"}
    assert visit.toolchain.chromium == e2e._browser_revisions(CONSOLE)["chromium"]
    assert (
        visit.toolchain.browsers / f"chromium-{visit.toolchain.chromium}" / "INSTALLATION_COMPLETE"
    ).is_file()
    assert "Running" in run.output and "passed" in run.output


def test_every_screen_the_browser_rendered_without_a_session_is_read_only_and_has_no_wall(
    visit: Visit,
) -> None:
    out = visit.opened.out_dir
    dumps = e2e.read_dumps(out)
    pages = [json.loads(t) for t in dumps.values()]
    seen = {(p["role"], p["route"]) for p in pages}
    assert {r for role, r in seen if role != "anonymous"} == set(), (
        "this run is a browser that never signed in"
    )
    for route in ROUTES:
        assert ("anonymous", route) in seen, route
    assert ("anonymous", "/no-such-view") in seen
    assert ("anonymous", "/operations (locked)") in seen and ("anonymous", "sign-in-panel") in seen
    candidates = {route for _, route in seen if route.startswith("/models/sha256:")}
    assert {f"/models/{d}" for d in visit.project.candidates} <= candidates, (
        "a candidate's page was not rendered"
    )
    for page in pages:
        if page["route"] == "sign-in-panel":
            assert "Actor token" in page["text"]  # the panel the person opened
            continue
        assert NOTICE in page["text"], (page["route"], "the read-only notice is missing")
        assert "Actor token" not in page["text"], (
            page["route"],
            "a token field is shown without being asked",
        )
        assert "(anonymous)" in page["text"] and "Sign out" not in page["text"], page["route"]
        assert "<img" not in page["html"] and "<canvas" not in page["html"], page["route"]
    # the data is on the screens, not just a frame
    by_route = {p["route"]: p["text"] for p in pages}
    assert "sha256:" in by_route["/models"] and re.search(r"rel-[0-9a-f]{16}", by_route["/release"])
    assert "not signed in" in by_route["/"]
    assert "can operate" not in by_route["/"]
    locked = by_route["/operations (locked)"]
    assert "Operations need you to sign in" in locked
    # no script ran, no element came from data, no external request; every screen is there for the one role
    assert e2e.dump_problems(out, minimum=len(dumps), required=e2e.required_dumps(CONSOLE, OPEN_SPEC)) == []


def test_the_anonymous_browser_asked_only_the_console_and_changed_nothing(visit: Visit) -> None:
    assert visit.opened.problems(OPEN_SPEC) == []
    records = {k: json.loads(v) for k, v in e2e.read_network(visit.opened.out_dir).items()}
    assert set(records) == {"net/open-anonymous.json", "net/open-operations.json", "net/open-sign-in.json"}
    assert e2e.network_problems(visit.opened.out_dir, minimum_files=3, labels=e2e.net_labels(OPEN_SPEC)) == []
    writes = []
    for name, record in records.items():
        assert record["console_errors"] == [], (name, record["console_errors"])
        assert not [
            m for m in record["console"] if re.search(r"content security policy|refused to", m, re.I)
        ], name
        for r in record["responses"]:
            assert "access-control-allow-origin" not in r["headers"], r["url"]
            assert "default-src 'self'" in r["headers"].get("content-security-policy", ""), r["url"]
            assert "set-cookie" not in r["headers"], (
                f"the console set a cookie to a viewer with no session: {r['url']}"
            )
            if r["method"] == "GET":
                assert r["status"] in (200, 304), (
                    r["url"],
                    r["status"],
                )
            else:
                writes.append((r["method"], r["url"], r["status"]))
    # the screens, read by a browser that never signed in, made no write (the refused writes of the specs
    # come from other pages; their answers are asserted in the specs themselves)
    assert writes == [], writes
    me = [
        json.loads(r["body"])
        for r in records["net/open-anonymous.json"]["responses"]
        if r["url"] == "/api/me"
    ]
    assert me and all(m["authenticated"] is False and m["actor_id"] == "(anonymous)" for m in me)
    # nothing about the visit is in the ledger or the audit chain (the viewer is not an actor)
    assert visit.after_open.state == visit.before.state, "an anonymous visit changed the ledger"
    assert visit.after_open.audit == visit.before.audit, "an anonymous visit left audit rows"
    assert all(actor != "(anonymous)" for _, _, actor in visit.after_open.audit)


def test_no_raw_data_secret_token_or_hostile_markup_reached_the_screens_the_wire_or_the_logs(
    visit: Visit,
) -> None:
    assert visit.opened.problems(OPEN_SPEC) == [] and visit.walled.problems(STRICT_SPEC) == []
    forbidden = visit.project.secrets()
    forbidden.update({f"hostile:{k}": v for k, v in e2e.HOSTILE.items()})
    texts: dict[str, str] = {}
    for label, run in (("open", visit.opened), ("walled", visit.walled)):
        for name, text in {**e2e.read_dumps(run.out_dir), **e2e.read_network(run.out_dir)}.items():
            texts[f"{label}/{name}"] = text
    texts["console.log"] = visit.console.raw_output()
    texts["console-require-login.log"] = visit.strict.raw_output()
    assert len(texts) >= 25
    assert e2e.scan_texts(texts, forbidden) == []
    # the planted markup is shown as a marker or not at all
    marked = "".join(t for k, t in texts.items() if k.startswith("open/dom/"))
    assert re.search(r"text-sha256:[0-9a-f]{12}", marked), "the planted job columns are shown as markers"
    for log in (visit.console.raw_output(), visit.strict.raw_output()):
        assert re.findall(r"HTTP/1\.1\" 5\d\d", log) == [] and "Traceback" not in log


# ----------------------------------------------------------------------------- --require-login: the
# whole-page sign-in


def test_with_require_login_a_real_browser_gets_only_the_sign_in_view_until_it_signs_in(visit: Visit) -> None:
    run = visit.walled
    assert run.problems(STRICT_SPEC) == [], run.output[-3000:]
    assert {r.project for r in run.results} == {"chromium"}
    assert run.results[0].title.startswith("with --require-login every read is refused")
    record = json.loads(e2e.read_network(run.out_dir)["net/require-login.json"])
    responses = record["responses"]
    first_session = next(
        i
        for i, r in enumerate(responses)
        if r["method"] == "POST" and r["url"] == "/api/session" and r["status"] == 200
    )
    before = [r for r in responses[:first_session] if r["url"].startswith("/api/") and r["method"] == "GET"]
    me = [r for r in before if r["url"] == "/api/me"]
    assert me and all(r["status"] == 401 for r in me), "the page's own session check was not refused"
    for r in before:
        if r["url"] != "/api/health":
            assert r["status"] == 401, (r["url"], r["status"], "a read was answered before any sign-in")
            assert "sha256:" not in (r["body"] or ""), r["url"]
    after = [
        r for r in responses[first_session + 1 :] if r["url"] == "/api/overview" and r["method"] == "GET"
    ]
    assert any(r["status"] == 200 for r in after), "signing in did not open the reads"
    # this run signed in and out on purpose: the only things it added are session rows, never a state change
    assert visit.after_walled.state == visit.after_open.state
    added = visit.after_walled.audit[len(visit.after_open.audit) :]
    assert visit.after_walled.audit[: len(visit.after_open.audit)] == visit.after_open.audit
    assert {(k, o) for k, o, _ in added} <= {
        ("console_login", "allow"),
        ("console_login", "deny"),
        ("console_logout", "recorded"),
    }, added
    assert any(k == "console_login" and o == "allow" for k, o, _ in added)


def test_the_playwright_reports_are_the_evidence_not_the_exit_code_alone(visit: Visit) -> None:
    for run, count in ((visit.opened, 3), (visit.walled, 1)):
        report = json.loads((run.out_dir / "report.json").read_text(encoding="utf-8"))
        stats = report["stats"]
        assert stats["unexpected"] == 0 and stats["flaky"] == 0 and stats["skipped"] == 0
        assert stats["expected"] == len(run.results) == count
        assert report["config"]["projects"][0]["name"] == "chromium"


# ----------------------------------------------------------------------------- the specs discriminate


def test_the_open_spec_fails_against_a_console_that_asks_for_a_sign_in(visit: Visit, tmp_path: Path) -> None:
    """The old premise (a login wall for a viewer with no session) is what `--require-login` still is: the
    same spec,
    pointed at it, must come back failed, not as a pass."""
    run = e2e.run_playwright(
        CONSOLE,
        base_url=visit.strict.base_url,
        tokens=visit.project.tokens,
        out_dir=tmp_path / "open-against-walled",
        specs=OPEN_SPEC,
        timeout_s=300,
    )
    assert run.returncode != 0
    problems = run.problems(OPEN_SPEC)
    assert problems and any("unexpected" in p for p in problems), problems
    assert not (tmp_path / "open-against-walled" / "net" / "open-anonymous.json").exists(), (
        "the whole visit passed"
    )


def test_the_require_login_spec_fails_against_the_open_console(visit: Visit, tmp_path: Path) -> None:
    run = e2e.run_playwright(
        CONSOLE,
        base_url=visit.console.base_url,
        tokens=visit.project.tokens,
        out_dir=tmp_path / "walled-against-open",
        specs=STRICT_SPEC,
        timeout_s=300,
        login_url=visit.console.base_url,
    )
    assert run.returncode != 0
    problems = run.problems(STRICT_SPEC)
    assert problems and any("unexpected" in p for p in problems), problems


def test_the_require_login_spec_without_its_console_is_a_failure_not_a_skip(
    visit: Visit, tmp_path: Path
) -> None:
    run = e2e.run_playwright(
        CONSOLE,
        base_url=visit.console.base_url,
        tokens=visit.project.tokens,
        out_dir=tmp_path / "no-login-url",
        specs=STRICT_SPEC,
        timeout_s=200,
    )
    assert run.returncode != 0 and run.problems(STRICT_SPEC)
    assert all(r.status != "skipped" for r in run.results)
