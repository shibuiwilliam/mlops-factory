"""Y23-S1: what M9 added to the console, in a REAL browser (Playwright, chromium), against a real console.

The stack is the one `factory console-e2e` builds (`console.e2echeck`): a fixture project (a released
candidate, permits, prediction records, jobs, a budget, a pipeline workflow, a parameter search whose first
trial value is a long decimal, canary strings and hostile strings), the frontend built fresh from `console/`,
and `factory console serve --as operator` as its own process. Chromium runs `m9.spec.ts` of `console/e2e/`,
one test per point of the request (ADR-0073):

1. the explanation chips (the first chip of each of the 13 screens, and the operation and legend chips)
   open with Enter and Space, are named by `aria-describedby`, close with Escape, and do not open on hover
   (two painted frames after the pointer arrives; a delayed hover handler is not detected);
2. the Project and Model are chosen at the top and live in the address: reload, back and a shared link keep
   them, a bad address falls back in words, and a screen that is not about one Project says so;
3. every chart the fixture has data for is drawn, each with a title, a description and a table switch: 11
   screens (Overview, Cases, Search, Pipelines, Inference, Ledger, and the case, candidate, workflow and
   experiment detail screens; Development has one drawn and one empty chart), the set of charts of each
   screen pinned exactly; the screens whose data the fixture lacks (Release, Monitoring, Development's loops,
   Inference jobs, a release's timeline and Blue/Green) say "no data" in words and draw nothing;
4. and 5. a long decimal of the data is rounded to three decimals and every time reads
   `yyyy-mm-dd hh:mm:ss (zone)`, on every screen, in the browser's zone;
6. the page and its panels are light in a light and in a dark system setting, on every screen, the detail and
   Project views, an opened chip and the confirmation step: no element of any tag, gradient or half-opaque
   overlay is dark, and none is black (the kill-switch band is a strong colour, not black);
7. every resource link opens its own page with the Project kept and none leads to an answer of 400 or more;
8. Getting Started is the first item of the navigation, its banner closes and stays closed and comes back
   when the browser cannot remember;
9. one real write: Stop and Resume through the screen, each after a confirmation that arms after a moment.

Each test also asserts what the browser did: no request to another origin, no CSP violation, no console error,
no script error, no dialog. The bar that says the operations are open is asserted on the screens that points
(3), (4)(5), (7) and (8) walk, and at least once in the others. `m9-self.spec.ts`
runs the same checks on pages that are broken on purpose, to show each can fail.

Then, in Python, from the files the browser run wrote: every screen's text and DOM and every answer the
browser received, scanned for the canaries and the actor tokens; the text read again by a second
implementation of the format rules; the audit chain, which must show the Stop and the Resume with
`via=console_open`; and, on the real console, two faults (a black stylesheet; an inline script in the page)
that the specs must catch, each followed by the same run on the restored bundle that must pass.

What this does not show: other engines (Firefox, WebKit), another operating system, a console reached over
anything but loopback. The tests need Node, `console/node_modules` with `@playwright/test` and the chromium
Playwright pins in its browser cache (a human fetched it once, with the network). Without them they FAIL
with the reason (never skip). `Y07_CONSOLE_DIR` points them at another copy of `console/` (honoured only for
the repository's `console/` or a directory under a temp root)."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.approval.audit import AuditTrail
from mlops_factory.console import actions as act
from mlops_factory.console import e2echeck as e2e
from mlops_factory.control.db import connect

CONSOLE, CONSOLE_NOTE = e2e.console_dir_from_env(os.environ)
print(CONSOLE_NOTE, file=sys.stderr)
# Under the default distribution (`-n 4`) the tests of a module are spread over workers and each worker
# builds its OWN stack (about 17 s with the browser run), so a test must not rely on traffic of another test.
pytestmark = pytest.mark.xdist_group("y23-e2e")

SPECS = ("m9.spec.ts", "m9-self.spec.ts")
POINTS = (
    "(1) the explanation chips open with Enter and with Space",
    "(2) the Project and Model are chosen at the top",
    "(3) every chart the fixture has data for is drawn",
    "(4)(5) numbers are rounded to three decimals and every time reads yyyy-mm-dd hh:mm:ss (zone)",
    "(6) the page and its panels are light",
    "(7) every resource link goes to its own page",
    "(8) Getting Started is the first item of the navigation",
    "(9) one real write: Stop and Resume through the screen",
)
SELF_CHECKS = (
    "the light-theme check fails on a black page",
    "the format check fails on a long decimal",
    "the chip check fails on a chip that opens on hover",
    "the chart check fails on a picture with no table switch",
    "the browser watch records a request to another origin",
)
ROUTES = (*e2e.nav_routes(CONSOLE), *e2e.M9_PROJECT_ROUTES)
MISSING_RELEASE = "/api/releases/rel-" + "0" * 64


def toolchain_or_fail() -> e2e.Toolchain:
    result = e2e.check_toolchain(CONSOLE, dict(os.environ))
    assert isinstance(result, e2e.Toolchain), (
        f"Y23 needs the browser toolchain, not a skip: reason={result.reason}: {result.text()}"
    )
    return result


@dataclass
class Ledger:
    state: list[Any]
    audit: list[tuple[str, str, str | None]]
    rows: list[Any]


def ledger_of(project: e2e.FixtureProject) -> Ledger:
    conn = sqlite3.connect(project.paths.control_db)
    try:
        state = [
            [tuple(r) for r in conn.execute(q).fetchall()]
            for q in (
                "SELECT name, value, set_by FROM flags ORDER BY name",
                "SELECT job_id, state FROM jobs ORDER BY job_id",
                "SELECT COUNT(*) FROM release_permits",
                "SELECT COUNT(*) FROM permit_revocations",
                "SELECT COUNT(*) FROM review_decisions",
            )
        ]
    finally:
        conn.close()
    audit_conn = connect(project.paths.control_db)
    try:
        trail = AuditTrail(audit_conn)
        assert trail.verify() == [], "the audit hash chain does not verify"
        entries = list(trail.entries())
    finally:
        audit_conn.close()
    return Ledger(state, [(e.kind, e.outcome, e.actor_id) for e in entries], entries)


@dataclass
class Visit:
    project: e2e.FixtureProject
    console: e2e.ConsoleProcess
    toolchain: e2e.Toolchain
    work: Path
    run: e2e.PlaywrightRun
    before: Ledger
    after: Ledger


@pytest.fixture(scope="module")
def visit(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Visit]:
    from mlops_factory.testing.kits.approval import shared_template

    tool = toolchain_or_fail()
    work = tmp_path_factory.mktemp("y23-e2e")
    project: e2e.FixtureProject | None = None
    console: e2e.ConsoleProcess | None = None
    try:
        built = e2e.prepare_stack(
            CONSOLE, work, base_env=dict(os.environ), template=shared_template(tmp_path_factory)
        )
        assert not isinstance(built, e2e.Refusal), built.text()
        project, console = built
        before = ledger_of(project)
        run = e2e.run_playwright(
            CONSOLE,
            base_url=console.base_url,
            tokens=project.tokens,
            out_dir=work / "playwright",
            specs=SPECS,
            timeout_s=400,
            secrets=project.secrets(),
        )
        yield Visit(project, console, tool, work, run, before, ledger_of(project))
    finally:
        if console is not None:
            console.stop()
        if project is not None:
            project.close()


def spec_text(name: str) -> str:
    return (CONSOLE / "e2e" / name).read_text(encoding="utf-8")


# ----------------------------------------------------------------------------- S1: the nine points


def test_every_point_of_the_request_passes_in_a_real_chromium(visit: Visit) -> None:
    run = visit.run
    assert run.problems(SPECS) == [], run.output[-4000:]
    for start in (*POINTS, *SELF_CHECKS):
        assert any(r.title.startswith(start) for r in run.results), (start, [r.title for r in run.results])
    assert len(run.results) == len(POINTS) + len(SELF_CHECKS), [r.title for r in run.results]
    assert all(r.status == "expected" and r.annotations == () for r in run.results)
    # the engine is the real chromium of Playwright's browser cache, not a DOM emulation
    assert {r.project for r in run.results} == {"chromium"}
    assert visit.toolchain.chromium == e2e._browser_revisions(CONSOLE)["chromium"]
    assert (
        visit.toolchain.browsers / f"chromium-{visit.toolchain.chromium}" / "INSTALLATION_COMPLETE"
    ).is_file()
    report = json.loads((run.out_dir / "report.json").read_text(encoding="utf-8"))
    stats = report["stats"]
    assert stats["unexpected"] == 0 and stats["flaky"] == 0 and stats["skipped"] == 0
    assert stats["expected"] == len(run.results)
    assert report["config"]["projects"][0]["name"] == "chromium"


def test_the_specs_cannot_hide_a_check_in_a_skip_a_fixme_or_an_expected_failure() -> None:
    for name in SPECS:
        text = spec_text(name)
        assert not re.search(r"\.(skip|fixme|fail|only)\(|test\.slow\(|retries", text), name
    # every live test is one of the nine points, and every point has its test
    titles = re.findall(r'^test\("(\([0-9)(]+\) [^"]*)"', spec_text("m9.spec.ts"), flags=re.M)
    assert len(titles) == len(POINTS)
    for start in POINTS:
        assert len([t for t in titles if t.startswith(start)]) == 1, (start, titles)


def test_the_browser_saw_only_the_console_with_no_error_and_no_cookie_but_the_csrf_value(
    visit: Visit,
) -> None:
    assert visit.run.problems(SPECS) == []
    labels = e2e.net_labels(("m9.spec.ts",))
    assert (
        e2e.network_problems(visit.run.out_dir, minimum_files=len(labels), labels=e2e.net_labels(SPECS)) == []
    )
    records = {k: json.loads(v) for k, v in e2e.read_network(visit.run.out_dir).items()}
    assert set(records) == {f"net/{label}.json" for label in labels}
    posts: list[tuple[str, str, int]] = []
    for name, record in records.items():
        assert record["console_errors"] == [], (name, record["console_errors"])
        assert not [m for m in record["console"] if re.search(r"content security policy|refused to", m, re.I)]
        for r in record["responses"]:
            if "x-e2e-unread" in r["headers"]:  # (the page closed while its headers were being read)
                continue
            assert "access-control-allow-origin" not in r["headers"], r["url"]
            assert "default-src 'self'" in r["headers"].get("content-security-policy", ""), r["url"]
            cookies = [c for c in r["headers"].get("set-cookie", "").split("\n") if c]
            assert all(c.startswith("fct_csrf_") for c in cookies), (r["url"], cookies)
            if r["method"] == "GET":
                if r["url"] == MISSING_RELEASE and name in ("net/m9-links.json", "net/m9-theme.json"):
                    # the id that is not there, a control of the crawl and the theme check: 404, this one only
                    assert r["status"] == 404
                    continue
                assert r["status"] in (200, 304), (name, r["url"], r["status"])
            else:
                posts.append((r["method"], r["url"], r["status"]))
    # the only writes of the whole run are the real Stop and Resume (the browser run's one write test)
    assert posts == [
        ("POST", "/api/operations/kill-switch/stop", 200),
        ("POST", "/api/operations/kill-switch/resume", 200),
    ], posts
    # the dumps say the same from the page's side: no other origin, no CSP report, no script from data
    out = visit.run.out_dir
    dumps = e2e.read_dumps(out)
    assert e2e.dump_problems(out, minimum=len(ROUTES), required=e2e.required_dumps(CONSOLE, SPECS)) == []
    assert len(dumps) == len(ROUTES), len(dumps)


def test_no_raw_data_secret_token_or_hostile_markup_reached_the_screens_the_wire_or_the_logs(
    visit: Visit,
) -> None:
    assert visit.run.problems(SPECS) == []
    forbidden = visit.project.secrets()
    forbidden.update({f"hostile:{k}": v for k, v in e2e.HOSTILE.items()})
    texts = {**e2e.read_dumps(visit.run.out_dir), **e2e.read_network(visit.run.out_dir)}
    texts["console.log"] = visit.console.raw_output()
    assert len(texts) >= len(ROUTES) + len(e2e.M9_POINTS)
    assert e2e.scan_texts(texts, forbidden) == []
    log = visit.console.raw_output()
    assert re.findall(r"HTTP/1\.1\" 5\d\d", log) == [] and "Traceback" not in log


# --------------------------------------------- the screens as text, read again by a second implementation

ISO_TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}")
TIME_OK = re.compile(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \([A-Za-z][A-Za-z0-9+:-]*\)")
DIGITS = "0123456789"


def long_decimals(text: str) -> list[str]:
    """The numbers of four or more decimals in `text`, found by cutting it into runs of digits and full
    stops (not by a pattern, so it does not share the browser spec's regular expression): a run, minus the
    full stops that end it (a sentence's), is a decimal when it is two all-digit parts joined by one stop and
    the second has four or more digits. `1.2.3` has three parts and is a version; `0.61` is short."""
    found: list[str] = []
    run = ""
    for ch in text + " ":
        if ch in DIGITS or ch == ".":
            run += ch
            continue
        core = run.rstrip(".")
        parts = core.split(".")
        if (
            len(parts) == 2
            and all(p != "" and all(c in DIGITS for c in p) for p in parts)
            and len(parts[1]) >= 4
        ):
            found.append(core)
        run = ""
    return found


def format_problems(text: str) -> list[str]:
    """What a person must never read on a screen: a decimal of four or more places, an ISO time, a date
    that is not followed by `hh:mm:ss (zone)`."""
    out = [f"long decimal {m}" for m in long_decimals(text)]
    out += [f"ISO time {m}" for m in ISO_TIME.findall(text)]
    for m in re.finditer(r"\d{4}-\d{2}-\d{2}", text):
        if not TIME_OK.match(text, m.start()) and not ISO_TIME.match(text, m.start()):
            out.append(f"bare date at {m.start()}: {text[max(0, m.start() - 10) : m.start() + 30]!r}")
    return out


def test_the_format_check_of_this_module_can_fail() -> None:
    assert format_problems("0.612 and 2026-11-26 19:45:29 (JST) and <0.001 and 12 and sha256:ab") == []
    assert format_problems("0.6123456") == ["long decimal 0.6123456"]
    assert format_problems("at 2026-11-26T19:45:29Z.") == ["ISO time 2026-11-26T19:45"]
    assert len(format_problems("at 2026-11-26 19:45:29 and 2026-11-26")) == 2
    assert format_problems("at 2026-11-26 19:45:29 (JST)") == []
    # a decimal that ends a sentence, sits in brackets or before a comma is found; a version number is not one
    assert long_decimals("best 0.6123456.") == ["0.6123456"]
    assert long_decimals("(0.6123456)") == ["0.6123456"]
    assert long_decimals("0.6123456, then") == ["0.6123456"]
    assert long_decimals("end 0.6123456...") == ["0.6123456"]
    assert long_decimals("a 0.6123456.\nnext") == ["0.6123456"]
    for version in ("1.2.3", "1.2345.6", "v1.2.3.4", "see 3.12.9 and 1.2.", "0.61", "0.612.", "x 12"):
        assert long_decimals(version) == [], version


def test_every_screen_the_browser_rendered_shows_rounded_numbers_and_formatted_times(visit: Visit) -> None:
    assert visit.run.problems(SPECS) == []
    pages = [json.loads(t) for t in e2e.read_dumps(visit.run.out_dir).values()]
    assert {p["route"] for p in pages} == set(ROUTES)
    times = 0
    for page in pages:
        assert format_problems(page["text"]) == [], page["route"]
        assert e2e.FLOAT_CANARY not in page["text"] and "0.6123456" not in page["text"], page["route"]
        times += len(TIME_OK.findall(page["text"]))
        zones = set(re.findall(r"\d{2}:\d{2}:\d{2} \(([^)]+)\)", page["text"]))
        assert zones <= {"JST"}, (page["route"], zones)  # (the spec runs the browser in Asia/Tokyo)
    assert times >= 30, times
    by_route = {p["route"]: p for p in pages}
    # the planted long decimal is rounded on the screen; its exact value is in the element, not the text
    search = by_route["/search"]
    assert "0.612" in search["text"] and "0.6123456" not in search["text"]
    assert 'data-raw="0.6123456"' in search["html"] and "exact value: 0.6123456" in search["html"]


def test_the_project_selection_changes_what_the_screens_show_and_says_when_it_cannot(visit: Visit) -> None:
    assert visit.run.problems(SPECS) == []
    by_route = {p["route"]: p for p in (json.loads(t) for t in e2e.read_dumps(visit.run.out_dir).values())}
    anomaly, fraud = by_route["/models?project=anomaly_demo"], by_route["/models?project=fraud_demo"]
    assert anomaly["html"].count("data-integrity=") >= 3, "the fixture's candidates are anomaly's"
    assert fraud["html"].count("data-integrity=") == 0, "a Project with no candidate shows none"
    for digest in visit.project.candidates:  # (a digest is shortened in the text and whole in the element)
        assert digest in anomaly["html"] and digest not in fraud["html"]
    # a screen that is not about one Project says so, and does not look filtered
    overview = by_route["/?project=fraud_demo"]
    assert "not filtered by Project" in overview["text"]
    assert "Operating actor\noperator" in overview["text"]


# ------------------------------------------------------------------------------------ the audit of the write


def test_the_real_write_left_via_console_open_in_the_audit_and_nothing_else_changed(visit: Visit) -> None:
    assert visit.run.problems(SPECS) == []
    before, after = visit.before, visit.after
    # the audit chain verifies (ledger_of asserted it) and only the Stop and the Resume were added to it
    assert after.audit[: len(before.audit)] == before.audit
    added = after.rows[len(before.audit) :]
    # `stop` is fail-open: it writes its outcome row only; `resume` writes its intent first, then its outcome
    assert [(e.kind, e.outcome, e.actor_id, e.detail.get("operation")) for e in added] == [
        (act.AUDIT_KIND, "allow", "operator", "stop"),
        (act.INTENT_KIND, "recorded", "operator", "resume"),
        (act.AUDIT_KIND, "allow", "operator", "resume"),
    ], [(e.kind, e.outcome, e.actor_id, e.detail.get("operation")) for e in added]
    for entry in added:
        assert entry.actor_role == "model_operator"
        assert entry.detail["via"] == "console_open"
        assert "token" not in json.dumps(entry.detail).lower()
    # the kill switch ended where it began; the Stop dealt with the one running job (the fixture's, whose
    # process is not there) and nothing else: the other jobs, permits, revocations and decisions are untouched
    assert after.state[0] == before.state[0] and ("stop", "0", "operator") in after.state[0]
    assert [state for _, state in before.state[1]].count("running") == 1
    assert after.state[1] == [
        (job, "lost" if state == "running" else state) for job, state in before.state[1]
    ]
    assert after.state[2:] == before.state[2:]
    assert visit.console.proc is not None and visit.console.proc.poll() is None, "the console process ended"


# ------------------------------- the checks catch the fault on the real console, and pass without it


def run_one(visit: Visit, tmp: Path, title: str, label: str) -> e2e.PlaywrightRun:
    """One test of `m9.spec.ts` (selected by its title) against the console of `visit`."""
    return e2e.run_playwright(
        CONSOLE,
        base_url=visit.console.base_url,
        tokens=visit.project.tokens,
        out_dir=tmp / label,
        specs=("m9.spec.ts", "--grep", re.escape(title)),
        timeout_s=300,
        secrets=visit.project.secrets(),
    )


def assert_caught(run: e2e.PlaywrightRun, title: str, *needles: str) -> None:
    assert run.returncode != 0, run.output[-2000:]
    failed = [r.title for r in run.results if r.status != "expected"]
    assert len(failed) == 1 and failed[0].startswith(title), (failed, run.output[-1500:])
    for needle in needles:
        assert needle in run.output, (needle, run.output[-2500:])


def test_a_black_stylesheet_fails_the_light_theme_point_and_the_restored_bundle_passes(
    visit: Visit, tmp_path: Path
) -> None:
    assert visit.run.problems(SPECS) == []
    title = "(6) the page and its panels are light"
    css = sorted((visit.project.root / "console" / "dist" / "assets").glob("*.css"))
    assert css, "the bundle has a stylesheet"
    original = {f: f.read_bytes() for f in css}
    try:
        for f in css:
            f.write_bytes(
                original[f] + b"\nhtml,body,main,nav,table,.chart{background-color:#000 !important}\n"
            )
        broken = run_one(visit, tmp_path, title, "dark")
        assert_caught(broken, title, "black background")
    finally:
        for f, data in original.items():
            f.write_bytes(data)
    restored = run_one(visit, tmp_path, title, "restored")
    assert restored.problems(("m9.spec.ts",)) == [] and len(restored.results) == 1


def test_an_inline_script_in_the_page_fails_the_point_that_watches_the_browser_and_the_restored_bundle_passes(
    visit: Visit, tmp_path: Path
) -> None:
    assert visit.run.problems(SPECS) == []
    title = "(8) Getting Started is the first item of the navigation"
    index = visit.project.root / "console" / "dist" / "index.html"
    original = index.read_bytes()
    assert b"</body>" in original
    try:
        index.write_bytes(original.replace(b"</body>", b'<script>console.error("injected")</script></body>'))
        broken = run_one(visit, tmp_path, title, "inline")
        # the console's CSP refuses the inline script and the browser says so: the spec reports it
        assert_caught(broken, title, "CSP violations")
    finally:
        index.write_bytes(original)
    restored = run_one(visit, tmp_path, title, "restored")
    assert restored.problems(("m9.spec.ts",)) == [] and len(restored.results) == 1
