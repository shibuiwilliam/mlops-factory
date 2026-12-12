"""Y04-S2 and Y04-S3: what the console views may contain, and how they behave when the API fails.

S2 (escaping; no raw-data component): a static scan of `console/src` (comments removed) refuses every way
a string from the API could become markup, a link target, a style or a handler, and every element that
could show a raw message, an image or a label; the scan is itself tested on bad snippets so that it
cannot pass vacuously. Behaviour is checked by running the Vitest tests and asserting that the named
tests ran and passed: hostile strings (`<img onerror>`, `javascript:`, attribute breakouts, `<script>`)
sent by a scripted API are rendered as text on every view.
S3 (paging and failures): the Vitest tests for pagination (never above 100, an address asking for more is
not sent, the console's 422 is shown), for 401, 403, 408, 422, 503 and "no answer" on every kind of view,
for a stale answer after a failed refresh and for polling that pauses in a hidden tab, are asserted by
name to have run and passed.
Also: every route has a page test file, every API `Measure` field of the generated types is rendered
through `MeasureValue` (and the state and value of a measure are read only by the helpers that guard
them).

These tests need Node and `console/node_modules` (`make console-setup`). Without them they FAIL with that
message; they never skip.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from filelock import FileLock

from mlops_factory.console.webcheck import offline_env

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
SRC = CONSOLE / "src"
GENERATED = SRC / "api" / "generated"
# test support: never part of the bundle (nothing in the application imports them)
SUPPORT = {"testing.tsx", "testFixtures.ts", "setup.ts"}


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


# ----------------------------------------------------------------------------- the static scan


def is_test_file(path: Path) -> bool:
    return ".test." in path.name or path.name in SUPPORT


def app_files() -> list[Path]:
    """The source files that end up in the bundle."""
    files = [
        p
        for p in sorted(SRC.rglob("*"))
        if p.suffix in {".ts", ".tsx"} and GENERATED not in p.parents and not is_test_file(p)
    ]
    return files


def support_and_test_files() -> list[Path]:
    return [p for p in sorted(SRC.rglob("*")) if p.suffix in {".ts", ".tsx"} and is_test_file(p)]


def strip_comments(text: str) -> str:
    """Remove block comments and line comments (a `//` after `:` is a URL and stays)."""
    text = re.sub(r"/\*[\s\S]*?\*/", "", text)
    return re.sub(r"(?m)(?<![:\w])//[^\n]*", "", text)


# (name, pattern): any hit in an application file is a failure
FORBIDDEN: list[tuple[str, str]] = [
    ("innerHTML", r"\binnerHTML\b"),
    ("outerHTML", r"\bouterHTML\b"),
    ("insertAdjacentHTML", r"\binsertAdjacentHTML\b"),
    ("dangerouslySetInnerHTML", r"\bdangerouslySetInnerHTML\b"),
    ("srcDoc", r"\bsrcDoc\b"),
    ("document.write", r"\bdocument\s*\.\s*write(?:ln)?\b"),
    ("eval", r"(?<![\w$.])eval\s*\("),
    ("new Function", r"\bnew\s+Function\b"),
    ("Function constructor call", r"(?<![\w$.])Function\s*\("),
    ("string timer", r"\bset(?:Timeout|Interval)\s*\(\s*[\"'`]"),
    ("storage", r"\b(?:localStorage|sessionStorage|indexedDB)\b"),
    ("document.cookie", r"\bdocument\s*\.\s*cookie\b"),
    ("window.name", r"\b(?:window|self|globalThis|top|parent)\s*\.\s*name\b"),
    ("href attribute", r"\bhref\s*="),
    ("src attribute", r"(?<![\w-])src\s*="),
    ("style attribute", r"(?<![\w-])style\s*="),
    ("target attribute", r"\btarget\s*=\s*[\"{]"),
    ("anchor element", r"<a[\s>]"),
    ("javascript: URL", r"javascript\s*:"),
    ("data: URL", r"[\"'`]data:"),
    ("window.open", r"\bwindow\s*\.\s*open\b"),
    ("location assignment", r"\blocation\s*\.\s*(?:href|assign|replace)\b"),
    ("setAttribute", r"\.\s*setAttribute\s*\("),
    ("createElement", r"\bcreateElement\s*\("),
    ("XMLHttpRequest", r"\bXMLHttpRequest\b"),
    ("WebSocket", r"\bWebSocket\b"),
    ("EventSource", r"\bEventSource\b"),
    ("sendBeacon", r"\bsendBeacon\b"),
    ("postMessage", r"\bpostMessage\b"),
    ("dynamic import", r"\bimport\s*\("),
    ("service worker", r"\bserviceWorker\b"),
    # elements that could show a raw message, an image or a label
    (
        "media or embedding element",
        r"<(?:img|picture|source|canvas|video|audio|svg|iframe|object|embed|textarea|script|link|style|base)\b",
    ),
    (
        "raw-data identifier",
        r"(?i)(?:sms|\brawtext\b|\brawbody\b|\braw_text\b|ground_?truth|customer_?history|\bpixels?\b|image_?data|"
        r"image_?url|\by_?true\b|eval_?labels?)",
    ),
]


# Y16 (ADR-0073 decision 3): the charts are hand-written inline SVG, drawn in ONE file. `<svg` stays forbidden
# in every other file; the other "media or embedding element" names stay forbidden here too.
SVG_FILES = {"charts/ChartFrame.tsx"}


# Y19 (ADR-0073 decision 8): the one file that may use `localStorage`, for the constant "1" of a closed
# first-visit banner (no token, no API value). `sessionStorage` and `indexedDB` stay forbidden there too.
STORAGE_FILES = {"gettingStarted/firstVisit.ts"}
# Y41 (ADR-0085): the one component that writes an anchor, for a loopback tool link (components/ExternalLink.tsx)
EXTERNAL_LINK_FILES = {"components/ExternalLink.tsx"}


def _pattern_for(why: str, pattern: str, name: str) -> str:
    if why == "media or embedding element" and name in SVG_FILES:
        return pattern.replace("|svg|", "|")
    if why == "storage" and name in STORAGE_FILES:
        return r"\b(?:sessionStorage|indexedDB)\b"
    if why in {"href attribute", "target attribute", "anchor element"} and name in EXTERNAL_LINK_FILES:
        return r"(?!)"
    return pattern


def scan_text(text: str, name: str) -> list[str]:
    clean = strip_comments(text)
    problems = [
        f"{name}: {why}" for why, pattern in FORBIDDEN if re.search(_pattern_for(why, pattern, name), clean)
    ]
    # `style=`/`href=` are blocked outright; a class name may interpolate only the typed `state` of a measure
    for match in re.finditer(r"className=\{`([^`]*)`\}", clean):
        for expr in re.findall(r"\$\{([^}]*)\}", match.group(1)):
            if expr.strip() != "state" and "state ===" not in expr:
                problems.append(f"{name}: className built from {expr.strip()!r}")
    if re.search(r"className=\{[^`}]*\+", clean):
        problems.append(f"{name}: className built by concatenation")
    return problems


def test_the_application_sources_use_no_unsafe_pattern() -> None:
    files = app_files()
    names = {p.relative_to(SRC).as_posix() for p in files}
    for expected in (
        "components/MeasureValue.tsx",
        "components/Pager.tsx",
        "components/DigestText.tsx",
        "components/ErrorPanel.tsx",
        "components/KillSwitchBanner.tsx",
        "components/StateBadge.tsx",
        "components/UnreadablePanel.tsx",
        "views/Overview.tsx",
        "views/Ledger.tsx",
        "api/client.ts",
    ):
        assert expected in names, f"the scan does not cover {expected}"
    problems: list[str] = []
    for path in files:
        problems += scan_text(path.read_text(encoding="utf-8"), path.relative_to(SRC).as_posix())
    # there is no form at all (the login form went with the login: ADR-0073); the only `fetch(` is the
    # typed client's
    forms = [p.name for p in files if re.search(r"<form\b", strip_comments(p.read_text(encoding="utf-8")))]
    assert forms == [], forms
    fetchers = [
        p.relative_to(SRC).as_posix()
        for p in files
        if re.search(r"(?<![\w.])fetch\s*\(", strip_comments(p.read_text(encoding="utf-8")))
    ]
    assert fetchers == ["api/client.ts"], fetchers
    assert problems == [], "\n".join(problems)


@pytest.mark.parametrize(
    "snippet",
    [
        "el.innerHTML = value;",
        "<div dangerouslySetInnerHTML={{ __html: v }} />",
        "eval(code)",
        "const f = new Function('return 1');",
        "document.write(v)",
        "localStorage.setItem('t', token)",
        "window['sessionStorage']",  # caught by the storage word
        "<a href={row.link}>x</a>",
        "<img src={row.image} />",
        "<div style={{ color: v }} />",
        "go('javascript:alert(1)')",
        "window.open(url)",
        "location.href = url",
        "node.setAttribute('onclick', v)",
        "document.createElement('script')",
        "new WebSocket(url)",
        "navigator.sendBeacon(url, d)",
        "<video src={v}/>",
        "<canvas />",
        "const smsText = row.text;",
        "const rawText = x;",
        "const groundTruth = y;",
        "<textarea>{message}</textarea>",
        "<iframe title='x' />",
        "setTimeout('alert(1)', 5)",
        "document.cookie = 'a=b'",
        "<div className={`badge-${row.kind}`} />",
        "<div className={'a ' + row.kind} />",
        "import('https://x.example/a.js')",
        "<svg><text>x</text></svg>",
    ],
)
def test_the_scan_catches_what_it_claims_to_catch(snippet: str) -> None:
    assert scan_text(snippet, "snippet"), f"the scan misses: {snippet}"


@pytest.mark.parametrize(
    "snippet",
    [
        "// innerHTML in a comment is fine",
        "/* dangerouslySetInnerHTML is named here only to be refused */ const a = 1;",
        "<span className={`badge badge-${state}`}>{label}</span>",
        "<p>{measure.note}</p>",
        "<code title={digest}>{shown}</code>",
        "const url = 'http://localhost';",
        "<button type='button' onClick={go}>Next</button>",
        "navigate(`/models/${digest}`)",
    ],
)
def test_the_scan_does_not_flag_safe_code(snippet: str) -> None:
    assert scan_text(snippet, "snippet") == [], snippet


def test_a_class_name_may_interpolate_only_the_typed_state() -> None:
    assert scan_text("<b className={`x-${state}`} />", "s") == []
    assert scan_text("<b className={`x-${row.kind}`} />", "s") != []


def test_test_files_name_the_hostile_strings_the_scan_forbids() -> None:
    """The XSS tests really contain the strings (a scan of the sources would hide a test that lost them)."""
    text = "\n".join(p.read_text(encoding="utf-8") for p in support_and_test_files())
    for hostile in ("<img src=x onerror=", "<script>", "javascript:", "onmouseover=", "<svg onload="):
        assert hostile in text, hostile


# ----------------------------------------------------------------------------- routes and measures


def view_routes() -> list[tuple[str, str]]:
    text = strip_comments((SRC / "routes.tsx").read_text(encoding="utf-8"))
    routes = re.findall(r"\{\s*path:\s*\"([^\"]+)\"\s*,\s*View:\s*(\w+)\s*\}", text)
    assert routes, "no route found in routes.tsx"
    return routes


def nav_entries() -> list[tuple[str, str | None]]:
    text = strip_comments((SRC / "nav.ts").read_text(encoding="utf-8"))
    return [
        (path, None if task == "null" else task.strip('"'))
        for path, task in re.findall(r"path:\s*\"([^\"]+)\".*?task:\s*(null|\"[^\"]+\")", text)
    ]


def test_every_route_has_a_page_with_a_test_file_that_renders_it() -> None:
    routes = view_routes()
    assert {v for _p, v in routes} >= {
        "Overview",
        "Cases",
        "Candidates",
        "CandidateDetail",
        "Releases",
        "Inference",
        "Monitoring",
        "Ledger",
    }
    for path, view in routes:
        page = SRC / "views" / f"{view}.tsx"
        test = SRC / "views" / f"{view}.test.tsx"
        assert page.is_file(), f"{view} has no page file"
        assert test.is_file(), f"route {path}: {view} has no test file"
        body = test.read_text(encoding="utf-8")
        base = path.split(":", 1)[0].rstrip("/") or "/"
        assert f'"{base}"' in body or f"`{base}/" in body or f'"{base}/' in body, (
            f"{test.name} never renders {path}"
        )
        assert re.search(r"\b503\b", body), f"{test.name} has no 503 case"
        assert re.search(r"not measured|not_measured|unreadable|Unreadable", body), (
            f"{test.name} has no unmeasured or unreadable case"
        )


def test_every_navigation_entry_is_a_page_or_says_which_task_builds_it() -> None:
    routed = {p for p, _v in view_routes()}
    entries = nav_entries()
    assert len(entries) >= 10
    for path, task in entries:
        if task is None:
            assert path in routed, f"{path} is in the navigation with no task and no route"
        else:
            assert task == "Y05", f"{path} waits for {task}"
            assert path not in routed, f"{path} has a view but still names task {task}"


def measure_fields() -> dict[str, set[str]]:
    """Schema name -> the names of its fields that are a `Measure` or a list of them (generated types)."""
    text = (GENERATED / "schema.d.ts").read_text(encoding="utf-8")
    out: dict[str, set[str]] = {}
    for block in re.finditer(r"\n {8}readonly (\w+): \{\n(.*?)\n {8}\};", text, re.DOTALL):
        name, body = block.groups()
        fields = set(
            re.findall(
                r"\n {12}readonly (\w+)\??: (?:readonly )?components\[\"schemas\"\]\[\"Measure\"\](?:\[\])?;",
                "\n" + body,
            )
        )
        if fields:
            out[name] = fields
    return out


def test_every_measure_field_of_the_api_is_rendered_through_measure_value() -> None:
    fields = measure_fields()
    assert {"Row", "Paged"} & set(fields) or "OverviewResponse" in fields
    for expected in (
        "OverviewResponse",
        "CandidateItem",
        "KillSwitchResponse",
        "CaseItem",
        "Row",
        "JobsResponse",
    ):
        assert expected in fields, f"the generated types lost {expected}"
    names = {f for group in fields.values() for f in group}
    # the fields the views are known to show must be among those the types call a Measure
    assert {"kill_switch", "total", "refused", "current_candidate", "registry_version", "values"} <= names
    sources = {p: strip_comments(p.read_text(encoding="utf-8")) for p in app_files()}
    # a Measure is passed on only through these props, and the components behind them render it with
    # `MeasureValue`
    carriers = {
        "components/MeasureValue.tsx": ("MeasureValue",),
        "components/Pager.tsx": ("MeasureValue",),
        "components/UnreadablePanel.tsx": ("MeasureValue",),
        "components/RowsTable.tsx": ("MeasureValue",),
    }
    for rel, needed in carriers.items():
        text = sources[SRC / rel]
        assert all(f"<{n}" in text for n in needed), f"{rel} does not render a Measure with MeasureValue"
    prop = r"(?:measure|measures|total|reason|refused|scanned|rows|item)"
    unrendered = []
    for field in sorted(names):
        pattern = re.compile(rf"\b{prop}=\{{[^}}]*\.{re.escape(field)}\b")
        # `values` of a row are rendered inside RowsTable; the others by a view that names the field
        if field == "values":
            assert re.search(r"row\.values", sources[SRC / "components/RowsTable.tsx"])
            continue
        if not any(pattern.search(text) for text in sources.values()):
            unrendered.append(field)
    assert unrendered == [], f"Measure fields never passed to MeasureValue or a Measure prop: {unrendered}"


def test_the_state_and_value_of_a_measure_are_read_only_by_the_guarding_helpers() -> None:
    value_ok = {"components/measure.ts", "api/validate.ts", "api/client.ts"}
    state_ok = value_ok | {
        "components/MeasureValue.tsx",
        "components/RowsTable.tsx",
        "api/queries.ts",
        "api/polling.tsx",  # the state of a TanStack query, not of a Measure
        "queryClient.ts",
        "components/ViewBoundary.tsx",  # React's own component state, not of a Measure
        "charts/adapters.ts",  # reads `measure.state` once (stateOf); the value via measuredNumber (Y16)
    }
    bad: list[str] = []
    for path in app_files():
        rel = path.relative_to(SRC).as_posix()
        if rel.startswith("i18n/messages/"):
            continue  # the catalogs are text (ADR-0074), not code
        text = re.sub(
            r'"[^"\n]*"', '""', strip_comments(path.read_text(encoding="utf-8"))
        )  # a message KEY is not a read
        if rel not in value_ok and re.search(r"(?<!target)\.value\b", text):
            bad.append(f"{rel}: reads .value")
        if rel not in state_ok and re.search(r"\.state\b", text):
            bad.append(f"{rel}: reads .state")
    assert bad == [], "\n".join(bad)


def test_measure_value_is_the_only_place_that_spells_the_states() -> None:
    """The words shown for the three states come from one table (so none can be dropped in one view)."""
    text = strip_comments((SRC / "components" / "measure.ts").read_text(encoding="utf-8"))
    # the TABLE of the states is measure.ts (a catalog key per state); the catalogs say the words (ADR-0074)
    assert re.search(r"measured:\s*\"components\.state\.measured\"", text)
    assert re.search(r"not_measured:\s*\"components\.state\.not_measured\"", text)
    assert re.search(r"refused:\s*\"components\.state\.refused\"", text)
    messages = CONSOLE / "src" / "i18n" / "messages"
    for lang, words in {
        "en": ("measured", "not measured", "refused"),
        "ja": ("測定済み", "未測定", "拒否"),
    }.items():
        catalog = (messages / lang / "components.ts").read_text(encoding="utf-8")
        for key, word in zip(("measured", "not_measured", "refused"), words, strict=True):
            assert re.search(rf"\"components\.state\.{key}\":\s*\"{word}\"", catalog), (lang, key)
    for path in app_files():
        rel = path.relative_to(SRC).as_posix()
        if rel in {"components/measure.ts", "api/validate.ts", "api/client.ts"} or rel.endswith(
            "StateBadge.tsx"
        ):
            continue
        if rel.startswith("i18n/messages/"):
            continue  # the catalogs hold the words (ADR-0074); the TABLE of the states stays in measure.ts
        assert not re.search(r"[\"']not measured[\"']", strip_comments(path.read_text(encoding="utf-8"))), rel


# ----------------------------------------------------------------------------- behaviour: run Vitest


def run_vitest(out: Path) -> list[dict[str, Any]]:
    """Run every Vitest test of the console once and return them as (file, name, status)."""
    env = offline_env(os.environ, sys.executable)
    env.pop("Y04_LIVE_FIXTURES", None)  # the recorded real answers belong to the integration test
    run = subprocess.run(
        ["npx", "--no-install", "vitest", "run", "--reporter=json", f"--outputFile={out}"],
        cwd=CONSOLE,
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert out.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-800:]}"
    report = json.loads(out.read_text(encoding="utf-8"))
    tests = [
        {
            "file": Path(suite["name"]).relative_to(SRC).as_posix(),
            "name": t["fullName"],
            "status": t["status"],
        }
        for suite in report["testResults"]
        for t in suite["assertionResults"]
    ]
    assert tests, f"vitest ran no test (exit {run.returncode})"
    assert report["numFailedTests"] == 0, [t for t in tests if t["status"] == "failed"][:5]
    assert run.returncode == 0, run.stderr[-800:]
    return tests


@pytest.fixture(scope="module")
def vitest(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, Any]]:
    """Every Vitest test of the console, run once, as (file, fullName, status).

    "Once" means once per pytest session, not once per xdist worker: the console's polling and view tests
    use real timers (20 ms intervals, `findBy*` waits of 1 s), and N workers each starting their own Vitest
    (itself multi-threaded) next to the Python tests made them fail under load (2026-11-22, `make check`:
    api/polling.test.tsx and views/Overview.test.tsx timed out, which errored every test using this
    fixture). The first worker to hold the lock runs Vitest and stores the passing result; the others read
    it. A failing run is not stored, so the next worker runs it again and reports its own failure.
    """
    require_toolchain()
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base  # the xdist root is shared
    cache = shared / "y04-vitest-result.json"
    with FileLock(str(shared / "y04-vitest.lock"), timeout=1500):
        if not cache.is_file():
            tests = run_vitest(tmp_path_factory.mktemp("y04-vitest") / "report.json")
            cache.write_text(json.dumps(tests), encoding="utf-8")
    loaded = json.loads(cache.read_text(encoding="utf-8"))
    assert isinstance(loaded, list)
    return loaded


def passed(tests: list[dict[str, Any]], file: str, title: str, *, at_least: int = 1) -> list[dict[str, Any]]:
    hits = [t for t in tests if t["file"] == file and title in t["name"]]
    assert len(hits) >= at_least, f"{file}: expected {at_least}+ test(s) named {title!r}, found {len(hits)}"
    bad = [t for t in hits if t["status"] != "passed"]
    assert bad == [], f"{file}: {title!r} did not pass: {bad}"
    return hits


def test_vitest_runs_every_view_test_and_none_is_skipped_except_the_recorded_answers(
    vitest: list[dict[str, Any]],
) -> None:
    files = {t["file"] for t in vitest}
    for _path, view in view_routes():
        assert f"views/{view}.test.tsx" in files, f"{view}'s tests did not run"
    skipped = [t for t in vitest if t["status"] != "passed"]
    # `live.test.tsx` (Y04), `openReadLive.test.tsx` (Y09), `operationsLive.test.tsx` (Y22) and
    # `projectSelectorLive.test.tsx` (Y15) and `i18n/selectLive.test.tsx` (Y24) run only on the real backend's
    # answers (their integration tests);
    # nothing else may skip
    assert {t["file"] for t in skipped} <= {
        "live.test.tsx",
        "openReadLive.test.tsx",
        "operationsLive.test.tsx",
        "projectSelectorLive.test.tsx",
        "i18n/selectLive.test.tsx",
        "quickLive.test.tsx",  # Y31: runs on the real quick run's answers (its integration test)
        "trackingLive.test.tsx",  # Y32: runs on the real MLflow store's answers (its integration test)
        "evaluationsLive.test.tsx",  # Y33: runs on the real reports and dev metrics (its integration test)
        # V05: runs on a real quick run of a new family (test_v05_quick_descriptors, where a skip fails)
        "quickFamilyLive.test.tsx",
    }, skipped[:5]


def test_y04_s2_hostile_strings_are_rendered_as_text_on_every_view(vitest: list[dict[str, Any]]) -> None:
    hits = passed(
        vitest, "xss.test.tsx", "markup, script, javascript: and attribute breakouts stay text", at_least=8
    )
    assert len(hits) == 18, (
        "one test per view (overview, cases, models, candidate, release, inference, ..., quick, quick run,"
        " tracking, MLflow experiment, MLflow run, evaluations, evaluation report, experiment loop, data,"
        " activity)"
    )
    passed(vitest, "xss.test.tsx", "the kill switch banner shows a hostile actor name as text")
    passed(vitest, "xss.test.tsx", "the failure to read who operations run as shows a hostile reason as text")
    passed(vitest, "xss.test.tsx", "each hostile literal appears as text where it was put")
    passed(vitest, "components/MeasureValue.test.tsx", "a string value is text")
    passed(vitest, "components/RowsTable.test.tsx", "dimension names and values are text")
    passed(vitest, "components/ErrorPanel.test.tsx", "reasons are text")
    passed(vitest, "components/DigestText.test.tsx", "is not a digest: it is plain text", at_least=5)
    passed(vitest, "views/CandidateDetail.test.tsx", "markup in the address is not echoed")


def test_y04_s2_no_unmeasured_value_is_shown_as_empty_or_zero(vitest: list[dict[str, Any]]) -> None:
    passed(vitest, "components/MeasureValue.test.tsx", "not measured: says 'not measured' and the reason")
    passed(vitest, "components/MeasureValue.test.tsx", "not measured (", at_least=8)
    passed(vitest, "components/MeasureValue.test.tsx", "refused (", at_least=2)
    passed(vitest, "components/MeasureValue.test.tsx", "no state ever renders an empty cell")
    passed(vitest, "components/MeasureValue.test.tsx", "measured zero is shown as 0")
    passed(vitest, "api/validate.test.ts", "refuses an unmeasured value that carries a number")
    passed(vitest, "api/validate.test.ts", "refuses a measured value without a value")
    passed(vitest, "views/Overview.test.tsx", "not measured with its reason, not as 0")
    passed(vitest, "views/Inference.test.tsx", "shows counts, latency and error aggregates")
    passed(vitest, "views/Monitoring.test.tsx", "not measured with its reason, not 0")
    passed(vitest, "views/Cases.test.tsx", "says not measured with the reason")
    passed(vitest, "views/Candidates.test.tsx", "says not measured with the reason")


def test_y04_s2_a_null_list_is_unreadable_and_refused_and_truncated_are_shown(
    vitest: list[dict[str, Any]],
) -> None:
    passed(vitest, "views/Overview.test.tsx", "null running list is an unreadable panel")
    passed(vitest, "views/Releases.test.tsx", "null permits")
    passed(vitest, "views/Releases.test.tsx", "active operations: an unreadable list")
    passed(vitest, "views/Ledger.test.tsx", "null jobs is an unreadable panel")
    passed(vitest, "components/UnreadablePanel.test.tsx", "says the list is unreadable")
    passed(vitest, "views/Releases.test.tsx", "refused rows are counted")
    passed(vitest, "views/Ledger.test.tsx", "refused job rows are counted")
    passed(vitest, "components/RowsTable.test.tsx", "marks a row with a refused value")
    passed(vitest, "views/Candidates.test.tsx", "shows the truncation notice")
    passed(vitest, "views/Cases.test.tsx", "shows the truncation notice")
    passed(vitest, "views/Candidates.test.tsx", "refused, with refused values")


def test_y04_s3_lists_are_paged_and_never_ask_for_more_than_100(vitest: list[dict[str, Any]]) -> None:
    passed(vitest, "components/Pager.test.tsx", "never offers a page size above 100")
    passed(vitest, "components/Pager.test.tsx", "is not sent: the first page is used", at_least=8)
    passed(vitest, "components/Pager.test.tsx", "limit=100 is the largest accepted page size")
    passed(vitest, "components/Pager.test.tsx", "walks forward and back")
    passed(vitest, "api/clientRead.test.ts", "refuse limit", at_least=6)
    passed(vitest, "views/Candidates.test.tsx", "pages through the list with limit and offset")
    passed(vitest, "views/Candidates.test.tsx", "limit=500 is not sent")
    passed(vitest, "views/Ledger.test.tsx", "a large list is paged")
    passed(vitest, "views/Ledger.test.tsx", "limit=500 in the address is not sent")
    passed(vitest, "views/Releases.test.tsx", "each list pages on its own")
    passed(vitest, "views/Candidates.test.tsx", "a 422 from the console is shown")
    passed(vitest, "views/Ledger.test.tsx", "a 422 from the console is shown")


def test_y04_s3_failures_are_explicit_for_every_status_and_never_a_stale_success(
    vitest: list[dict[str, Any]],
) -> None:
    for status in ("403", "408", "422", "503", "500"):
        passed(vitest, "components/ErrorPanel.test.tsx", f"HTTP {status} is shown as")
    passed(vitest, "components/ErrorPanel.test.tsx", "no answer at all is shown as unreachable")
    passed(vitest, "components/ErrorPanel.test.tsx", "never offers a sign-in")
    passed(vitest, "views/Candidates.test.tsx", "is named", at_least=4)
    passed(vitest, "views/Inference.test.tsx", "is named", at_least=5)
    passed(vitest, "views/Overview.test.tsx", "names the failure when the overview cannot be read")
    passed(
        vitest,
        "views/Ledger.test.tsx",
        "a 401 while polling is shown as an answer the screen does not understand",
    )
    passed(vitest, "views/Releases.test.tsx", "a failed refresh marks the shown permits STALE")
    passed(vitest, "views/Monitoring.test.tsx", "each section fails on its own")
    passed(vitest, "components/FreshnessBar.test.tsx", "marks the answer STALE")
    passed(vitest, "api/clientRead.test.ts", "map the console's refusals to named kinds")
    passed(vitest, "api/clientRead.test.ts", "an answer that does not match the schema is 'unexpected'")


def test_y04_kill_switch_banner_is_on_every_page_and_live(vitest: list[dict[str, Any]]) -> None:
    passed(vitest, "routes.test.tsx", "shows the kill switch banner, read live", at_least=10)
    passed(vitest, "routes.test.tsx", "the banner changes on every page when the switch is set")
    passed(vitest, "components/KillSwitchBanner.test.tsx", "shows a change made while the page is open")
    passed(
        vitest,
        "components/KillSwitchBanner.test.tsx",
        "after a failed refresh the last state is marked STALE",
    )
    passed(vitest, "components/KillSwitchBanner.test.tsx", "not measured: says UNKNOWN")
    passed(vitest, "components/KillSwitchBanner.test.tsx", "with no earlier answer: UNKNOWN", at_least=4)


def test_y04_polling_uses_the_query_interval_and_pauses_in_a_hidden_tab(
    vitest: list[dict[str, Any]],
) -> None:
    passed(vitest, "api/polling.test.tsx", "are 5 s by default and 2 s for the kill switch")
    passed(vitest, "api/polling.test.tsx", "are what the queries really use")
    passed(vitest, "api/polling.test.tsx", "makes no request while the tab is hidden")
    passed(vitest, "components/KillSwitchBanner.test.tsx", "does not poll while the tab is hidden")
    passed(vitest, "api/polling.test.tsx", "sends no conditional header")
    # the backend sends no ETag, so none is used: the source says so and sends no If-None-Match
    client = strip_comments((SRC / "api" / "client.ts").read_text(encoding="utf-8"))
    assert not re.search(r"(?i)if-none-match|etag", client)
    polling = (SRC / "api" / "polling.tsx").read_text(encoding="utf-8")
    assert "refetchIntervalInBackground: false" in polling
    assert re.search(r"DEFAULT_POLL_MS\s*=\s*5_000", polling) and re.search(
        r"KILL_SWITCH_POLL_MS\s*=\s*2_000", polling
    )


# ----------------------------------------------------------------------------- review follow-ups


def test_y04_followup_there_is_no_session_whose_answers_could_be_shown_to_the_next(
    vitest: list[dict[str, Any]],
) -> None:
    """The console has no login (ADR-0073), so there is no actor whose rows a session change could leak. What
    replaced that follow-up: no failure empties or switches the cache, and a 401 is not a sign-in prompt."""
    passed(
        vitest,
        "views/Ledger.test.tsx",
        "a 401 while polling is shown as an answer the screen does not understand",
    )
    passed(
        vitest,
        "routes.test.tsx",
        "shows the screen and the kill switch when who operations run as cannot be read",
        at_least=2,
    )
    text = strip_comments((SRC / "queryClient.ts").read_text(encoding="utf-8"))
    assert "removeQueries" not in text and "cancelQueries" not in text and "unauthenticated" not in text
    assert not (SRC / "session.test.tsx").exists() and not (SRC / "views" / "LoginView.tsx").exists()


def test_y04_followup_the_kill_switch_banner_never_claims_a_state_it_cannot_vouch_for(
    vitest: list[dict[str, Any]],
) -> None:
    passed(vitest, "components/KillSwitchBanner.test.tsx", "a refresh that hangs makes the HEADLINE stale")
    passed(vitest, "components/KillSwitchBanner.test.tsx", "just after a hidden tab becomes visible")
    passed(
        vitest,
        "components/KillSwitchBanner.test.tsx",
        "after a failed refresh the last state is marked STALE",
    )
    passed(vitest, "components/KillSwitchBanner.test.tsx", "a set switch is shown prominently")
    passed(
        vitest, "components/KillSwitchBanner.test.tsx", "is not marked stale while the answers keep coming"
    )
    passed(vitest, "components/KillSwitchBanner.test.tsx", "a SET switch is shown as SET when another field")
    passed(vitest, "components/KillSwitchBanner.test.tsx", "a clear switch is shown as clear with a visible")
    passed(vitest, "App.test.tsx", "is shown, read on its own, whatever GET /api/me says")
    passed(vitest, "App.test.tsx", "says unknown when the kill switch call itself fails")


def test_y04_followup_blank_strings_never_render_as_empty_cells(vitest: list[dict[str, Any]]) -> None:
    passed(vitest, "blank.test.tsx", "isMeasure refuses a measured string value", at_least=7)
    passed(vitest, "blank.test.tsx", "shows 'unexpected answer', not a blank cell", at_least=7)
    passed(vitest, "blank.test.tsx", "is rendered as 'not provided', never as an empty <dd>", at_least=7)


def test_y04_followup_polling_backs_off_and_only_the_banner_is_a_live_region(
    vitest: list[dict[str, Any]],
) -> None:
    passed(vitest, "api/polling.test.tsx", "default reads go 5 s, 10 s, 30 s")
    passed(vitest, "api/polling.test.tsx", "the kill switch goes 2 s, 4 s, 5 s")
    passed(vitest, "api/polling.test.tsx", "really slows down on failures and speeds up again")
    live = [
        p.relative_to(SRC).as_posix()
        for p in app_files()
        if re.search(r"aria-live", strip_comments(p.read_text(encoding="utf-8")))
    ]
    assert live == ["components/KillSwitchBanner.tsx"], live
