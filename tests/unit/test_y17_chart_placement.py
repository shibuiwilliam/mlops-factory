"""Y17-S1 / Y17-S3 (and the fixture side of S2): the charts and diagrams placed on the console's screens.

S1: every screen of the placement table (`console/src/charts/placement.ts`, the inventory made before any chart was placed)
has the chart(s) assigned to it, rendered from fixtures, and each one switches to the SAME numbers as a table. S2 (fixtures):
a chart's values are the API answer's AND the values of the table of the same screen (the chart consumes the same parsed
answer: no second aggregation), a value that was not measured is a gap (never a 0, a bar or a point), and a dev value picked
by a search is marked optimistic. S3: a screen where the API holds no series says so and draws nothing: no trend from one
point, no dev metric nobody recorded, no route weight or A/B split that the route document lacks.

How it is checked:
* the Vitest files `console/src/charts/placed/*.test.tsx` are run (offline) and asserted BY NAME;
* the SOURCE is scanned: the placement table and the views say the same thing (every listed chart is rendered by its view,
  every view that draws a chart is listed, every screen without a chart is named with the reason), the placed components read
  no value or state of a measure (only the adapters do), compute no sum or average, never default a missing value to 0, and
  draw no `<svg>` of their own;
* the premises of the inventory are checked against the BACKEND: a candidate has no dev metric, a route document has no
  weight and no slot name, the default ports of the slot names are the ones the factory uses;
* the same Vitest run is repeated on COPIES of the source broken in the ways that matter (a chart fed from another
  aggregation than the table, a gap drawn as zero, a trend from one point, a missing optimistic mark, a made-up dev metric,
  an invented route weight, a wrong slot, a lost cap note, a lost chart, a reversed timeline): the NAMED tests must fail.

Without Node or `console/node_modules` these tests FAIL with that message (never skip)."""

# ruff: noqa: E501  (the mutation table holds long lines of TypeScript source, which must match exactly)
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
CHARTS = SRC / "charts"
PLACED = CHARTS / "placed"
TESTS = (
    "src/charts/placed/placed.test.tsx",
    "src/charts/placed/placement.test.tsx",
    "src/charts/placed/reviewFixes.test.tsx",
)
PLACED_TEST = "placed.test.tsx"
PLACEMENT_TEST = "placement.test.tsx"
REVIEW_TEST = "reviewFixes.test.tsx"


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y17 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def run_vitest(cwd: Path, out: Path, files: tuple[str, ...] = TESTS) -> dict[str, Any]:
    env = offline_env(os.environ, sys.executable)
    for name in ("Y04_LIVE_FIXTURES", "Y17_LIVE_FIXTURES", "Y17_OUT", "Y18_LIVE_FIXTURES"):
        env.pop(name, None)
    run = subprocess.run(
        # one worker: the mutation runs below are many, and they share the machine with the other console suites
        [
            "npx",
            "--no-install",
            "vitest",
            "run",
            "--maxWorkers=1",
            "--reporter=json",
            f"--outputFile={out}",
            *files,
        ],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert out.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-800:]}"
    report: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    report["exit_code"] = run.returncode
    report["tests"] = [
        {"file": Path(s["name"]).name, "name": t["fullName"], "status": t["status"]}
        for s in report["testResults"]
        for t in s["assertionResults"]
    ]
    return report


@pytest.fixture(scope="module")
def vitest(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, str]]:
    """The placement tests of the console, run once per pytest session."""
    require_toolchain()
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    cache = shared / "y17-placed-vitest-result.json"
    with FileLock(str(shared / "y17-placed-vitest.lock"), timeout=900):
        if not cache.is_file():
            report = run_vitest(CONSOLE, tmp_path_factory.mktemp("y17-placed") / "report.json")
            failed = [t for t in report["tests"] if t["status"] == "failed"]
            assert report["numFailedTests"] == 0, failed[:5]
            assert report["exit_code"] == 0
            cache.write_text(json.dumps(report["tests"]), encoding="utf-8")
    loaded = json.loads(cache.read_text(encoding="utf-8"))
    assert isinstance(loaded, list)
    return loaded


def passed(tests: list[dict[str, str]], file: str, title: str, *, at_least: int = 1) -> list[dict[str, str]]:
    hits = [t for t in tests if t["file"] == file and title in t["name"]]
    assert len(hits) >= at_least, f"{file}: expected {at_least}+ test(s) named {title!r}, found {len(hits)}"
    bad = [t for t in hits if t["status"] != "passed"]
    assert bad == [], f"{file}: {title!r} did not pass: {bad}"
    return hits


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*[\s\S]*?\*/", "", text)
    return re.sub(r"(?m)(?<![:\w])//[^\n]*", "", text)


# ----------------------------------------------------------------------------- the placement table


ENTRY = re.compile(
    r'^\s*p\(\[(?P<screens>(?:"[^"]*"(?:, )?)*)\], "(?P<view>[^"]+)", "(?P<component>[^"]+)", "(?P<chart>[^"]+)", "(?P<marker>[^"]+)", \[(?P<fields>(?:"[^"]*"(?:, )?)*)\], "(?P<missing>[^"]*)"\),\s*$',
    re.M,
)


def placement() -> list[dict[str, Any]]:
    text = (CHARTS / "placement.ts").read_text(encoding="utf-8")
    entries = []
    for m in ENTRY.finditer(text):
        entries.append(
            {
                "screens": re.findall(r'"([^"]+)"', m["screens"]),
                "view": m["view"],
                "component": m["component"],
                "chart": m["chart"],
                "marker": m["marker"],
                "fields": re.findall(r'"([^"]+)"', m["fields"]),
                "missing": m["missing"],
            }
        )
    return entries


def en_charts() -> dict[str, str]:
    """The English `charts` catalog (ADR-0074): `placement.ts` now holds message keys, this maps them to the words."""
    text = (SRC / "i18n" / "messages" / "en" / "charts.ts").read_text(encoding="utf-8")
    pairs = re.findall(r'^\s*("[^"\n]+"):\s*("(?:[^"\\\n]|\\.)*"),?$', text, re.M)
    return {json.loads(k): json.loads(v) for k, v in pairs}


def not_charted() -> dict[str, str]:
    """The screens with no chart at all (`NOT_CHARTED`): the block runs to the end of the file."""
    text = (CHARTS / "placement.ts").read_text(encoding="utf-8")
    block = text[text.index("export const NOT_CHARTED") :]
    return {k: en_charts()[v] for k, v in re.findall(r'^\s*([A-Za-z]+): "([^"]+)",?$', block, re.M)}


def no_chart_for() -> dict[str, str]:
    """The parts of a charted screen with no series (`NO_CHART_FOR`), which sits before `NOT_CHARTED`."""
    text = (CHARTS / "placement.ts").read_text(encoding="utf-8")
    start = text.index("export const NO_CHART_FOR")
    block = text[start : text.index("export const NOT_CHARTED")]
    return {k: en_charts()[v] for k, v in re.findall(r'^\s*([A-Za-z]+): "([^"]+)",?$', block, re.M)}


def view_routes() -> dict[str, str]:
    """Screen address -> the name of its view component, from `routes.tsx`."""
    text = (SRC / "routes.tsx").read_text(encoding="utf-8")
    return {path: view for path, view in re.findall(r'\{ path: "([^"]+)", View: (\w+) \}', text)}


def test_s1_the_inventory_lists_every_chart_and_says_where_the_values_come_from() -> None:
    entries = placement()
    assert len(entries) == 19, [e["marker"] for e in entries]  # Y36: the latency of the inference groups
    for e in entries:
        assert e["screens"] and e["view"], e
        # every chart draws API fields: a "chart" of nothing is not placed (the candidate has no dev metric: it is said, in NO_CHART_FOR)
        assert e["fields"], e
        assert e["marker"] != "candidate-dev-metrics", e
        assert e["missing"].strip(), f"{e['marker']}: no word on what is shown when the field is missing"
        assert e["chart"] in {
            "BarCompare",
            "BlueGreenDiagram",
            "LineageGraph",
            "Meter",
            "StageFlow",
            "StateTimeline",
            "TrendLine",
        }, e
    # the inventory comment is the human form of the same table: every screen and every marker appears in it
    text = (CHARTS / "placement.ts").read_text(encoding="utf-8")
    head = text[: text.index("export type ChartKind")]
    for screen in (
        "Overview",
        "Cases",
        "Case detail",
        "Models",
        "Candidate",
        "Release",
        "Pipelines",
        "Workflow",
        "Search",
        "Monitoring",
        "Ledger",
        "Development",
        "Inference jobs",
        "Inference",
    ):
        assert re.search(rf"^ \*\s+{re.escape(screen)}\b", head, re.M), screen
    for phrase in (
        "INVENTORY",
        "when the field is missing",
        "No data",
        "second aggregation",
        "NOT in the read model",
    ):
        assert phrase in head, phrase


def test_s1_the_placement_table_matches_the_views() -> None:
    entries = placement()
    routes = view_routes()
    names = set(routes.values())
    views_with_charts: set[str] = set()
    for path in sorted((SRC / "views").glob("*.tsx")):
        if ".test." in path.name:
            continue
        code = strip_comments(path.read_text(encoding="utf-8"))
        # (the note that a screen has no chart is not a chart: `charts/placed/common` is imported by screens with none)
        if re.search(r"from \"\.\./charts(?!/placed/common\")", code):
            views_with_charts.add(f"views/{path.name}")
    assert {e["view"] for e in entries} == views_with_charts, {e["view"] for e in entries} ^ views_with_charts
    for e in entries:
        code = strip_comments((SRC / e["view"]).read_text(encoding="utf-8"))
        assert re.search(rf"<{e['component']}\b", code), f"{e['view']} does not render <{e['component']}>"
        for screen in e["screens"]:
            assert screen in names, f"{screen} is not a view of routes.tsx"
    # a screen of the table is rendered by the view the table names, or by a part of it that the screen uses
    shared = {
        "WorkflowDetail": {"views/Pipelines.tsx"},
        "ExperimentDetail": {"views/Search.tsx"},
        "LoopDetail": {"views/Search.tsx"},  # Y34: a loop's search is the Search screen's card
    }
    for e in entries:
        for screen in e["screens"]:
            own = f"views/{screen}.tsx" == e["view"]
            assert own or e["view"] in shared.get(screen, set()), (screen, e["view"])
    # a screen with no chart is named with its reason, and its view draws none
    reasons = not_charted()
    assert set(reasons) == {
        "Candidates",
        "Operations",
        "PermitDetail",
        "JobDetail",
        "Quick",
        "QuickDetail",
        "Tracking",
        "TrackingExperiment",
        "TrackingRun",
        "Evaluations",
        "EvaluationDetail",
        "DataReports",  # Y35: recorded words, counts of different datasets and one value per step
        "Activity",  # Y37: single runs of different kinds and counts of stores, no measured series
    }, reasons
    assert all(len(r) > 20 for r in reasons.values())
    # a part of a charted screen with no series is named with its reason too, and its screen is a screen of the table
    parts = no_chart_for()
    # Y36: the job results and explanation states of the Inference screen are tables (no series)
    assert set(parts) == {"Cases", "Overview", "Development", "CandidateDetail", "LoopDetail", "Inference"}, (
        parts
    )
    assert all(len(r) > 20 for r in parts.values())
    assert set(parts) <= {s for e in entries for s in e["screens"]}, set(parts)
    assert not set(parts) & set(reasons)
    for screen in parts:
        assert screen in names, screen
    for screen in reasons:
        assert screen in names, screen
        assert f"views/{screen}.tsx" not in views_with_charts, screen
        assert not any(screen in e["screens"] for e in entries), screen
    charted = {s for e in entries for s in e["screens"]}
    nav = {routes[p] for p in re.findall(r'path: "([^"]+)"', (SRC / "nav.ts").read_text(encoding="utf-8"))}
    # Y19: Getting Started draws a STATIC map of the screens (`gettingStarted/ScreenMap.tsx`: a structure, no series
    # of the API), so it is neither a charted screen nor a "no series" screen; the view must really draw that map.
    static_screens = {"GettingStarted"}
    for screen in static_screens:
        code = strip_comments((SRC / "views" / f"{screen}.tsx").read_text(encoding="utf-8"))
        assert re.search(r"<ScreenMap\b", code), f"{screen} no longer draws its static screen map"
        assert screen in names and not any(screen in e["screens"] for e in entries)
    assert nav <= charted | set(reasons) | static_screens, nav - charted - set(reasons) - static_screens
    # and the screen SAYS it: each view renders the note of its entry (S3: no series is said on the screen, not only in a comment)
    for screen in (*reasons, *parts):
        code = strip_comments((SRC / "views" / f"{screen}.tsx").read_text(encoding="utf-8"))
        assert re.search(rf'<NotChartedNote of=(?:"{screen}"|\{{SCREEN\}})', code), (
            f"{screen} does not render its no-chart note"
        )


def test_s1_each_listed_chart_is_the_placed_component_that_draws_its_chart_with_its_marker() -> None:
    entries = placement()
    placed_text = {
        p.name: strip_comments(p.read_text(encoding="utf-8"))
        for p in PLACED.glob("*.tsx")
        if ".test." not in p.name
    }
    joined = "\n".join(placed_text.values())
    for e in entries:
        owner = [
            name
            for name, code in placed_text.items()
            if re.search(rf"export function {e['component']}\b", code)
        ]
        if e["component"] == "StageFlowOf":
            assert owner == ["Stages.tsx"]
        assert len(owner) == 1, (e["component"], owner)
        code = placed_text[owner[0]]
        assert re.search(rf"<{e['chart']}\b", code), f"{e['component']} does not draw a {e['chart']}"
    # case detail draws its stage chart through the placed component, and the empty state through the chart itself
    assert "<StageFlow" in strip_comments((SRC / "views/CaseDetail.tsx").read_text(encoding="utf-8"))
    # the markers the components put in the page are exactly the markers of the table (no chart nobody listed)
    in_pages = set(re.findall(r'data-placed="([a-z-]+)"', joined)) | set(
        re.findall(
            r'data-placed="([a-z-]+)"',
            strip_comments((SRC / "views/CaseDetail.tsx").read_text(encoding="utf-8")),
        )
    )
    assert in_pages == {e["marker"] for e in entries}, in_pages ^ {e["marker"] for e in entries}
    # every chart of the page has its own chip term, owned by a glossary entry (Y13): one per chart title
    terms = set(
        re.findall(
            r'term="(concept\.chart_[a-z_]+)"',
            joined + strip_comments((SRC / "views/CaseDetail.tsx").read_text(encoding="utf-8")),
        )
    )
    glossary = json.loads((SRC / "glossary" / "entries" / "concepts.json").read_text(encoding="utf-8"))
    assert len(terms) == 14 and terms <= set(glossary), terms - set(glossary)  # Y36: chart_inference_groups
    for term in terms:
        entry = glossary[term]
        assert (
            entry["source"]["doc"].startswith("docs/design/") and (ROOT / entry["source"]["doc"]).is_file()
        ), term


def test_s1_every_screen_with_a_chart_is_rendered_and_each_chart_switches_to_its_table(
    vitest: list[dict[str, str]],
) -> None:
    pages = [
        t
        for t in vitest
        if t["file"] == PLACEMENT_TEST and t["name"].startswith("Y17: the charts on every screen")
    ]
    assert len(pages) >= 22, len(pages)
    assert {t["status"] for t in pages} == {"passed"}
    names = " ".join(t["name"] for t in pages)
    for screen in (
        "/:",
        "/cases:",
        "/cases/anomaly:",
        "/models/sha256:",
        "/release:",
        "/releases/rel-",
        "/pipelines:",
        "/pipelines/pipeline-",
        "/search:",
        "/experiments/",
        "/monitoring:",
        "/ledger:",
        "/development:",
        "/async-jobs:",
        "/inference:",
        "/models:",
        "/operations:",
        "/cases?project=anomaly:",
    ):
        assert screen in names, screen
    passed(
        vitest,
        PLACEMENT_TEST,
        "the run was not vacuous: every placed chart was seen on its screen and many values were compared",
    )
    passed(
        vitest,
        PLACEMENT_TEST,
        "the placed screens are exactly the screens that draw a chart (no other screen draws one)",
    )
    passed(vitest, PLACEMENT_TEST, "the checker is not blind", at_least=7)
    # the loop that used to stand here was always true; the assertions are real now: the page tests ran and passed
    assert {t["status"] for t in vitest if "the charts on every screen" in t["name"]} == {"passed"}
    # (the chip-coverage test is run with the whole console suite by `factory console-check`, not here: its source is
    # checked in the next test)
    assert not [t for t in vitest if t["file"] == "chipCoverage.test.tsx"]


def test_s1_every_chart_title_has_one_chip_and_the_chart_tables_are_the_only_headers_without_one(
    vitest: list[dict[str, str]],
) -> None:
    # (chipCoverage.test.tsx is run with the whole console suite by `factory console-check`; here its source is checked)
    text = (SRC / "chipCoverage.test.tsx").read_text(encoding="utf-8")
    assert 'th.closest("figure.chart table.chart-table") !== null' in text
    assert "does not ask a chip of a column header inside a chart's own table, and only there" in text
    assert "with every chart switched to its table: nothing else needs a chip" in text
    # the exception is one line, and it is limited to a ChartFrame table (the figure and the table class are both ChartFrame's)
    assert text.count('th.closest("figure.chart table.chart-table")') == 1
    frame = strip_comments((CHARTS / "ChartFrame.tsx").read_text(encoding="utf-8"))
    assert 'className="chart"' in frame and 'className="chart-table"' in frame
    assert vitest


# ----------------------------------------------------------------------------- S2: no second aggregation


def placed_sources() -> dict[str, str]:
    return {
        p.name: strip_comments(p.read_text(encoding="utf-8"))
        for p in sorted(PLACED.glob("*.tsx"))
        if ".test." not in p.name
    }


def y17_adapters() -> str:
    text = (CHARTS / "adapters.ts").read_text(encoding="utf-8")
    return strip_comments(text[text.index("the screens' adapters (Y17)") :])


def test_s2_the_placed_components_read_no_value_or_state_and_make_no_sum_or_default() -> None:
    sources = placed_sources()
    assert {
        "Budget.tsx",
        "JobStates.tsx",
        "CasesChart.tsx",
        "Stages.tsx",
        "Lineage.tsx",
        "Routes.tsx",
        "Search.tsx",
        "Drift.tsx",
        "Loops.tsx",
        "Inference.tsx",
        "common.tsx",
    } <= set(sources)
    for name, code in {**sources, "adapters (Y17 part)": y17_adapters()}.items():
        # a value is read only by the guarded helpers of the adapters (`measuredNumber`, `measuredWord`), never by `.value` / `.state` here
        if name != "adapters (Y17 part)":
            assert not re.search(r"(?<!target)\.value\b", code), name
            assert not re.search(r"\.state\b", code), name
        # nothing is added up, averaged, sorted or rounded: the chart has the numbers of the answer, in the answer's order
        assert not re.search(
            r"\.reduce\(|\.sort\(|\.toSorted\(|Math\.|\+=\s*(?!1\b)\S|\bsum\b|average|mean\(|\s-=\s|(?:return|=)\s*\(?\w+(?:\.\w+)*\s-\s\w+(?:\.\w+)*\)?\s*[;,]",
            code,
        ), name
        # a missing value is never a 0
        assert not re.search(r"\?\?\s*0\b|\|\|\s*0\b|amount:\s*0\b|: 0\b[,)]", code), name
        assert "toFixed" not in code and "toLocaleString" not in code, name


def test_s2_the_placed_components_draw_no_svg_of_their_own_and_write_no_colour_or_style() -> None:
    for name, code in placed_sources().items():
        assert not re.search(r"<svg\b|<g\b|<path\b|<rect\b|<line\b|<text\b|<title\b", code), name
        assert not re.search(
            r"\bstyle=|dangerouslySetInnerHTML|innerHTML|localStorage|sessionStorage|document\.cookie", code
        ), name
        assert not re.search(r"(?<![\w-])(?:fill|stroke|color)=|#[0-9a-fA-F]{3,8}\b|https?://", code), name


def test_s2_the_charts_are_fed_from_the_same_answer_as_the_tables_of_their_screens() -> None:
    """Each view hands the chart the SAME object its table is built from (no second read, no second aggregation)."""
    expect = {
        "Cases.tsx": ("<CasesChart items={data.items}", "data.items.map((item)"),
        "Ledger.tsx": (
            "<BudgetMeter rows={bd.items}",
            '<RowsTable caption={t("views.ledger.budget_caption")} rows={bd.items}',
        ),
        "Overview.tsx": (
            "<JobStateBars rows={data.jobs}",
            '<RowsTable caption={t("views.overview.job_queue_caption")} rows={data.jobs}',
        ),
        "Releases.tsx": (
            "<RouteDiagrams rows={data.routes}",
            '<RowsTable caption={t("views.releases.routes_caption")} rows={data.routes}',
        ),
        "Pipelines.tsx": ("<StageFlowOf workflow={workflow}", "<StageTable workflow={workflow}"),
        "Search.tsx": ("<TrialsTrend search={search}", "<Trials search={search}"),
        "Monitoring.tsx": ("<DriftEvidence rows={data.items}", "query={drift}"),
        "Inference.tsx": ("<InferenceLatency rows={data.items}", "query={query}"),
        "Development.tsx": ("<LoopCounters loops={data.items}", "data.items.map((l)"),
        "AsyncJobs.tsx": ("<AsyncStatusBars counts={data.status_counts}", "data.status_counts.map((c)"),
        "ReleaseDetail.tsx": ("<ReleaseTimeline operations={data.operations}", "data.operations ?? []"),
        "CandidateDetail.tsx": ("<CandidateLineage data={data}", "data.releases"),
        "ExperimentDetail.tsx": ("<LoopsTimeline loops={data.loops}", "items={data.loops}"),
    }
    for view, (chart, table) in expect.items():
        code = strip_comments((SRC / "views" / view).read_text(encoding="utf-8"))
        assert chart in code, (view, chart)
        assert table in code, (view, table)
    # the screens add no read of their own for a chart, but the overview's budget (a read the ledger screen has too)
    overview = strip_comments((SRC / "views" / "Overview.tsx").read_text(encoding="utf-8"))
    assert "useBudget()" in overview and "<FreshnessBar query={budget} data={budget.data}" in overview
    for view in (
        "Cases.tsx",
        "Pipelines.tsx",
        "Search.tsx",
        "Monitoring.tsx",
        "Inference.tsx",
        "Development.tsx",
        "AsyncJobs.tsx",
    ):
        code = strip_comments((SRC / "views" / view).read_text(encoding="utf-8"))
        assert "useApi" not in code and "api." not in code.replace("../api/", ""), view


def test_s2_the_fixture_screens_agree_with_their_api_answers_and_their_tables(
    vitest: list[dict[str, str]],
) -> None:
    pages = [
        t
        for t in vitest
        if t["file"] == PLACEMENT_TEST
        and "show the values of the API and of the table of the screen" in t["name"]
    ]
    assert len(pages) >= 22 and {t["status"] for t in pages} == {"passed"}
    passed(
        vitest,
        PLACED_TEST,
        "a poll redraws the chart with the new numbers and keeps the table the reader switched to",
    )
    passed(
        vitest,
        PLACED_TEST,
        "the Project of the address is sent with the read and the chart is of the answer to it",
    )
    passed(
        vitest,
        PLACED_TEST,
        "the budget on the overview says it is the whole factory's when a Project is selected",
    )
    passed(vitest, PLACED_TEST, "a read that fails leaves the chart's panel honest")
    passed(vitest, PLACED_TEST, "no chart says there is no data while its read is still loading")
    passed(vitest, PLACED_TEST, "no chart is drawn from a read that failed, and the screen names the failure")
    passed(
        vitest,
        PLACED_TEST,
        "when a refresh fails the chart that was drawn stays, marked STALE with the failure, never as current",
    )


def test_s2_a_value_that_was_not_measured_is_a_gap_and_a_measured_zero_is_a_zero(
    vitest: list[dict[str, str]],
) -> None:
    passed(vitest, PLACED_TEST, "draws a row whose limit is not recorded as a hatched gap with its reason")
    passed(
        vitest,
        PLACED_TEST,
        "names the rows that are not meters (no committed value) instead of drawing them as zero",
    )
    passed(
        vitest,
        PLACED_TEST,
        "draws one chart per queue row with that row's own counts, and a gap where the row has no value",
    )
    passed(vitest, PLACED_TEST, "draws a count that was not measured as a gap and a measured zero as a zero")
    passed(
        vitest,
        PLACED_TEST,
        "draws the rows of the window each signal rests on, with the signal's word in its name, and a real 0 as a 0",
    )
    passed(vitest, PLACED_TEST, "draws a trial counter that was not measured as a gap")
    passed(
        vitest,
        PLACED_TEST,
        "draws p50 and p95 of a row in milliseconds with lower-is-better in words, and a gap for a latency not measured",
    )
    passed(
        vitest,
        PLACED_TEST,
        "draws the stages in the API's order with their status and their time, and a cache hit has no time",
    )
    passed(vitest, PLACEMENT_TEST, "finds a value for a measure that was not measured (a 0 drawn for a gap)")


def test_s2_a_dev_value_selected_by_a_search_is_marked_optimistic(vitest: list[dict[str, str]]) -> None:
    passed(
        vitest,
        PLACED_TEST,
        "is marked optimistic in the picture, in words and in the glossary chip, and breaks the line at a failed trial",
    )
    code = placed_sources()["Search.tsx"]
    assert re.search(r"<TrendLine[\s\S]*?\boptimistic\b[\s\S]*?/>", code)


def test_s2_a_chart_never_reads_stronger_than_its_data(vitest: list[dict[str, str]]) -> None:
    passed(vitest, PLACED_TEST, "counts what is held against the limit: 3 committed and 7 held of 10")
    passed(
        vitest,
        PLACED_TEST,
        "an amount held beyond the limit with the committed part inside it is over the limit as a whole",
    )
    passed(vitest, PLACED_TEST, "a held amount that was not recorded gives no condition")
    passed(vitest, PLACED_TEST, "draws at most a handful of meters, says so")
    passed(
        vitest,
        PLACED_TEST,
        "the five states are not a partition: the total is a bar of its own, drawn as the API gives it, and nothing is derived from it",
    )
    passed(
        vitest,
        PLACED_TEST,
        "draws a missing state as a gap and counts that exceed the total as they are",
    )
    passed(vitest, PLACED_TEST, "an unreadable route document is said to be unreadable")
    passed(vitest, PLACED_TEST, "two releases on one port are not placed in one slot")
    passed(vitest, PLACED_TEST, "says it covers this page only, with the page's rows and the ANSWER's total")
    passed(
        vitest,
        PLACED_TEST,
        "says it covers this page only, with the answer's total (not the page's) as the total",
    )
    passed(vitest, PLACED_TEST, "says the latency is of answered requests only")
    passed(vitest, PLACED_TEST, "each node says the status the records give it")
    passed(vitest, PLACED_TEST, "names every list that could not be read, not only the first")
    passed(vitest, PLACED_TEST, "the inference jobs by status name the case filter in the title")


def test_s2_the_budget_and_the_route_say_what_they_are_not(vitest: list[dict[str, str]]) -> None:
    passed(vitest, PLACED_TEST, "marks a cost that is an estimate as estimated, in the label")
    passed(
        vitest,
        PLACED_TEST,
        "places the releases of a route on Blue and Green by the default ports, with the generation and no invented weight",
    )
    passed(
        vitest,
        PLACED_TEST,
        "does not place a release on a port that is not Blue or Green, counts it, and names the cases with no route",
    )
    passed(vitest, PLACED_TEST, "tells the slot only from the default ports")


# ----------------------------------------------------------------------------- S3: no series, no trend


def test_s3_a_screen_without_a_series_says_so_and_draws_no_trend(vitest: list[dict[str, str]]) -> None:
    passed(
        vitest, PLACED_TEST, "does not draw one point as a trend: nothing is connected and the frame says why"
    )
    passed(
        vitest,
        PLACED_TEST,
        "does not draw a trend when no trial has a value, and says it has no series when no trial was recorded",
    )
    passed(
        vitest,
        PLACED_TEST,
        "the candidate page has the lineage, draws no dev metric, and says in words that a candidate record carries none",
    )
    passed(vitest, PLACED_TEST, "the case page says no workflow is on record and draws no stage")
    passed(
        vitest,
        PLACED_TEST,
        "the case page says an unreadable list of workflows is unreadable, not none, and draws no stage",
    )
    passed(vitest, PLACED_TEST, "the search page says a search with no trial has no series and draws no line")
    passed(
        vitest, PLACED_TEST, "says unreadable operations are unreadable, and a release with none names none"
    )
    passed(vitest, PLACED_TEST, "is the no-data frame when no case has a route")
    passed(
        vitest,
        PLACED_TEST,
        "says there is nothing to draw when the ledger holds no budget row with a committed value",
    )
    passed(vitest, PLACED_TEST, "the inference jobs by status say when there is no store, and draw nothing")
    passed(vitest, PLACED_TEST, "does not draw trials whose dev values are in different units on one axis")
    passed(vitest, PLACED_TEST, "says when a kind has no loop on the page")
    passed(
        vitest,
        PLACED_TEST,
        "counts the row with no report instead of drawing it, and is the no-data frame when no report has a judgement",
    )


def test_s3_the_candidate_has_no_dev_metric_in_the_api_so_it_is_said_and_not_charted() -> None:
    from mlops_factory.console.readmodels import models

    item = models.CandidateItem.model_fields
    response = models.CandidateResponse.model_fields
    words = re.compile(r"(?:^|_)(?:dev|ci|interval|metric|score|baseline|experiment|request)(?:_|$)")
    assert [n for n in (*item, *response) if words.search(n)] == []
    # so there is no frame of nothing: the component is gone, and the screen says it in words and links to where the trials are
    lineage = strip_comments((PLACED / "Lineage.tsx").read_text(encoding="utf-8"))
    assert "CandidateDevMetrics" not in lineage and "items={[]}" not in lineage
    view = strip_comments((SRC / "views" / "CandidateDetail.tsx").read_text(encoding="utf-8"))
    assert '<NotChartedNote of="CandidateDetail">' in view and 'path="/search"' in view
    assert (
        "dev metric" in no_chart_for()["CandidateDetail"]
        and "optimistic" in no_chart_for()["CandidateDetail"]
    )
    # the one source of the words: the note reads the inventory's record, it does not carry a sentence of its own
    common = strip_comments((PLACED / "common.tsx").read_text(encoding="utf-8"))
    assert "NOT_CHARTED[of] ?? NO_CHART_FOR[of]" in common


def test_s3_the_route_document_has_no_weight_and_no_slot_name_so_the_diagram_says_not_recorded() -> None:
    from mlops_factory.doctor import DEFAULT_PORTS
    from mlops_factory.runtime.router import RetainedRelease, RouteDoc

    assert set(RouteDoc.model_fields) == {
        "schema_version",
        "case",
        "generation",
        "release_id",
        "candidate",
        "upstream",
        "written_at",
        "retained",
    }
    assert set(RetainedRelease.model_fields) == {"release_id", "candidate", "upstream"}
    # the slot of a release is told by the factory's default ports: the ports of the adapter are the factory's
    adapters = (CHARTS / "adapters.ts").read_text(encoding="utf-8")
    ports = dict(
        re.findall(r"(\d{4}): \"(blue|green)\"", adapters[adapters.index("export const SLOT_PORTS") :][:200])
    )
    assert ports == {str(DEFAULT_PORTS["blue"]): "blue", str(DEFAULT_PORTS["green"]): "green"}
    # and the diagram is never given a weight or an A/B split
    code = placed_sources()["Routes.tsx"]
    assert (
        "weight" not in code.replace("route weight", "")
        and "ab={null}" in code
        and "<BlueGreenDiagram" in code
    )


def test_s3_the_trend_needs_two_values_and_the_series_it_draws_is_the_trials_the_api_lists() -> None:
    from mlops_factory.console.readmodels.wf_models import TrialItem

    assert "dev_value" in TrialItem.model_fields and "study_trial" in TrialItem.model_fields
    adapters = strip_comments((CHARTS / "adapters.ts").read_text(encoding="utf-8"))
    assert "drawn < 2" in placed_sources()["Search.tsx"] or "drawn < 2" in strip_comments(
        (PLACED / "Search.tsx").read_text(encoding="utf-8")
    )
    assert "export function drawnCount" in adapters


# ----------------------------------------------------------------------------- the findings of the review


def test_s2_the_queue_chart_derives_no_figure_from_the_api_counts() -> None:
    """No `total - states` subtraction and no guessed cause: every bar is a number the API gives (S2: no second aggregation)."""
    adapters = strip_comments((CHARTS / "adapters.ts").read_text(encoding="utf-8"))
    assert "jobsNotInBars" not in adapters and "NotInBars" not in adapters and "inBars" not in adapters
    code = placed_sources()["JobStates.tsx"]
    assert "jobsNotInBars" not in code and "not-in-bars" not in code and "<Num " not in code
    assert "cancelled" not in code
    # and the guard that should have caught `inBars += n` does: a second aggregation of that shape is found
    guard = re.compile(
        r"\.reduce\(|\.sort\(|\.toSorted\(|Math\.|\+=\s*(?!1\b)\S|\bsum\b|average|mean\(|\s-=\s|(?:return|=)\s*\(?\w+(?:\.\w+)*\s-\s\w+(?:\.\w+)*\)?\s*[;,]"
    )
    for shape in ("inBars += n;", "total += m.value", "return totalN - inBars;", "const count = a - b;"):
        assert guard.search(shape), shape
    for fine in ("otherPort += 1;", "const x = a.b;", "kind: 'count'"):
        assert not guard.search(fine), fine


def test_the_review_findings_are_pinned_by_named_tests(vitest: list[dict[str, str]]) -> None:
    for title in (
        "does not say 'no route is published' for a case that still has a retained release",
        "says 'no route for the selected model in this response'",
        "keeps the whole-answer wording when nothing narrowed the answer",
        "is told by the Release screen from the answer's own scope",
        "has no 'not in these bars' number and no guessed cause",
        "says a candidate record carries no dev metric and links to where the trials are",
        "has a screen for every entry of NOT_CHARTED and NO_CHART_FOR",
        "names what Development charts",
        "drift: the title names the digest as the table does and keeps the full value",
        "inference: the same",
        "a name that is not a digest is not changed",
        "places the empty stage chart under the same marker as the full one",
    ):
        passed(vitest, REVIEW_TEST, title)
    # every entry of both records is rendered on its screen (one test per entry)
    expected = len(not_charted()) + len(no_chart_for())
    hits = passed(vitest, REVIEW_TEST, "the words of the record are on the screen", at_least=expected)
    assert len(hits) == expected


def test_the_empty_stage_chart_of_a_case_is_placed_like_the_full_one() -> None:
    code = strip_comments((SRC / "views" / "CaseDetail.tsx").read_text(encoding="utf-8"))
    # both the empty frame and the drawn workflow sit under the marker the table lists (so a check by marker sees both)
    assert code.count('data-placed="case-stages"') == 2


def test_a_digest_in_a_label_has_the_short_form_of_the_tables() -> None:
    adapters = strip_comments((CHARTS / "adapters.ts").read_text(encoding="utf-8"))
    assert "shortDigest(part.text)" in adapters
    digest = strip_comments((SRC / "components" / "DigestText.tsx").read_text(encoding="utf-8"))
    # one function makes the short form for the table and for the label
    assert "export function shortDigest" in digest and "shortDigest(digest)" in digest


# ----------------------------------------------------------------------------- the tests can fail


def copy_console(dest: Path) -> Path:
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


def break_source(copy: Path, rel: str, old: str, new: str) -> None:
    path = copy / "src" / rel
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{rel}: the text to break is not there: {old!r}"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


Named = tuple[str, str]
# (label, file under console/src, text to break, replacement, the SPECIFIC tests that must fail: (test file, part of the name))
MUTATIONS: list[tuple[str, str, str, str, tuple[Named, ...]]] = [
    (
        "a chart is fed from another field than the table (the candidates of a case from its route generation)",
        "charts/placed/CasesChart.tsx",
        "measure: item.candidate_count",
        "measure: item.route_generation",
        (
            (PLACEMENT_TEST, "/cases: the assigned charts are drawn"),
            (PLACED_TEST, "draws a count that was not measured as a gap and a measured zero as a zero"),
        ),
    ),
    (
        "the budget meter draws the held amount as the used one",
        "charts/adapters.ts",
        'used: "committed", held: "held", limit: "limit" }));',
        'used: "held", held: "held", limit: "limit" }));',
        (
            (PLACEMENT_TEST, "/ledger: the assigned charts are drawn"),
            (PLACED_TEST, "draws each row with a committed value against its limit"),
        ),
    ),
    (
        "a gap is drawn as a zero (a metric the row lacks becomes a measured 0)",
        "charts/adapters.ts",
        'return measure === null ? { kind: "not_measured", reason: "not_recorded" } : datumOfMeasure(measure);',
        'return measure === null ? { kind: "measured", amount: 0 } : datumOfMeasure(measure);',
        (
            (
                PLACED_TEST,
                "draws one chart per queue row with that row's own counts, and a gap where the row has no value",
            ),
            (PLACEMENT_TEST, "/ledger: the assigned charts are drawn"),
        ),
    ),
    (
        "a measure that was not measured is drawn as a measured zero",
        "charts/adapters.ts",
        'return { kind: stateOf(measure) === "refused" ? "refused" : "not_measured", reason: measure.reason ?? null };',
        'return { kind: "measured", amount: 0 };',
        (
            (PLACED_TEST, "draws a count that was not measured as a gap and a measured zero as a zero"),
            (
                PLACED_TEST,
                "draws the stages in the API's order with their status and their time, and a cache hit has no time",
            ),
        ),
    ),
    (
        "a trend is drawn from one point",
        "charts/placed/Search.tsx",
        "notDrawn={notDrawn ?? few}",
        "notDrawn={notDrawn}",
        ((PLACED_TEST, "does not draw one point as a trend: nothing is connected and the frame says why"),),
    ),
    (
        "the optimistic marker is missing on the tuning values",
        "charts/placed/Search.tsx",
        "        optimistic\n",
        "",
        (
            (PLACED_TEST, "is marked optimistic in the picture, in words and in the glossary chip"),
            (PLACEMENT_TEST, "/search: the assigned charts are drawn"),
        ),
    ),
    (
        "a dev metric is made up for the candidate (a bar of a made-up value on the candidate page)",
        "views/CandidateDetail.tsx",
        '      <NotChartedNote of="CandidateDetail">',
        '      <div data-placed="candidate-dev-metrics"><span data-bar="dev" data-chart-value="dev">0.9</span></div>\n      <NotChartedNote of="CandidateDetail">',
        (
            (REVIEW_TEST, "says a candidate record carries no dev metric and links to where the trials are"),
            (PLACED_TEST, "the candidate page has the lineage, draws no dev metric"),
        ),
    ),
    (
        "a route weight is invented (the current slot gets a measured 100%)",
        "charts/adapters.ts",
        "slots.push({ slot, status: role, digest: row.dimensions.candidate ?? null });",
        'slots.push({ slot, status: role, digest: row.dimensions.candidate ?? null, weight: { kind: "measured", amount: role === "current" ? 100 : 0 } });',
        (
            (
                PLACED_TEST,
                "places the releases of a route on Blue and Green by the default ports, with the generation and no invented weight",
            ),
            (PLACEMENT_TEST, "/release: the assigned charts are drawn"),
        ),
    ),
    (
        "the wrong slot: Blue and Green are swapped",
        "charts/adapters.ts",
        '{ 8101: "blue", 8102: "green" }',
        '{ 8101: "green", 8102: "blue" }',
        (
            (PLACED_TEST, "places the releases of a route on Blue and Green by the default ports"),
            (PLACED_TEST, "tells the slot only from the default ports"),
            (PLACEMENT_TEST, "/release: the assigned charts are drawn"),
        ),
    ),
    (
        "the cap on the charts of a long list is not said",
        "charts/placed/common.tsx",
        "  if (total <= shown) return null;",
        "  return null;",
        ((PLACED_TEST, "sums nothing across rows and says when it draws only the first few"),),
    ),
    (
        "a screen loses its chart (the cases chart is not placed)",
        "views/Cases.tsx",
        "          <CasesChart items={data.items} />\n",
        "",
        ((PLACEMENT_TEST, "/cases: the assigned charts are drawn"),),
    ),
    (
        "the timeline of a release is reversed (not the order of the table)",
        "charts/adapters.ts",
        "export function operationEventsOf(t: Translate, rows: readonly Row[]): TimelineEvent[] {\n  return rows.map(",
        "export function operationEventsOf(t: Translate, rows: readonly Row[]): TimelineEvent[] {\n  return [...rows].reverse().map(",
        (
            (PLACED_TEST, "keeps the API's order (newest first) and says when an operation has no time"),
            (PLACEMENT_TEST, "/releases/rel-"),
        ),
    ),
    (
        "held is ignored: the meter counts the committed amount alone against the limit",
        "charts/adapters.ts",
        'used: "committed", held: "held", limit: "limit" }));',
        'used: "committed", limit: "limit" }));',
        (
            (PLACED_TEST, "counts what is held against the limit: 3 committed and 7 held of 10"),
            (PLACEMENT_TEST, "/ledger: the assigned charts are drawn"),
        ),
    ),
    (
        "a derived 'jobs not in these bars' figure is brought back (the total less the states)",
        "charts/placed/JobStates.tsx",
        '<p className="hint" data-chart-states-note="true">',
        '<p className="hint" data-chart-states-note="true" data-not-in-bars="4">',
        (
            (PLACED_TEST, "the five states are not a partition"),
            (PLACEMENT_TEST, "/ledger: the assigned charts are drawn"),
        ),
    ),
    (
        "a retained-only route is said to be 'no route is published' (the route check looks at the current row only)",
        "charts/placed/Routes.tsx",
        'const hasRoute = (rows: readonly Row[]) => rows.some((row) => (row.dimensions.release_id ?? "") !== "");',
        'const hasRoute = (rows: readonly Row[]) => rows.some((row) => row.dimensions.role === "current" && (row.dimensions.release_id ?? "") !== "");',
        ((REVIEW_TEST, "does not say 'no route is published' for a case that still has a retained release"),),
    ),
    (
        "a screen loses the sentence that says it has no series (Cases)",
        "views/Cases.tsx",
        "          <NotChartedNote of={SCREEN} />\n",
        "",
        (
            (REVIEW_TEST, "Cases: the words of the record are on the screen"),
            (PLACEMENT_TEST, "/cases: the assigned charts are drawn"),
        ),
    ),
    (
        "a digest is printed in full in a chart title",
        "charts/adapters.ts",
        'short: parts.map((part) => `${part.name} ${shortDigest(part.text) ?? part.text}`).join(", "),',
        'short: parts.map((part) => `${part.name} ${part.text}`).join(", "),',
        ((REVIEW_TEST, "drift: the title names the digest as the table does and keeps the full value"),),
    ),
    (
        "an unreadable route document is shown as 'no route is published'",
        "charts/adapters.ts",
        'return generation !== null && stateOf(generation) === "refused" ? "unreadable" : "absent";',
        'return "absent";',
        (
            (PLACED_TEST, "an unreadable route document is said to be unreadable"),
            (PLACEMENT_TEST, "/release: the assigned charts are drawn"),
        ),
    ),
    (
        "the page's own count is given as the answer's total",
        "charts/placed/Drift.tsx",
        '<PageNote onPage={rows.length} total={total} what={t("charts.page.rows")} />',
        '<PageNote onPage={rows.length} total={rows.length} what={t("charts.page.rows")} />',
        ((PLACED_TEST, "says it covers this page only, with the page's rows and the ANSWER's total"),),
    ),
    (
        "the latency chart does not say it covers answered requests only",
        "charts/placed/Inference.tsx",
        "        {t(LATENCY_SCOPE)}\n",
        "",
        (
            (PLACED_TEST, "says the latency is of answered requests only"),
            (PLACEMENT_TEST, "/inference: the assigned charts are drawn"),
        ),
    ),
    (
        "a permit node loses its status (a revoked permit looks live)",
        "charts/placed/Lineage.tsx",
        ', status: status === undefined || status === null || status === "" ? null : status });',
        " });",
        (
            (PLACED_TEST, "each node says the status the records give it"),
            (PLACEMENT_TEST, "/models/sha256:"),
        ),
    ),
    (
        "two releases on one port are said to be on another port",
        "charts/adapters.ts",
        "        sharedPort += 1;\n        continue;",
        "        otherPort += 1;\n        continue;",
        ((PLACED_TEST, "two releases on one port are not placed in one slot"),),
    ),
    (
        "a signal with no window size is drawn as a gap column",
        "charts/adapters.ts",
        "      withoutN.push(`${identifierWords(t, metric)}: ${verdict}`);\n      continue;",
        '      items.push({ id: metric, label: `${identifierWords(t, metric)}: ${verdict}`, datum: { kind: "not_measured", reason: "not_recorded" } });\n      continue;',
        ((PLACED_TEST, "draws the rows of the window each signal rests on"),),
    ),
    (
        "the meters have no cap",
        "charts/placed/Budget.tsx",
        "const shown = items.slice(0, MAX_METERS);",
        "const shown = items;",
        ((PLACED_TEST, "draws at most a handful of meters"),),
    ),
    (
        "a drift row with no report is neither drawn nor counted",
        "charts/placed/Drift.tsx",
        "const without = rows.filter((row) => !hasMeasured(row, DRIFT_SIGNALS)).length;",
        "const without = 0;",
        ((PLACED_TEST, "counts the row with no report instead of drawing it"),),
    ),
    (
        "the tables of the charts are not checked against the screen's table (the chart reads a different row of the tuning answer)",
        "charts/adapters.ts",
        "    datum: trialDatum(trial),\n    kept:",
        "    datum: trialDatum(trials[0] ?? trial),\n    kept:",
        ((PLACEMENT_TEST, "/search: the assigned charts are drawn"),),
    ),
]


@pytest.mark.parametrize(
    ("label", "rel", "old", "new", "failing"),
    MUTATIONS,
    ids=[m[0] for m in MUTATIONS],
)
def test_the_tests_fail_when_the_placement_is_broken(
    tmp_path_factory: pytest.TempPathFactory,
    label: str,
    rel: str,
    old: str,
    new: str,
    failing: tuple[Named, ...],
) -> None:
    require_toolchain()
    copy = copy_console(tmp_path_factory.mktemp("y17-broken") / "console")
    break_source(copy, rel, old, new)
    report = run_vitest(copy, copy.parent / "report.json")
    assert report["exit_code"] != 0, f"{label}: the tests still pass on broken source"
    for file, title in failing:
        hits = [t for t in report["tests"] if t["file"] == file and title in t["name"]]
        assert hits, f"{label}: no test of {file} is named {title!r}"
        assert any(t["status"] == "failed" for t in hits), (
            f"{label}: the test {title!r} of {file} still passes on broken source"
        )
