"""Y16-S1 / Y16-S2: the hand-written SVG charts and diagrams of the console (ADR-0073 decision 3).

S1: every chart has a `<title>` and a `<desc>` and `role="img"` with `aria-labelledby`; every chart
switches, with a visible toggle "Show as table", to the SAME numbers in an HTML table, printed the same
way; colour is never the only cue (a shape, a pattern or a word tells the statuses apart, and a key says
so in words). S2: a value that was not measured (`not_measured`) or was refused is NEVER drawn as 0 or as
a point: it is a hatched gap mark with its words and reason, and an empty input says "No data"; a dev
value selected by a search is marked "optimistic" with the glossary's explanation.

How it is checked: the Vitest files `console/src/charts/*.test.ts(x)` are run and asserted BY NAME (the
component rules run over all seven components with fixtures that have long decimals, a measured zero, a
gap, hostile text and long labels). Then the same run is repeated on COPIES of the source broken in the
ways that matter (a gap drawn as a zero, no description, a table with other numbers, no optimistic mark,
two statuses with one word, a raw number, a line through a gap, no label cut, a weight outside 0..100, an
external link): the tests must then FAIL, so they cannot pass vacuously. The source is also scanned: only
`ChartFrame` draws an `<svg>`, so no component can skip the rules.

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
CHARTS = CONSOLE / "src" / "charts"
COMPONENTS = (
    "BarCompare",
    "TrendLine",
    "Meter",
    "StageFlow",
    "LineageGraph",
    "BlueGreenDiagram",
    "StateTimeline",
)
CONTRACT = "charts.contract.test.tsx"
TEST_FILES = sorted(p.relative_to(CONSOLE).as_posix() for p in CHARTS.glob("*.test.ts*"))


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y16 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def run_vitest(cwd: Path, out: Path, files: list[str]) -> dict[str, Any]:
    env = offline_env(os.environ, sys.executable)
    env.pop("Y04_LIVE_FIXTURES", None)
    run = subprocess.run(
        ["npx", "--no-install", "vitest", "run", "--reporter=json", f"--outputFile={out}", *files],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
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
    """The chart tests of the console, run once per pytest session."""
    require_toolchain()
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    cache = shared / "y16-charts-vitest-result.json"
    with FileLock(str(shared / "y16-charts-vitest.lock"), timeout=900):
        if not cache.is_file():
            report = run_vitest(CONSOLE, tmp_path_factory.mktemp("y16-charts") / "report.json", TEST_FILES)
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


def source(rel: str) -> str:
    return (CHARTS / rel).read_text(encoding="utf-8")


# ----------------------------------------------------------------------------- the tests that ran


def test_every_chart_test_ran_and_passed(vitest: list[dict[str, str]]) -> None:
    assert len(vitest) >= 150
    assert {t["file"] for t in vitest} == {Path(f).name for f in TEST_FILES}
    for component in COMPONENTS:
        assert f"{component}.tsx" in {p.name for p in CHARTS.glob("*.tsx")}, component
    assert [t for t in vitest if t["status"] != "passed"] == []
    # nothing is skipped or todo
    assert {t["status"] for t in vitest} == {"passed"}


# ----------------------------------------------------------------------------- S1


@pytest.mark.parametrize(
    "case",
    [
        "BarCompare (horizontal)",
        "BarCompare (vertical)",
        "TrendLine",
        "Meter",
        "StageFlow",
        "LineageGraph",
        "BlueGreenDiagram",
        "StateTimeline",
    ],
)
def test_s1_every_component_has_title_desc_role_and_a_table_with_the_same_values(
    vitest: list[dict[str, str]], case: str
) -> None:
    for rule in (
        "(a) has a title, a description, role=img and aria-labelledby that names them",
        "(b) switches to the same values as an HTML table and back",
        "(d) tells its statuses apart by shape, pattern and words, and the key is in words",
        "(e) prints numbers through the format helpers: no raw long decimal anywhere",
        "(g) cuts a long label",
        "(h) holds no information that only a hover shows",
        "escapes hostile text",
    ):
        passed(vitest, CONTRACT, f"chart rule set: {case} {rule}")


def test_s1_the_toggle_is_a_native_button_and_each_chart_has_its_own_ids(
    vitest: list[dict[str, str]],
) -> None:
    passed(vitest, "ChartFrame.test.tsx", "two charts on one page have their own ids")
    passed(vitest, "ChartFrame.test.tsx", "the picture is the default; the toggle swaps it for the table")
    passed(vitest, "ChartFrame.test.tsx", "the toggle can be pressed with the keyboard")
    passed(vitest, "ChartFrame.test.tsx", "the title is a heading with a chip beside it")


def test_s1_colour_is_not_the_only_cue(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "StageFlow.test.tsx", "every status has its own word, and the shape of its icon differs")
    passed(
        vitest,
        "Meter.test.tsx",
        "the fill is the used share of the track; the condition is a word and a shape",
    )
    passed(vitest, "BarCompare.test.tsx", "a baseline is an outlined dashed bar, a candidate a solid one")
    passed(vitest, "BlueGreenDiagram.test.tsx", "the slot that receives traffic has a thicker border")
    passed(vitest, "TrendLine.test.tsx", "an adopted or kept point is a diamond")
    passed(vitest, "StateTimeline.test.tsx", "the current state has a double ring and the word 'current'")
    # no component writes a colour into the markup: every mark is a class of the stylesheet
    for path in CHARTS.glob("*.tsx"):
        if ".test." in path.name:
            continue
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"(?<![\w-])(?:fill|stroke|color)=", text), path.name
        assert not re.search(r"#[0-9a-fA-F]{3,8}\b", text), path.name


def test_s1_the_geometry_is_computed_correctly(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "BarCompare.test.tsx", "a bar starts at the zero line and its length is proportional")
    passed(vitest, "BarCompare.test.tsx", "the whisker runs from the low to the high end of the interval")
    passed(vitest, "BarCompare.test.tsx", "the reference line sits at its value on the same scale")
    passed(vitest, "BarCompare.test.tsx", "a negative value is a bar to the left of the zero line")
    passed(vitest, "BarCompare.test.tsx", "a vertical bar grows upward from the zero line")
    passed(vitest, "TrendLine.test.tsx", "a higher value is drawn higher")
    passed(vitest, "TrendLine.test.tsx", "the 95% band follows the interval of each point")
    passed(vitest, "Meter.test.tsx", "the fill is the used share of the track")
    passed(vitest, "StageFlow.test.tsx", "is left to right, then wraps")
    passed(vitest, "LineageGraph.test.tsx", "draws data to release in order, top to bottom")
    passed(vitest, "BlueGreenDiagram.test.tsx", "the router sits above both slots")
    passed(vitest, "geometry.test.ts", "hatch segments stay inside the rectangle")


def test_s1_labels_are_cut_and_escaped(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "geometry.test.ts", "fitLabel keeps a short label and cuts a long one")
    passed(
        vitest,
        "BarCompare.test.tsx",
        "a long label is cut with an ellipsis, whole in its title and in the table",
    )
    passed(vitest, "BarCompare.test.tsx", "a label with markup is text")
    passed(vitest, "LineageGraph.test.tsx", "only an internal path is followed")


# ----------------------------------------------------------------------------- S2


@pytest.mark.parametrize(
    "case",
    [
        "BarCompare (horizontal)",
        "BarCompare (vertical)",
        "TrendLine",
        "Meter",
        "StageFlow",
        "LineageGraph",
        "BlueGreenDiagram",
        "StateTimeline",
    ],
)
def test_s2_a_value_that_was_not_measured_is_never_drawn_as_a_number(
    vitest: list[dict[str, str]], case: str
) -> None:
    passed(
        vitest,
        CONTRACT,
        f"chart rule set: {case} (c) never draws a value that was not measured or was refused as a number or a point",
    )
    passed(
        vitest,
        CONTRACT,
        f"chart rule set: {case} (f) says there is no data, and draws no table toggle, for an empty input",
    )


def test_s2_gaps_are_hatched_with_their_words_and_a_measured_zero_is_a_zero(
    vitest: list[dict[str, str]],
) -> None:
    passed(vitest, "BarCompare.test.tsx", "a gap has no bar, a hatched marker and its words")
    passed(vitest, "BarCompare.test.tsx", "only gaps: no bar, no number")
    passed(vitest, "BarCompare.test.tsx", "a measured 0 is a real zero")
    passed(vitest, "TrendLine.test.tsx", "the line is BROKEN at a gap and never crosses it")
    passed(vitest, "TrendLine.test.tsx", "every gap is listed with its words and reason")
    passed(vitest, "Meter.test.tsx", "a used value that was not measured: a hatched track, no fill, no share")
    passed(vitest, "Meter.test.tsx", "a refused limit is shown refused")
    passed(vitest, "Meter.test.tsx", "a limit of 0 (or less), or a negative used")
    passed(vitest, "StageFlow.test.tsx", "a stage with no recorded duration says so")
    passed(vitest, "BlueGreenDiagram.test.tsx", "a weight that was not measured is hatched with its reason")
    passed(vitest, "StateTimeline.test.tsx", "a transition with no time says 'time not recorded'")
    passed(vitest, "LineageGraph.test.tsx", "a node that is recorded:false, or only named by an edge")
    passed(vitest, "geometry.test.ts", "not measured and refused are gaps with their words and reason")
    passed(vitest, "geometry.test.ts", "a value that is not a finite number is a gap that says so")


def test_s2_the_adapters_do_not_invent_a_value(vitest: list[dict[str, str]]) -> None:
    for title in (
        "a measured number is a number, a measured 0 stays 0",
        "not measured and refused keep their state and the API's reason",
        "a measured WORD cannot go on an axis",
        "an interval needs the centre and both ends measured",
        "a metric the row does not carry is a gap with the reason not_recorded",
        "direction: maximize and minimize are words",
        "stages: the API's status one to one",
        "trials: one numbering for the x axis",
        "trials: a trial without a study number puts EVERY trial on the proposal numbering",
        "trials: pruned, running and cancelled trials are gaps",
        "the unit of the measures is printed",
        "different units are refused with a message that names them",
        "only measured numbers count",
        "a meter whose used and limit differ in unit says so",
    ):
        passed(vitest, "adapters.test.ts", title)


def test_s2_a_dev_value_selected_by_a_search_is_marked_optimistic(vitest: list[dict[str, str]]) -> None:
    passed(
        vitest, "BarCompare.test.tsx", "shows the explanation, the tag inside the picture, the description"
    )
    passed(vitest, "BarCompare.test.tsx", "shows none of it when the values are not selected dev values")
    passed(vitest, "BarCompare.test.tsx", "keeps the note in the table view too")
    passed(vitest, "ChartFrame.test.tsx", "the optimistic explanation is one sentence")
    frame = source("ChartFrame.tsx")
    assert '<InfoChip term="concept.optimistic_dev_value" />' in frame
    entries = json.loads(
        (CONSOLE / "src" / "glossary" / "entries" / "concepts.json").read_text(encoding="utf-8")
    )
    assert "concept.optimistic_dev_value" in entries


def test_s1_axis_labels_are_truthful_and_the_ticks_cannot_throw(vitest: list[dict[str, str]]) -> None:
    for title in (
        "0.8120 to 0.8125",
        "0.0002 to 0.0009",
        "-0.0005 to 0.0005",
        "0 to 0.0004",
        "an ordinary range keeps the console's number display",
        "no label is a plain decimal with four or more fraction digits",
        "one ulp apart, all equal, zero, huge and negative flat ranges",
        "very wide ranges",
        "a range that is not finite falls back to 0..1",
        "fuzz: 4000 random ranges",
        "the property also holds for narrow ranges around large numbers",
    ):
        passed(vitest, "geometry.test.ts", title)
    passed(vitest, "BarCompare.test.tsx", "two small bars (0.0002 and 0.0004)")
    passed(vitest, "BarCompare.test.tsx", "bars of -0.0005 and 0.0005")
    passed(vitest, "BarCompare.test.tsx", "vertical bars: the same labels, at the right heights")
    passed(vitest, "TrendLine.test.tsx", "a range narrower than the 3-decimal display")
    passed(vitest, "TrendLine.test.tsx", "two values one ulp apart do not throw")
    passed(vitest, "TrendLine.test.tsx", "equal huge values (1e20) and equal zeros do not throw either")


def test_s1_text_always_fits_its_place(vitest: list[dict[str, str]]) -> None:
    passed(
        vitest,
        "BarCompare.test.tsx",
        "stay inside the viewBox, right of every bar, and are never cut",
        at_least=4,
    )
    passed(vitest, "BarCompare.test.tsx", "a long number makes the value column wider and the plot narrower")
    passed(
        vitest, "BarCompare.test.tsx", "a value that is longer than any room is squeezed to it by textLength"
    )
    passed(vitest, "BarCompare.test.tsx", "vertical: a long value is printed small")
    passed(
        vitest,
        "BarCompare.test.tsx",
        "a gap marker stays inside the plot even when every measured value is negative",
    )
    passed(vitest, "BarCompare.test.tsx", "CJK labels are cut by their real width")
    passed(vitest, "TrendLine.test.tsx", "long tick labels get a wider left margin")
    for case in ("BarCompare (horizontal)", "BlueGreenDiagram", "StateTimeline", "Meter", "StageFlow"):
        passed(vitest, CONTRACT, f"chart rule set: {case} (g) cuts a long label")


def test_s2_a_chart_says_what_it_does_not_draw(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "BarCompare.test.tsx", "horizontal: a visible note in the picture")
    passed(vitest, "BarCompare.test.tsx", "vertical: a 'CI invalid' mark under the value")
    passed(vitest, "BarCompare.test.tsx", "only gaps: no bar, no number and NO axis")
    passed(
        vitest,
        "BarCompare.test.tsx",
        "a chart that cannot be drawn truthfully (units) says why and draws nothing",
    )
    passed(vitest, "BarCompare.test.tsx", "a measured value that is not a number is a 'not numeric' gap")
    passed(vitest, "TrendLine.test.tsx", "only gaps: no axis, no tick, a message")
    passed(vitest, "TrendLine.test.tsx", "a point whose interval does not hold its value")
    passed(vitest, "TrendLine.test.tsx", "a chart that cannot be drawn truthfully says why and draws nothing")
    passed(vitest, "Meter.test.tsx", "used and limit in different units: no share, no fill")
    passed(vitest, "Meter.test.tsx", "the table says the unit the picture prints")


def test_s1_a_very_long_series_is_thinned_in_the_picture_only(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "TrendLine.test.tsx", "100 000 points render without throwing")
    passed(vitest, "TrendLine.test.tsx", "the table of a thinned chart has every row")
    passed(vitest, "TrendLine.test.tsx", "thinning never lets a line pass over a missing value")
    passed(vitest, "TrendLine.test.tsx", "with more gaps than the cap")
    passed(vitest, "geometry.test.ts", "extentOf is a loop")


def test_s1_the_lineage_picture_is_not_interactive_and_its_links_are_a_list(
    vitest: list[dict[str, str]],
) -> None:
    passed(
        vitest,
        "LineageGraph.test.tsx",
        "the picture is not interactive (role=img): the links are a list under it",
    )
    passed(vitest, "LineageGraph.test.tsx", "no node with a link: no list at all")
    passed(vitest, "LineageGraph.test.tsx", "the picture and the table say the same about a node")
    for path in CHARTS.glob("LineageGraph.tsx"):
        text = strip_comments(path.read_text(encoding="utf-8"))
        # no link inside the drawing: the only MaybeLink is in the table and in the list under the picture
        assert text.count("<MaybeLink") == 2


def test_s2_blue_green_and_ab_are_separate_states(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "BlueGreenDiagram.test.tsx", "the A/B overlay is its own element with its own border")
    passed(
        vitest, "BlueGreenDiagram.test.tsx", "changing the A/B experiment does not change the Blue-Green part"
    )
    passed(vitest, "BlueGreenDiagram.test.tsx", "no A/B recorded says so")


# -------------------- the source: nothing draws around the rules


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*[\s\S]*?\*/", "", text)
    return re.sub(r"(?m)(?<![:\w])//[^\n]*", "", text)


def test_only_the_frame_draws_an_svg_so_no_component_skips_the_rules() -> None:
    svg_files = []
    for path in sorted(CHARTS.glob("*.tsx")):
        if ".test." in path.name:
            continue
        if re.search(r"<svg\b", strip_comments(path.read_text(encoding="utf-8"))):
            svg_files.append(path.name)
    assert svg_files == ["ChartFrame.tsx"]
    for component in COMPONENTS:
        text = strip_comments(source(f"{component}.tsx"))
        assert "<ChartFrame" in text, component
        assert re.search(r"\btable=\{", text), f"{component} gives the frame no table"
        assert re.search(r"\bdesc=\{", text), f"{component} gives the frame no description"
        assert re.search(r"\bterm=\{props\.term\}", text), f"{component} gives the frame no chip term"
    frame = strip_comments(source("ChartFrame.tsx"))
    assert 'role="img"' in frame and "aria-labelledby" in frame
    assert "<desc" in frame and '"charts.frame.show_table"' in frame
    assert re.search(r"<Tip id=\{titleId\}>", frame)


def test_the_value_of_a_measure_is_read_only_in_the_adapters() -> None:
    for path in sorted(CHARTS.glob("*.ts*")):
        if ".test." in path.name or path.name == "adapters.ts":
            continue
        text = strip_comments(path.read_text(encoding="utf-8"))
        assert not re.search(r"(?<!target)\.value\b", text), path.name
        # a property read (`measure.state`); a table key such as `state: "charts.dimension.state"` is not one
        code_only = re.sub(
            r'"[^"\n]*"|\'[^\'\n]*\'', '""', text
        )  # a message key such as "charts.dimension.state" is text
        assert not re.search(r"[\w\)\]]\.state\b", code_only), path.name
    adapters = strip_comments(source("adapters.ts"))
    assert "measuredNumber(" in adapters  # the guarded read of the value


# ----------------------------------------------------------------------------- the tests can fail


def copy_console(dest: Path) -> Path:
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


def break_source(copy: Path, rel: str, old: str, new: str) -> None:
    path = copy / "src" / "charts" / rel
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{rel}: the text to break is not there: {old!r}"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


# (label, file, text to break, replacement, the SPECIFIC tests that must fail: (test file, part of the test's name))
Named = tuple[str, str]
MUTATIONS: list[tuple[str, str, str, str, tuple[Named, ...]]] = [
    (
        "a gap is drawn as a point at 0",
        "types.ts",
        'return { kind: "gap", word: stateWord(t, datum.kind), reason: reasonOf(t, datum.reason) };',
        'return { kind: "point", amount: 0, interval: null, intervalInvalid: false };',
        (
            (CONTRACT, "BarCompare (horizontal) (c) never draws a value that was not measured"),
            ("BarCompare.test.tsx", "a gap has no bar, a hatched marker and its words"),
            ("geometry.test.ts", "not measured and refused are gaps with their words and reason"),
        ),
    ),
    (
        "a value that is not finite is drawn as a point",
        "types.ts",
        "if (!Number.isFinite(datum.amount)) {",
        "if (false) {",
        (("geometry.test.ts", "a value that is not a finite number is a gap that says so"),),
    ),
    (
        "the chart has no description",
        "ChartFrame.tsx",
        "<desc id={descId}>{desc}</desc>",
        "",
        ((CONTRACT, "BarCompare (horizontal) (a) has a title, a description, role=img"),),
    ),
    (
        "the table shows other numbers than the picture",
        "ui.tsx",
        "<Num value={plotted.amount} />",
        "<Num value={plotted.amount + 1} />",
        (
            (CONTRACT, "BarCompare (horizontal) (b) switches to the same values as an HTML table"),
            ("StageFlow.test.tsx", "durations are printed with the number display"),
        ),
    ),
    (
        "the optimistic mark is gone",
        "ChartFrame.tsx",
        "const optimistic = props.optimistic === true;",
        "const optimistic = false;",
        (("BarCompare.test.tsx", "shows the explanation, the tag inside the picture, the description"),),
    ),
    (
        "two statuses share a word",
        "StageFlow.tsx",
        'cache_hit: "charts.stage.word.cache_hit",',
        'cache_hit: "charts.stage.word.ran",',
        (("StageFlow.test.tsx", "every status has its own word"),),
    ),
    (
        "a number is printed raw",
        "ui.tsx",
        "return formatNumber(amount);",
        "return `${amount}`;",
        (
            (CONTRACT, "StageFlow (e) prints numbers through the format helpers"),
            ("Meter.test.tsx", "prints used, limit, share and unit through the number display"),
        ),
    ),
    (
        "the line runs through a gap",
        "TrendLine.tsx",
        'function isDrawn(entry: Entry): entry is DrawnEntry {\n  return entry.plotted.kind === "point";',
        "function isDrawn(entry: Entry): entry is DrawnEntry {\n  return true;",
        (("TrendLine.test.tsx", "the line is BROKEN at a gap and never crosses it"),),
    ),
    (
        "a thinned line passes over a gap",
        "TrendLine.tsx",
        "const lineRuns = thin(runs(entries, isDrawn));",
        "const lineRuns = [shownEntries.filter(isDrawn)];",
        (("TrendLine.test.tsx", "thinning never lets a line pass over a missing value"),),
    ),
    (
        "a long label is not cut",
        "geometry.ts",
        "if (textWidth(label, fontSize, bold) <= maxWidth) return { text: label, truncated: false };",
        "return { text: label, truncated: false };",
        (
            ("geometry.test.ts", "fitLabel keeps a short label and cuts a long one"),
            (
                "BarCompare.test.tsx",
                "a long label is cut with an ellipsis, whole in its title and in the table",
            ),
        ),
    ),
    (
        "CJK text is measured like Latin text",
        "geometry.ts",
        '    return 1;\n  }\n  if (ch === " ") return 0.32;',
        '    return 0.62;\n  }\n  if (ch === " ") return 0.32;',
        (
            ("geometry.test.ts", "fitLabel counts CJK and full-width characters as one em"),
            ("BarCompare.test.tsx", "CJK labels are cut by their real width"),
        ),
    ),
    (
        "a weight outside 0..100 is drawn as a bar",
        "BlueGreenDiagram.tsx",
        "plotted.amount < 0 || plotted.amount > 100",
        "false",
        (("BlueGreenDiagram.test.tsx", "a weight that was not measured is hatched with its reason"),),
    ),
    (
        "a link may leave the console",
        "ui.tsx",
        "return /^\\/(?!\\/)[^\\s\\\\]*$/.test(to) ? to : null;",
        "return to;",
        (("LineageGraph.test.tsx", "only an internal path is followed"),),
    ),
    (
        "the lineage links are lost (no list under the picture)",
        "LineageGraph.tsx",
        "{linked.length > 0 ? (",
        "{false ? (",
        (
            (
                "LineageGraph.test.tsx",
                "the picture is not interactive (role=img): the links are a list under it",
            ),
        ),
    ),
    (
        "the table of a node says another reference than the picture",
        "LineageGraph.tsx",
        '{!l.recorded ? notRecorded : l.node.ref === null || l.node.ref === undefined || l.node.ref === "" ? t("charts.lineage.no_reference") : l.node.ref}',
        "{l.node.ref ?? notRecorded}",
        (("LineageGraph.test.tsx", "the picture and the table say the same about a node"),),
    ),
    (
        "a used value that was not measured gets a fill",
        "Meter.tsx",
        'if (used.kind !== "point" || limit.kind !== "point") return { item, used, limit, share: null, condition: null };',
        'if (used.kind !== "point" || limit.kind !== "point") return { item, used, limit, share: 0, condition: "within" };',
        (
            ("Meter.test.tsx", "a used value that was not measured: a hatched track, no fill, no share"),
            (CONTRACT, "Meter (c) never draws a value that was not measured"),
        ),
    ),
    (
        "a meter ignores a unit conflict",
        "Meter.tsx",
        "if (item.unitConflict !== undefined) return",
        "if (false) return",
        (("Meter.test.tsx", "used and limit in different units: no share, no fill"),),
    ),
    (
        "A/B is drawn inside the Blue-Green slots (one state)",
        "BlueGreenDiagram.tsx",
        '<g data-part="ab" data-ab={ab === null ? "none" : "recorded"}>',
        '<g data-part="ab" data-slot="blue" data-ab={ab === null ? "none" : "recorded"}>',
        (("BlueGreenDiagram.test.tsx", "the A/B overlay is its own element with its own border"),),
    ),
    (
        "an event with no time gets a time",
        "StateTimeline.tsx",
        'return typeof event.at === "string" ? event.at.trim() !== "" : true;',
        "return true;",
        (("StateTimeline.test.tsx", "a transition with no time says 'time not recorded'"),),
    ),
    (
        "a stage with no duration says nothing",
        "StageFlow.tsx",
        '  return t("charts.stage.time_not_recorded");',
        '  return "";',
        (("StageFlow.test.tsx", "a stage with no recorded duration says so in the picture"),),
    ),
    (
        "the adapter turns a refused measure into a number",
        "adapters.ts",
        'return { kind: stateOf(measure) === "refused" ? "refused" : "not_measured", reason: measure.reason ?? null };',
        'return { kind: "measured", amount: 0 };',
        (("adapters.test.ts", "not measured and refused keep their state and the API's reason"),),
    ),
    (
        "a trial that did not complete is drawn from its measure",
        "adapters.ts",
        'if (trial.status === "complete") return datum;',
        "return datum;",
        (("adapters.test.ts", "trials: pruned, running and cancelled trials are gaps"),),
    ),
    (
        "values in different units share an axis",
        "adapters.ts",
        "if (units.length > 1) {",
        "if (false) {",
        (("adapters.test.ts", "different units are refused with a message that names them"),),
    ),
    (
        "the tick labels are always the 3-decimal display",
        "geometry.ts",
        "const labels = truthful ? shown : ks.map((k) => exactLabel(k * base, exp));",
        "const labels = shown;",
        (
            ("geometry.test.ts", "0.8120 to 0.8125"),
            ("geometry.test.ts", "0.0002 to 0.0009"),
            ("BarCompare.test.tsx", "two small bars (0.0002 and 0.0004)"),
            ("TrendLine.test.tsx", "a range narrower than the 3-decimal display"),
        ),
    ),
    (
        "the ticks may run away on an ulp-wide range",
        "geometry.ts",
        "if (hi - lo <= scale * 1e-9) {",
        "if (hi - lo <= 0) {",
        (("geometry.test.ts", "one ulp apart, all equal, zero, huge and negative flat ranges"),),
    ),
    (
        "the ticks stop covering the data",
        "geometry.ts",
        "let last = Math.max(first + 1, Math.ceil(hi / step));\n  while (decimal(last * base, exp) < hi) last += 1;",
        "let last = Math.max(first + 1, Math.floor(hi / step));",
        (("geometry.test.ts", "fuzz: 4000 random ranges"),),
    ),
    (
        "the whisker is drawn at the wrong place",
        "BarCompare.tsx",
        "<line x1={x(plotted.interval.low)} y1={cy} x2={x(plotted.interval.high)} y2={cy} data-whisker-line={item.id} />",
        "<line x1={x(plotted.interval.low) - 5} y1={cy} x2={x(plotted.interval.high)} y2={cy} data-whisker-line={item.id} />",
        (("BarCompare.test.tsx", "the whisker runs from the low to the high end of the interval"),),
    ),
    (
        "an invalid interval is accepted",
        "types.ts",
        "Number.isFinite(interval.low) && Number.isFinite(interval.high) && interval.low <= amount && amount <= interval.high",
        "true",
        (
            (
                "geometry.test.ts",
                "an interval that does not hold its value, or is not finite, is dropped and flagged",
            ),
            ("BarCompare.test.tsx", "horizontal: a visible note in the picture"),
        ),
    ),
    (
        "an invalid interval is dropped without a word in the picture",
        "BarCompare.tsx",
        '                      {t("charts.bar.interval_not_valid")}\n',
        "                      \n",
        (("BarCompare.test.tsx", "horizontal: a visible note in the picture"),),
    ),
    (
        "the direction words are swapped",
        "types.ts",
        'higher_is_better: "charts.direction.higher_is_better",\n  lower_is_better: "charts.direction.lower_is_better",',
        'higher_is_better: "charts.direction.lower_is_better",\n  lower_is_better: "charts.direction.higher_is_better",',
        (("BarCompare.test.tsx", "says which way better lies, in words"),),
    ),
    (
        "the table toggle does nothing",
        "ChartFrame.tsx",
        "setAsTable(!asTable);",
        "setAsTable(false);",
        (
            (CONTRACT, "BarCompare (horizontal) (b) switches to the same values as an HTML table"),
            ("ChartFrame.test.tsx", "the picture is the default; the toggle swaps it for the table"),
        ),
    ),
    (
        "every chart has the same ids",
        "ChartFrame.tsx",
        "const uid = useId();",
        'const uid = "chart";',
        (("ChartFrame.test.tsx", "two charts on one page have their own ids"),),
    ),
    (
        "the value column has a fixed width",
        "BarCompare.tsx",
        "const valueW = Math.min(MAX_VALUE_W, Math.max(MIN_VALUE_W, Math.ceil(needed) + 4));",
        "const valueW = MIN_VALUE_W;",
        (("BarCompare.test.tsx", "a long number makes the value column wider and the plot narrower"),),
    ),
    (
        "a measured value that does not fit is not squeezed",
        "geometry.ts",
        'return textWidth(text, fontSize, bold) <= avail ? {} : { textLength: avail, lengthAdjust: "spacingAndGlyphs" };',
        "return {};",
        (("BarCompare.test.tsx", "stay inside the viewBox, right of every bar, and are never cut"),),
    ),
    (
        "a gap marker is drawn at zero even at the plot's edge",
        "BarCompare.tsx",
        "x={Math.max(PLOT_X0, Math.min(zero, plotX1 - GAP_W))}",
        "x={zero}",
        (
            (
                "BarCompare.test.tsx",
                "a gap marker stays inside the plot even when every measured value is negative",
            ),
        ),
    ),
    (
        "an axis is invented when nothing is measured",
        "BarCompare.tsx",
        "if (!any) return null; // nothing measured: no axis is drawn (a scale would be invented)",
        "",
        (("BarCompare.test.tsx", "only gaps: no bar, no number and NO axis"),),
    ),
    (
        "a very long series is not thinned",
        "TrendLine.tsx",
        "const stride = Math.max(1, Math.ceil(n / MAX_DRAWN));",
        "const stride = 1;",
        (("TrendLine.test.tsx", "100 000 points render without throwing"),),
    ),
]


@pytest.mark.parametrize(
    ("label", "rel", "old", "new", "failing"),
    MUTATIONS,
    ids=[m[0] for m in MUTATIONS],
)
def test_the_tests_fail_when_the_charts_are_broken(
    tmp_path_factory: pytest.TempPathFactory,
    label: str,
    rel: str,
    old: str,
    new: str,
    failing: tuple[Named, ...],
) -> None:
    require_toolchain()
    copy = copy_console(tmp_path_factory.mktemp("y16-broken") / "console")
    break_source(copy, rel, old, new)
    report = run_vitest(copy, copy.parent / "report.json", TEST_FILES)
    assert report["exit_code"] != 0, f"{label}: the tests still pass on broken source"
    # each NAMED test of the rule must fail (not any test of the file)
    for file, title in failing:
        hits = [t for t in report["tests"] if t["file"] == file and title in t["name"]]
        assert hits, f"{label}: no test of {file} is named {title!r}"
        assert any(t["status"] == "failed" for t in hits), (
            f"{label}: the test {title!r} of {file} still passes on broken source"
        )
