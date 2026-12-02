"""Y16 mutation tests: a broken copy of the console must fail the checks (I03, ADR-0078 decision 2).

Moved verbatim out of `tests/unit/test_y16_charts.py`.
Each test copies the console (its `node_modules` linked, not copied), breaks one source in the copy and
runs the console tool (Vitest, the type check, lint or the console check) that must then fail. They are
slow, so they have their own file: a feature verify runs them when its task owns this file, and the
regression runs them all. Test names, parameters and ids are unchanged; the helpers and constants they
need are copied here (pytest's importlib mode: no shared test package). Without Node or
`console/node_modules` they FAIL with the reason (never skip), as in the source file.
"""


# ruff: noqa: E501  (the mutation table holds long lines of TypeScript source, which must match exactly)

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.console.webcheck import offline_env

ROOT = Path(__file__).resolve().parents[2]


CONSOLE = ROOT / "console"


CHARTS = CONSOLE / "src" / "charts"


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
