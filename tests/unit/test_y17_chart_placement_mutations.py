"""Y17 mutation tests: a broken copy of the console must fail the checks (I03, ADR-0078 decision 2).

Moved verbatim out of `tests/unit/test_y17_chart_placement.py`.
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
