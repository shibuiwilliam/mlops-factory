"""Y30-S2 (integration): every chart, rendered in English and in Japanese (ADR-0074 decision 2).

The Vitest file `console/src/charts/charts.i18n.render.test.tsx` renders each chart component and each
chart placed on a screen (`placed/*`) with data that reaches their texts (a gap that was not measured,
an interval that is not valid, a cap, an A/B experiment, a cycle in a lineage, a route that is not
placed ...), in `en` and in `ja`, the picture and the table it offers instead (after the toggle). It
runs here and is asserted BY NAME:

* `en` shows the English the charts always showed (a golden list written from the tests that existed
  before the texts moved to the catalog) and no Japanese; the existing chart tests, which render in the
  default language `en`, all pass with the expectations they had (the same Vitest run holds the whole
  `src/charts` directory);
* `ja` shows Japanese, holds no English sentence (three ASCII words in a row) outside a value or an
  identifier, and the numbers, the digests and the ledger's own state names read exactly as in `en`;
* a value that was not measured is a gap in the words of its language, never a 0 and never blank, in the
  picture and in the table; the toggle has the label of its language;
* every message of the `charts` area is asked for in both languages by some scenario (or is named with
  its reason), so a message nothing renders, or that a component fills wrongly, fails.

The charts need no backend of their own: they draw the answers the screens pass them, and the answers of
the real backend are recorded and replayed by `tests/integration/test_y17_chart_placement.py` (the
placed charts on the real answers, in `en`). Here the data are the typed fixtures of the console, which
the type check ties to the backend's OpenAPI document.

The run is not vacuous: the same Vitest file FAILS on COPIES of the source broken in three ways (a
Japanese message left in English, a chart that writes its English text again, a "not measured" that
reads "0").

Without Node or `console/node_modules` these tests FAIL with that message (never skip)."""

from __future__ import annotations

import json
import os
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
RENDER = "src/charts/charts.i18n.render.test.tsx"
CHARTS_DIR = "src/charts"


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y30 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def run_vitest(cwd: Path, out: Path, files: list[str]) -> dict[str, Any]:
    env = offline_env(os.environ, sys.executable)
    for name in ("Y04_LIVE_FIXTURES", "Y15_LIVE_FIXTURES", "Y24_LIVE_FIXTURES"):
        env.pop(name, None)
    run = subprocess.run(
        ["npx", "--no-install", "vitest", "run", "--reporter=json", f"--outputFile={out}", *files],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=480,
        check=False,
    )
    assert out.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-800:]}"
    report = json.loads(out.read_text(encoding="utf-8"))
    report["exit_code"] = run.returncode
    report["tests"] = [
        {"file": Path(s["name"]).name, "name": t["fullName"], "status": t["status"]}
        for s in report["testResults"]
        for t in s["assertionResults"]
    ]
    return report


@pytest.fixture(scope="module")
def vitest(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, str]]:
    """The whole `src/charts` directory in Vitest (the render test and the tests that existed), run once."""
    require_toolchain()
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    cache = shared / "y30-s2-vitest-result.json"
    with FileLock(str(shared / "y30-s2-vitest.lock"), timeout=900):
        if not cache.is_file():
            report = run_vitest(CONSOLE, tmp_path_factory.mktemp("y30-s2") / "report.json", [CHARTS_DIR])
            assert report["numFailedTests"] == 0, [t for t in report["tests"] if t["status"] == "failed"][:5]
            assert report["exit_code"] == 0
            cache.write_text(json.dumps(report["tests"]), encoding="utf-8")
    loaded = json.loads(cache.read_text(encoding="utf-8"))
    assert isinstance(loaded, list)
    return loaded


def named(tests: list[dict[str, str]], file: str, title: str, *, at_least: int = 1) -> list[dict[str, str]]:
    hits = [t for t in tests if t["file"] == file and title in t["name"]]
    assert len(hits) >= at_least, f"{file}: expected {at_least}+ test(s) named {title!r}, found {len(hits)}"
    bad = [t for t in hits if t["status"] != "passed"]
    assert bad == [], f"{file}: {title!r} did not pass: {bad}"
    return hits


RENDER_FILE = "charts.i18n.render.test.tsx"

# one (a prefix of the) title per scenario of the render test: each runs once in `en` and once in `ja`
SCENARIOS = [
    "BarCompare, horizontal: roles, gaps",
    "BarCompare, vertical, and a vertical chart with too many bars",
    "BarCompare with one item, and with nothing measured",
    "ChartFrame: no data (with and without a text) and not drawn",
    "Meter: every condition, a held amount, gaps, a unit conflict, no unit",
    "StageFlow: every status, a duration that is a gap",
    "StateTimeline: with and without a time, the current state, a note",
    "LineageGraph: kinds, a node that is not recorded",
    "TrendLine: kept points, gaps, an interval that is not valid",
    "TrendLine thinned: more points than the picture draws",
    "BlueGreenDiagram: both slots, the A/B experiment with its arms",
    "BlueGreenDiagram: nothing recorded",
    "placed: the budget (ledger and overview)",
    "placed: jobs by state",
    "placed: drift evidence, latency and the loop counters",
    "placed: the trials of a search",
    "placed: the routes (current and retained",
    "placed: the lineage of a candidate",
    "the plural and the rare forms",
]


def test_every_chart_shows_the_english_it_always_showed_and_no_japanese(vitest: list[dict[str, str]]) -> None:
    for scenario in SCENARIOS:
        hits = named(vitest, RENDER_FILE, f"{scenario}", at_least=2)
        english = [t for t in hits if "en: shows the English the charts always showed" in t["name"]]
        assert len(english) == 1, (scenario, [t["name"] for t in hits])
    # the tests that existed before the texts moved (they render in `en`) pass as they were
    for file, title in [
        ("ChartFrame.test.tsx", "the picture is the default; the toggle swaps it for the table"),
        ("BarCompare.test.tsx", "a gap has no bar, a hatched marker and its words"),
        ("Meter.test.tsx", "a refused limit is shown refused"),
        ("StageFlow.test.tsx", "a stage with no recorded duration says so"),
        ("StateTimeline.test.tsx", "a transition with no time says 'time not recorded'"),
        ("LineageGraph.test.tsx", "a node that is recorded:false, or only named by an edge"),
        ("TrendLine.test.tsx", "every gap is listed with its words and reason"),
        ("BlueGreenDiagram.test.tsx", "a weight that was not measured is hatched with its reason"),
        ("adapters.test.ts", "adapters never invent a value"),
        ("placed.test.tsx", "the lineage of a candidate"),
        ("reviewFixes.test.tsx", "the words of the record are on the screen"),
        ("placement.test.tsx", "the assigned charts are drawn, switch to their table"),
    ]:
        named(vitest, file, title)


def test_every_chart_in_japanese_has_no_english_sentence_and_the_same_values(
    vitest: list[dict[str, str]],
) -> None:
    for scenario in SCENARIOS:
        hits = named(vitest, RENDER_FILE, f"{scenario}", at_least=2)
        japanese = [
            t
            for t in hits
            if "ja: shows Japanese, no English sentence outside a value or an identifier" in t["name"]
        ]
        assert len(japanese) == 1, (scenario, [t["name"] for t in hits])


def test_a_value_that_was_not_measured_is_a_gap_in_the_words_of_its_language(
    vitest: list[dict[str, str]],
) -> None:
    named(
        vitest,
        RENDER_FILE,
        "a value that was not measured is a gap in the words of the language, never a 0 and never blank",
    )
    named(vitest, RENDER_FILE, "the optimistic note and tag are the catalog's, in both languages")
    named(
        vitest,
        RENDER_FILE,
        "the toggle swaps the picture for the table in both languages, with the label of its language",
    )


def test_every_message_of_the_charts_is_asked_for_in_both_languages(vitest: list[dict[str, str]]) -> None:
    named(vitest, RENDER_FILE, "every message of the charts area is asked for in English and in Japanese")


def test_the_run_covers_the_whole_charts_directory_and_nothing_was_skipped(
    vitest: list[dict[str, str]],
) -> None:
    files = {t["file"] for t in vitest}
    assert {
        "charts.i18n.render.test.tsx",
        "charts.i18n.test.ts",
        "BarCompare.test.tsx",
        "Meter.test.tsx",
        "StageFlow.test.tsx",
        "StateTimeline.test.tsx",
        "LineageGraph.test.tsx",
        "TrendLine.test.tsx",
        "BlueGreenDiagram.test.tsx",
        "ChartFrame.test.tsx",
        "adapters.test.ts",
        "placement.test.tsx",
    } <= files, sorted(files)
    assert [t for t in vitest if t["status"] not in {"passed"}] == []
    assert len(vitest) >= 380, len(vitest)


# ----------------------------------------------------------------------------- the checks are not vacuous


def copy_console(dest: Path) -> Path:
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


def edit(copy: Path, rel: str, old: str, new: str) -> None:
    path = copy / "src" / rel
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{rel}: the text to change is not there: {old!r}"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def failed_in_render(copy: Path, out: Path) -> list[str]:
    report = run_vitest(copy, out, [RENDER])
    assert report["numFailedTests"] > 0 and report["exit_code"] != 0, "the broken copy still passes"
    return [t["name"] for t in report["tests"] if t["status"] == "failed"]


def test_a_japanese_message_left_in_english_fails_the_japanese_render(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    require_toolchain()
    copy = copy_console(tmp_path_factory.mktemp("y30-s2-english") / "console")
    edit(
        copy,
        "i18n/messages/ja/charts.ts",
        '"charts.bar.nothing_to_draw": "棒として',
        '"charts.bar.nothing_to_draw": "Nothing to draw as bars: no value is measured, so no axis is drawn.",'
        ' "charts.zz_unused": "棒として',
    )
    failed = failed_in_render(copy, tmp_path_factory.mktemp("y30-s2-english-out") / "report.json")
    assert any("BarCompare with one item" in name and "ja:" in name for name in failed), failed


def test_a_chart_that_writes_its_english_again_fails_the_japanese_render(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    require_toolchain()
    copy = copy_console(tmp_path_factory.mktemp("y30-s2-literal") / "console")
    sentence = (
        "Check: succeeded or ran. Two squares: cache hit. Cross: failed. Triangle: running. "
        "Empty circle: pending. Slash: cancelled. Question mark: not recorded."
    )
    edit(copy, "charts/StageFlow.tsx", '{t("charts.stage.key")}', '{"' + sentence + '"}')
    failed = failed_in_render(copy, tmp_path_factory.mktemp("y30-s2-literal-out") / "report.json")
    assert any("StageFlow: every status" in name and "ja:" in name for name in failed), failed


def test_a_not_measured_that_reads_as_zero_fails(tmp_path_factory: pytest.TempPathFactory) -> None:
    require_toolchain()
    copy = copy_console(tmp_path_factory.mktemp("y30-s2-zero") / "console")
    edit(
        copy,
        "i18n/messages/ja/charts.ts",
        '"charts.word.not_measured": "未測定"',
        '"charts.word.not_measured": "0"',
    )
    failed = failed_in_render(copy, tmp_path_factory.mktemp("y30-s2-zero-out") / "report.json")
    assert any("a value that was not measured is a gap" in name for name in failed), failed
