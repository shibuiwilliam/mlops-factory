"""Y13 mutation tests: a broken copy of the console must fail the checks (I03, ADR-0078 decision 2).

Moved verbatim out of `tests/unit/test_y13_info_chips.py`.
Each test copies the console (its `node_modules` linked, not copied), breaks one source in the copy and
runs the console tool (Vitest, the type check, lint or the console check) that must then fail. They are
slow, so they have their own file: a feature verify runs them when its task owns this file, and the
regression runs them all. Test names, parameters and ids are unchanged; the helpers and constants they
need are copied here (pytest's importlib mode: no shared test package). Without Node or
`console/node_modules` they FAIL with the reason (never skip), as in the source file.
"""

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


COVERAGE_FILE = "src/chipCoverage.test.tsx"


CHIP_FILE = "src/components/InfoChip.test.tsx"


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y13 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def run_vitest(cwd: Path, out: Path, files: list[str]) -> dict[str, Any]:
    env = offline_env(os.environ, sys.executable)
    for name in ("Y04_LIVE_FIXTURES", "Y09_LIVE_FIXTURES", "Y22_LIVE_FIXTURES"):
        env.pop(name, None)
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


def _copy_console(dest: Path) -> Path:
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


ESCAPE_IGNORED = (
    "components/InfoChip.tsx",
    'if (event.key !== "Escape") return;',
    'if (event.key !== "F13") return;',
)


NO_DESCRIBEDBY = (
    "components/InfoChip.tsx",
    '{ "aria-controls": popoverId, "aria-describedby": popoverId }',
    '{ "aria-controls": popoverId }',
)


OPENS_ON_HOVER = (
    "components/InfoChip.tsx",
    "aria-expanded={open}",
    "aria-expanded={open}\n        onMouseEnter={() => {\n          setOpenChip(uid);\n        }}",
)


OUTSIDE_IGNORED = (
    "components/InfoChip.tsx",
    'document.addEventListener("pointerdown", onOutside);',
    "",
)


NO_SOURCE_LINE = (
    "components/InfoChip.tsx",
    '        <span className="info-key">{t("chip.key.source")}</span> '
    '<code>{entry.source.doc}</code> {t("chip.quote_open")}\n'
    '        <span data-i18n-skip="true">{entry.source.heading}</span>\n'
    '        {t("chip.quote_close")}\n',
    "",
)


NO_FOCUS_RETURN = ("components/InfoChip.tsx", "      button.current?.focus();\n", "")


COLUMN_WITHOUT_CHIP = ("components/Col.tsx", "      <InfoChip term={term} />\n", "")


BADGE_WITHOUT_CHIP = (
    "components/StatusBadge.tsx",
    '      <NameChip kind="word" name={word} />\n',
    "",
)


HEADING_WITHOUT_CHIP = ("components/Heading.tsx", "      <InfoChip term={term} />\n", "")


FACT_WITHOUT_CHIP = ("components/Fact.tsx", "        <InfoChip term={term} />\n", "")


METRIC_WITHOUT_CHIP = (
    "components/MeasureValue.tsx",
    '{chips ? <NameChip kind="metric" name={measure.metric} /> : null}{" "}',
    '{" "}',
)


CONFIRM_WITHOUT_CHIP = (
    "components/ActionPanel.tsx",
    '          <p className="hint" data-operation-chip="true">\n'
    '            {t("components.action.chip_lead")}\n'
    "            <InfoChip term={term} />\n"
    "          </p>\n",
    "",
)


KILL_BANNER_WITHOUT_CHIP = (
    "components/KillSwitchBanner.tsx",
    '      <span className="killswitch-chip">\n'
    '        <InfoChip term="concept.kill_switch" />\n'
    "      </span>\n",
    "",
)


PAGER_WITHOUT_CHIP = ("components/Pager.tsx", '      <InfoChip term="control.paging" />\n', "")


FILTER_LABEL_WITHOUT_CHIP = ("views/Candidates.tsx", '      <InfoChip term="control.case_filter" />\n', "")


DIMENSION_LABEL_UNMARKED = (
    "components/RowsTable.tsx",
    '<dt {...(isBlank(name) ? {} : legendMark(inLegend, termId("dimension", name)))}>',
    "<dt>",
)


STATE_BADGE_WITHOUT_CHIP = (
    "components/StateBadge.tsx",
    '      {chip ? <NameChip kind="state" name={state} /> : null}\n',
    "",
)


STATE_BADGE_UNMARKED = (
    "components/StateBadge.tsx",
    '        {...legendMark(inLegend && chip, termId("state", state))}\n',
    "",
)


FOCUS_AWAY_IGNORED = ("components/InfoChip.tsx", '    document.addEventListener("focusin", onOutside);\n', "")


LEGEND_CHIP_MISSING = ("components/InfoChip.tsx", "          <LegendChip scope={scope} />\n", "")


CELL_CHIPS_BACK = ("components/InfoChip.tsx", "  if (inLegend) return null;\n", "")


NOTHING_ANNOUNCED = (
    "components/InfoChip.tsx",
    '  announced = next === null ? "" : said;\n',
    '  announced = "";\n',
)


LEGEND_LISTS_NOTHING = ("components/InfoChip.tsx", '"[data-legend]"', '"[data-no-legend]"')


@pytest.mark.parametrize(
    ("old_new", "test_file", "must_fail"),
    [
        (ESCAPE_IGNORED, CHIP_FILE, "closes on Escape and puts the focus back on its button"),
        (NO_FOCUS_RETURN, CHIP_FILE, "closes on Escape and puts the focus back on its button"),
        (NO_DESCRIBEDBY, CHIP_FILE, "opens on a press"),
        (OPENS_ON_HOVER, CHIP_FILE, "is never opened by hover or focus alone"),
        (OUTSIDE_IGNORED, CHIP_FILE, "closes when a press lands outside it"),
        (NO_SOURCE_LINE, CHIP_FILE, "shows exactly what the glossary holds"),
        (COLUMN_WITHOUT_CHIP, COVERAGE_FILE, "Overview ("),
        (BADGE_WITHOUT_CHIP, COVERAGE_FILE, "Pipelines ("),
        (HEADING_WITHOUT_CHIP, COVERAGE_FILE, "Overview ("),
        (FACT_WITHOUT_CHIP, COVERAGE_FILE, "Candidate detail"),
        (METRIC_WITHOUT_CHIP, COVERAGE_FILE, "Cases ("),
        (CONFIRM_WITHOUT_CHIP, COVERAGE_FILE, "a confirmation open on every panel"),
        (KILL_BANNER_WITHOUT_CHIP, COVERAGE_FILE, "Overview ("),
        (PAGER_WITHOUT_CHIP, COVERAGE_FILE, "Ledger ("),
        (FILTER_LABEL_WITHOUT_CHIP, COVERAGE_FILE, "Models ("),
        (DIMENSION_LABEL_UNMARKED, COVERAGE_FILE, "Inference ("),
        (STATE_BADGE_WITHOUT_CHIP, COVERAGE_FILE, "Overview ("),
        (STATE_BADGE_UNMARKED, COVERAGE_FILE, "Inference ("),
        (FOCUS_AWAY_IGNORED, CHIP_FILE, "closes when the keyboard focus moves away from it"),
        (LEGEND_CHIP_MISSING, COVERAGE_FILE, "Inference ("),
        (CELL_CHIPS_BACK, COVERAGE_FILE, "rows add no tab stop"),
        (NOTHING_ANNOUNCED, CHIP_FILE, "announces the explanation in a polite status region"),
        (LEGEND_LISTS_NOTHING, CHIP_FILE, "lists what the table's marked cells say"),
    ],
    ids=[
        "escape-ignored",
        "focus-not-returned",
        "no-aria-describedby",
        "opens-on-hover",
        "outside-press-ignored",
        "no-source-line",
        "column-without-a-chip",
        "badge-without-a-chip",
        "heading-without-a-chip",
        "fact-without-a-chip",
        "metric-name-without-a-chip",
        "confirmation-without-an-operation-chip",
        "kill-switch-banner-without-a-chip",
        "pager-label-without-a-chip",
        "filter-label-without-a-chip",
        "dimension-label-unmarked-in-a-table",
        "state-badge-without-a-chip",
        "state-badge-unmarked-in-a-table",
        "focus-moving-away-ignored",
        "legend-chip-missing",
        "a-chip-in-every-cell-again",
        "nothing-announced",
        "legend-lists-nothing",
    ],
)
def test_the_vitest_checks_fail_on_a_source_broken_in_that_way(
    tmp_path: Path, old_new: tuple[str, str, str], test_file: str, must_fail: str
) -> None:
    require_toolchain()
    rel, old, new = old_new
    copy = _copy_console(tmp_path / "console")
    path = copy / "src" / rel
    text = path.read_text(encoding="utf-8")
    assert old in text, f"the mutation point is gone from {rel}: update this test with the source"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    report = run_vitest(copy, tmp_path / "report.json", [test_file])
    failed = [t["name"] for t in report["tests"] if t["status"] == "failed"]
    assert report["exit_code"] != 0
    assert any(must_fail in name for name in failed), (must_fail, failed[:6])


def test_the_screens_check_fails_when_an_entry_the_screens_use_is_deleted(tmp_path: Path) -> None:
    """A glossary that lost the entry of a term a screen uses: the chip says 'no entry', the check fails."""
    require_toolchain()
    copy = _copy_console(tmp_path / "console")
    metrics = copy / "src" / "glossary" / "entries" / "metrics.json"
    data = json.loads(metrics.read_text(encoding="utf-8"))
    assert "metric.profile" in data
    del data["metric.profile"]
    metrics.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    report = run_vitest(copy, tmp_path / "report.json", [COVERAGE_FILE])
    failed = [t["name"] for t in report["tests"] if t["status"] == "failed"]
    assert report["exit_code"] != 0
    assert any("Overview (" in name for name in failed), failed[:6]
