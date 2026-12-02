"""Y30 mutation tests: a broken copy of the console must fail the checks (I03, ADR-0078 decision 2).

Moved verbatim out of `tests/unit/test_y30_chart_texts.py`.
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


FILE = "src/charts/charts.i18n.test.ts"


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
        timeout=420,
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


def copy_console(dest: Path) -> Path:
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


def edit(copy: Path, rel: str, old: str, new: str) -> None:
    path = copy / "src" / rel
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{rel}: the text to change is not there: {old!r}"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def failed_names(copy: Path, out: Path) -> list[str]:
    report = run_vitest(copy, out, [FILE])
    assert report["numFailedTests"] > 0 and report["exit_code"] != 0, "the broken copy still passes"
    return [t["name"] for t in report["tests"] if t["status"] == "failed"]


def test_an_english_text_put_back_into_a_chart_fails_the_scan(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    require_toolchain()
    copy = copy_console(tmp_path_factory.mktemp("y30-s1-restored") / "console")
    edit(
        copy,
        "charts/ChartFrame.tsx",
        '{asTable ? t("charts.frame.show_chart") : t("charts.frame.show_table")}',
        '{asTable ? "Show as chart" : "Show as table"}',
    )
    failed = failed_names(copy, tmp_path_factory.mktemp("y30-s1-restored-out") / "report.json")
    assert any("the scan of the chart sources is empty" in name for name in failed), failed

    placed = copy_console(tmp_path_factory.mktemp("y30-s1-restored-placed") / "console")
    edit(
        placed,
        "charts/placed/Budget.tsx",
        'title={t("charts.budget.title")}',
        'title="Budget: committed and held against its limit"',
    )
    failed = failed_names(placed, tmp_path_factory.mktemp("y30-s1-restored-placed-out") / "report.json")
    assert any("the scan of the chart sources is empty" in name for name in failed), failed


def test_a_key_missing_from_the_japanese_catalog_or_a_dropped_placeholder_is_caught(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    require_toolchain()
    missing = copy_console(tmp_path_factory.mktemp("y30-s1-missing") / "console")
    line = '  "charts.frame.show_table": "表で表示",\n'
    edit(missing, "i18n/messages/ja/charts.ts", line, "")
    failed = failed_names(missing, tmp_path_factory.mktemp("y30-s1-missing-out") / "report.json")
    assert any("exactly the same keys" in name for name in failed), failed
    env = offline_env(os.environ, sys.executable)
    compiled = subprocess.run(
        ["npx", "--no-install", "tsc", "--noEmit"],
        cwd=missing,
        env=env,
        capture_output=True,
        text=True,
        timeout=420,
        check=False,
    )
    assert compiled.returncode != 0 and "charts.frame.show_table" in compiled.stdout, compiled.stdout[-800:]

    dropped = copy_console(tmp_path_factory.mktemp("y30-s1-placeholder") / "console")
    edit(dropped, "i18n/messages/ja/charts.ts", "{n}項目", "項目")
    failed = failed_names(dropped, tmp_path_factory.mktemp("y30-s1-placeholder-out") / "report.json")
    assert any("same placeholders" in name for name in failed), failed

    english = copy_console(tmp_path_factory.mktemp("y30-s1-english") / "console")
    edit(
        english,
        "i18n/messages/ja/charts.ts",
        '"charts.frame.show_chart": "図で表示"',
        '"charts.frame.show_chart": "Show as chart"',
    )
    failed = failed_names(english, tmp_path_factory.mktemp("y30-s1-english-out") / "report.json")
    assert any("Japanese is Japanese" in name for name in failed), failed
