"""Y30 mutation tests: a broken copy of the console must fail the checks (I03, ADR-0078 decision 2).

Moved verbatim out of `tests/integration/test_y30_chart_texts.py`.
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


RENDER = "src/charts/charts.i18n.render.test.tsx"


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
