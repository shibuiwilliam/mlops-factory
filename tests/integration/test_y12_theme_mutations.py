"""Y12 mutation tests: a broken copy of the console must fail the checks (I03, ADR-0078 decision 2).

Moved verbatim out of `tests/integration/test_y12_theme.py`.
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


SCREENS_FILE = "src/format/screens.test.tsx"


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y12 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def no_registry_env() -> dict[str, str]:
    env = dict(offline_env(os.environ, sys.executable))
    env["npm_config_registry"] = "http://127.0.0.1:9/"
    env["HTTP_PROXY"] = env["HTTPS_PROXY"] = "http://127.0.0.1:9"
    env.pop("Y04_LIVE_FIXTURES", None)
    env.pop("Y09_LIVE_FIXTURES", None)
    return env


def run_vitest(cwd: Path, out: Path, files: list[str]) -> dict[str, Any]:
    run = subprocess.run(
        ["npx", "--no-install", "vitest", "run", "--reporter=json", f"--outputFile={out}", *files],
        cwd=cwd,
        env=no_registry_env(),
        capture_output=True,
        text=True,
        timeout=300,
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


@pytest.mark.parametrize(
    ("label", "rel", "old", "new"),
    [
        (
            "the number display returns the raw value",
            "format/number.ts",
            'const text = result.zeroed ? (parts.negative ? ">-0.001" : "<0.001") : result.rounded;',
            "const text = raw;",
        ),
        (
            "the time component shows the raw text",
            "format/Time.tsx",
            "  const shown = describeDateTime(value, { t });",
            "  const shown = { ...describeDateTime(value, { t }), text: String(value) };",
        ),
        (
            "a measure of the unit time skips the formatter",
            "components/measure.ts",
            'export const TIME_UNIT = "time";',
            'export const TIME_UNIT = "no-such-unit";',
        ),
        (
            "a row dimension is printed raw (the time-valued ones included)",
            "components/RowsTable.tsx",
            "isTimeDimension(name, value) ? (",
            "false ? (",
        ),
        (
            "the search screen rounds tiny parameters to <0.001 again",
            "format/number.ts",
            "if (Number.isFinite(value) && value !== 0 && Math.abs(value) < 0.001) {",
            "if (false) {",
        ),
        (
            "the freshness bar shows the raw ISO text of the answer",
            "components/FreshnessBar.tsx",
            '{t("components.freshness.generated")} <Time value={data.generated_at} />',
            '{t("components.freshness.generated")} {data.generated_at}',
        ),
    ],
)
def test_the_screen_scan_fails_when_a_screen_shows_the_raw_value(
    tmp_path_factory: pytest.TempPathFactory, label: str, rel: str, old: str, new: str
) -> None:
    require_toolchain()
    copy = copy_console(tmp_path_factory.mktemp("y12-broken") / "console")
    path = copy / "src" / rel
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{rel}: the text to break is not there: {old!r}"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    report = run_vitest(copy, copy.parent / "report.json", [SCREENS_FILE])
    failed = [t for t in report["tests"] if t["status"] == "failed"]
    assert report["exit_code"] != 0 and failed, f"{label}: the screen scan still passes on broken source"
