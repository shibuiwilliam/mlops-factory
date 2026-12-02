"""Y12 mutation tests: a broken copy of the console must fail the checks (I03, ADR-0078 decision 2).

Moved verbatim out of `tests/unit/test_y12_formatting.py`.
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


FILES = [
    "src/format/number.test.ts",
    "src/format/datetime.test.ts",
    "src/format/components.test.tsx",
]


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


def break_source(copy: Path, rel: str, old: str, new: str) -> None:
    path = copy / "src" / "format" / rel
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{rel}: the text to break is not there: {old!r}"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


@pytest.mark.parametrize(
    ("label", "rel", "old", "new", "failing"),
    [
        (
            "a tie rounds down (half down instead of half away from zero)",
            "number.ts",
            'if (next !== "" && next >= "5")',
            'if (next !== "" && next > "5")',
            ("number.test.ts",),
        ),
        (
            "a tiny value shows as 0 (the non-zero value is hidden)",
            "number.ts",
            'const text = result.zeroed ? (parts.negative ? ">-0.001" : "<0.001") : result.rounded;',
            "const text = result.rounded;",
            ("number.test.ts", "components.test.tsx"),
        ),
        (
            "a string with an exponent (an id such as 12e5) is rounded like a number",
            "number.ts",
            'if (typeof value === "string" && !PLAIN_DECIMAL.test(value))',
            "if (false)",
            ("number.test.ts",),
        ),
        (
            "tiny parameters collapse to <0.001 again",
            "number.ts",
            "if (Number.isFinite(value) && value !== 0 && Math.abs(value) < 0.001) {",
            "if (false) {",
            ("number.test.ts", "components.test.tsx"),
        ),
        (
            "a numeric 0 is shown as 1970",
            "datetime.ts",
            "const MIN_EPOCH = 1_000_000_000;",
            "const MIN_EPOCH = 0;",
            ("datetime.test.ts", "components.test.tsx"),
        ),
        (
            "the zone is always an offset (no JST/EST)",
            "datetime.ts",
            "return abbreviation(seconds, timeZone) ?? offsetLabel(offsetMinutes);",
            "return offsetLabel(offsetMinutes);",
            ("datetime.test.ts",),
        ),
        (
            "a date gets a made-up midnight",
            "datetime.ts",
            'return { text: parsed.date, raw, kind: "date", iso: null };',
            'return { text: `${parsed.date} 00:00:00 (UTC)`, raw, kind: "date", iso: null };',
            ("datetime.test.ts", "components.test.tsx"),
        ),
        (
            "an unreadable value is shown as nothing",
            "datetime.ts",
            'text: t("format.time.invalid", { raw: shown })',
            'text: ""',
            ("datetime.test.ts", "components.test.tsx"),
        ),
    ],
)
def test_the_tests_fail_when_the_formatting_is_broken(
    tmp_path_factory: pytest.TempPathFactory,
    label: str,
    rel: str,
    old: str,
    new: str,
    failing: tuple[str, ...],
) -> None:
    require_toolchain()
    copy = copy_console(tmp_path_factory.mktemp("y12-broken") / "console")
    break_source(copy, rel, old, new)
    report = run_vitest(copy, copy.parent / "report.json", FILES)
    failed = {t["file"] for t in report["tests"] if t["status"] == "failed"}
    assert report["exit_code"] != 0, f"{label}: the tests still pass on broken source"
    assert failed & set(failing), f"{label}: expected a failure in {failing}, got {sorted(failed)}"
