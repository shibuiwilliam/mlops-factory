"""Y25 mutation tests: a broken copy of the console must fail the checks (I03, ADR-0078 decision 2).

Moved verbatim out of `tests/unit/test_y25_part_texts.py`.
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


PARTS_TEST = "src/scope/parts.i18n.test.tsx"


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y25 tests need the frontend toolchain, not a skip: "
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
        timeout=600,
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


BREAKS = [
    (
        "a literal is written back into the pager",
        "components/Pager.tsx",
        '{t("components.pager.previous")}',
        "Previous",
        "the scan: no text is written into the sources of the parts",
    ),
    (
        "a sentence is written back into the scope bar",
        "scope/ScopeBar.tsx",
        '{t("scope.bar.detail")}',
        "This detail is addressed by its id and is not filtered by Project.",
        "the scan: no text is written into the sources of the parts",
    ),
    (
        "a Japanese message is left in English",
        "i18n/messages/ja/components.ts",
        '"components.pager.next": "次へ"',
        '"components.pager.next": "Next"',
        "the catalogs of the parts",
    ),
    (
        "a Japanese key is missing",
        "i18n/messages/ja/links.ts",
        '  "links.not_stopped": "停止していません",\n',
        "",
        "the catalogs of the parts",
    ),
    (
        "the freshness bar shows English whatever the language",
        "components/FreshnessBar.tsx",
        '{t("components.freshness.generated")}',
        '{t("components.freshness.generated").replace(/生成/, "generated")}',
        "FreshnessBar: a refresh that failed, a replay and a missing ledger",
    ),
]


@pytest.mark.parametrize(("label", "rel", "old", "new", "caught_by"), BREAKS, ids=[b[0] for b in BREAKS])
def test_s1_the_checks_fail_on_a_broken_copy(
    tmp_path_factory: pytest.TempPathFactory, label: str, rel: str, old: str, new: str, caught_by: str
) -> None:
    require_toolchain()
    copy = copy_console(tmp_path_factory.mktemp("y25-break") / "console")
    edit(copy, rel, old, new)
    report = run_vitest(copy, tmp_path_factory.mktemp("y25-break-out") / "report.json", [PARTS_TEST])
    failed = [t for t in report["tests"] if t["status"] == "failed" and caught_by in t["name"]]
    assert report["exit_code"] != 0 and failed, f"{label}: the parts' test did not fail ({caught_by!r})"
