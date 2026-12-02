"""Y22 mutation tests: a broken copy of the console must fail the checks (I03, ADR-0078 decision 2).

Moved verbatim out of `tests/unit/test_y22_console_open_ui.py`.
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


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y22 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def run_vitest(cwd: Path, out: Path, files: list[str]) -> dict[str, Any]:
    env = offline_env(os.environ, sys.executable)
    env.pop("Y04_LIVE_FIXTURES", None)
    env.pop("Y22_LIVE_FIXTURES", None)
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


def _copy_console(dest: Path) -> Path:
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


TOKEN_FIELD = (
    '<p className="hint" data-runs-as="true">',
    '<input type="password" aria-label="Your actor token" /><p className="hint" data-runs-as="true">',
)


SEND_WITHOUT_CONFIRMATION = (
    "onClick={goConfirm}",
    "onClick={() => { acting.mutate({ v: values, rid: newRequestId(tag) }); }}",
)


CLOSABLE_BAR = (
    "        {refresh}\n      </>,\n    );\n  }\n  return status(",
    '        {refresh}\n        <button type="button">Dismiss</button>\n'
    "      </>,\n    );\n  }\n  return status(",
)


ARMED_AT_ONCE = (
    '    setReady(false);\n    setPhase("confirm");',
    '    setReady(true);\n    setPhase("confirm");',
)


OUTCOME_NOT_KEPT = (
    "      onOutcome?.({ title, result });\n",
    "",
)


PERMIT_BUTTON = (
    '        <PagedRowsPanel\n          id="ops-permit-list"',
    '        <button type="button">Issue a permit</button>\n'
    '        <PagedRowsPanel\n          id="ops-permit-list"',
)


@pytest.mark.parametrize(
    ("rel", "old_new", "test_file", "must_fail"),
    [
        (
            "components/ActionPanel.tsx",
            TOKEN_FIELD,
            "src/components/ActionPanel.test.tsx",
            "there is no token field",
        ),
        (
            "components/ActionPanel.tsx",
            SEND_WITHOUT_CONFIRMATION,
            "src/components/ActionPanel.test.tsx",
            "sends nothing before the confirmation",
        ),
        (
            "components/OperationsBar.tsx",
            CLOSABLE_BAR,
            "src/App.test.tsx",
            "cannot be dismissed",
        ),
        (
            "components/ActionPanel.tsx",
            ARMED_AT_ONCE,
            "src/components/ActionPanel.test.tsx",
            "a click right after the step opens does not send",
        ),
        (
            "components/ActionPanel.tsx",
            OUTCOME_NOT_KEPT,
            "src/views/Operations.test.tsx",
            "a successful Stop leaves its result on screen",
        ),
        (
            "views/Operations.tsx",
            PERMIT_BUTTON,
            "src/views/Operations.test.tsx",
            "has no control to issue, preview or revoke a permit",
        ),
    ],
    ids=[
        "a-token-field",
        "a-send-without-the-confirmation",
        "a-closable-bar",
        "a-confirm-button-armed-at-once",
        "an-outcome-that-is-not-kept",
        "a-permit-control",
    ],
)
def test_the_vitest_checks_fail_on_a_source_broken_in_that_way(
    tmp_path: Path, rel: str, old_new: tuple[str, str], test_file: str, must_fail: str
) -> None:
    require_toolchain()
    copy = _copy_console(tmp_path / "console")
    path = copy / "src" / rel
    text = path.read_text(encoding="utf-8")
    old, new = old_new
    assert old in text, f"the mutation point is gone from {rel}: update this test with the source"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    report = run_vitest(copy, tmp_path / "report.json", [test_file])
    failed = [t["name"] for t in report["tests"] if t["status"] == "failed"]
    assert report["exit_code"] != 0
    assert any(must_fail in name for name in failed), (must_fail, failed[:6])
