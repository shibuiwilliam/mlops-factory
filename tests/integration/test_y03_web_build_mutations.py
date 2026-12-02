"""Y03 mutation tests: a broken copy of the console must fail the checks (I03, ADR-0078 decision 2).

Moved verbatim out of `tests/integration/test_y03_web_build.py`.
Each test copies the console (its `node_modules` linked, not copied), breaks one source in the copy and
runs the console tool (Vitest, the type check, lint or the console check) that must then fail. They are
slow, so they have their own file: a feature verify runs them when its task owns this file, and the
regression runs them all. Test names, parameters and ids are unchanged; the helpers and constants they
need are copied here (pytest's importlib mode: no shared test package). Without Node or
`console/node_modules` they FAIL with the reason (never skip), as in the source file.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from mlops_factory.console.webcheck import (
    run_console_check,
)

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
        "Y03 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def sources_copy(dest: Path, *, with_modules: bool) -> Path:
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    if with_modules:
        (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


def no_registry_env() -> dict[str, str]:
    """The process environment with a registry and proxies that cannot be reached: any network use fails."""
    env = dict(os.environ)
    env["npm_config_registry"] = "http://127.0.0.1:9/"
    env["HTTP_PROXY"] = env["HTTPS_PROXY"] = "http://127.0.0.1:9"
    return env


def test_a_failing_step_fails_the_check_and_the_later_steps_are_not_run(tmp_path: Path) -> None:
    require_toolchain()
    copy = sources_copy(tmp_path / "console", with_modules=True)
    (copy / "src" / "broken.ts").write_text("export const n: number = 'not a number';\n", encoding="utf-8")
    report = run_console_check(copy, env=no_registry_env(), timeout_s=300)
    assert not report.ok and report.reason == "check_failed" and report.exit_code == 1
    status = {s.name: s.status for s in report.steps}
    assert status == {
        "typecheck": "failed",
        "lint": "not_run",
        "test": "not_run",
        "build": "not_run",
        "check:api": "not_run",
        "dist": "not_run",
    }
    failed = report.steps[0]
    assert failed.exit_code not in (0, None) and "broken.ts" in failed.tail
    assert not (copy / "dist").exists(), "a failed check must not leave a bundle that looks built"
