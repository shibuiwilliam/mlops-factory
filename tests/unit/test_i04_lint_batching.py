"""I04-S1 and I04-S2: the lint fragments are linted in one run, and the Vitest exclusion runs Vitest once
(ADR-0078 decision 2, cause 2).

`tests/unit/test_y03_web_scaffold.py` used to make a fresh console copy and run `npm run lint` (eslint over
the whole copy) once per lint fragment (13 runs), and to run the whole Vitest suite twice to show that the
Playwright specs in `console/e2e` are excluded. Now the fragments are written into one copy, each into its
own file, next to a clean control, and linted once per session with the JSON formatter; the exclusion is
checked with one `npm run test` filtered to a failing unit test and `e2e/`.

S1 (per-fragment verdicts and the controls are kept): the Y03 module itself is loaded and its lint test and
helpers are run on eslint reports in the shape eslint writes (`filePath`,
`messages[].severity/ruleId/message`). A report where every fragment's file has an error naming its rule
passes every fragment's test (the positive control); a fragment that lints clean, an error only on ANOTHER
file, a warning instead of an error, an exit 0, a flagged or missing clean control, or a run that did not
cover the whole copy each make the test fail. The 13 fragments and their node ids are the ones before I04
(a collect-only subprocess).

S2 (the exclusion check runs Vitest once): the Y03 exclusion test runs in a pytest subprocess with `npm` and
`npx` on PATH replaced by wrappers that log every call and run the real tool. It passes, and the log holds
exactly one call: `npm run test` with the two filters (never the unfiltered whole suite), and no `npx`.

No test here copies or breaks the console itself: the one real run is the Y03 test in the subprocess.
"""

from __future__ import annotations

import importlib.util
import os
import shlex
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
Y03_FILE = ROOT / "tests" / "unit" / "test_y03_web_scaffold.py"
Y03_ID = "tests/unit/test_y03_web_scaffold.py"
LINT_TEST = "test_lint_forbids_what_the_csp_and_the_token_rule_forbid"
VITEST_TEST = "test_vitest_does_not_pick_up_playwright_specs"

# the fragments and rules of the lint test before I04 (its node ids are made from them): none may be dropped
EXPECTED_FRAGMENTS: list[tuple[str, str]] = [
    ("export const A = () => <div style={{ color: 'red' }} />;", "style"),
    ("export const B = () => <div dangerouslySetInnerHTML={{ __html: 'x' }} />;", "raw HTML"),
    ("export const t = (): string | null => window.localStorage.getItem('token');", "never stored"),
    ("export const t = (): string => document.cookie;", "document.cookie"),
    ("export const t = (): void => { document['cookie'] = 'a=b'; };", "document.cookie"),
    ("export const t = (): unknown => indexedDB;", "never stored"),
    ("export const t = (): unknown => globalThis.indexedDB;", "never stored"),
    ("export const t = (): unknown => globalThis.sessionStorage;", "never stored"),
    ("export const t = (): unknown => window['localStorage'];", "computed access"),
    ("export const t = (): unknown => window[`sessionStorage`];", "computed access"),
    ("export const { localStorage: store } = window;", "never stored"),
    ("export const t = (): string => window.name;", "window.name"),
    ("export const t = (): void => { window['name'] = 'x'; };", "window.name"),
]
# files of the console that every real lint report covers (the batch lints the whole copy)
OTHER_FILES = ["src/App.tsx", "src/main.tsx", "src/routes.tsx"]


def load_y03() -> ModuleType:
    spec = importlib.util.spec_from_file_location("i04_y03_web_scaffold", Y03_FILE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def y03() -> ModuleType:
    return load_y03()


# ----------------------------------------------------------------------------- eslint reports (S1)


def eslint_results(root: Path, messages: dict[str, list[tuple[int, str]]]) -> list[dict[str, Any]]:
    """What `eslint --format json` writes: one entry per linted file, `messages` as (severity, text)."""
    return [
        {
            "filePath": str(root / rel),
            "messages": [
                {
                    "ruleId": "no-restricted-syntax",
                    "severity": severity,
                    "message": text,
                    "line": 1,
                    "column": 1,
                }
                for severity, text in found
            ],
            "errorCount": sum(1 for severity, _ in found if severity == 2),
            "warningCount": sum(1 for severity, _ in found if severity == 1),
        }
        for rel, found in messages.items()
    ]


def good_messages(y03: ModuleType) -> dict[str, list[tuple[int, str]]]:
    """Every fragment's file has an error naming its rule; the clean control and the other files have none."""
    messages: dict[str, list[tuple[int, str]]] = {rel: [] for rel in OTHER_FILES}
    for index, (_snippet, rule) in enumerate(y03.LINT_SNIPPETS):
        messages[y03.lint_fragment_file(index)] = [(2, f"forbidden here ({rule})")]
    messages[y03.LINT_CLEAN] = []
    return messages


def report(
    y03: ModuleType, root: Path, messages: dict[str, list[tuple[int, str]]], exit_code: int | None = 1
) -> dict[str, Any]:
    """The report the Y03 fixture hands to each test, parsed by Y03's own `lint_messages`."""
    return {"exit_code": exit_code, "files": y03.lint_messages(eslint_results(root, messages), root)}


def run_lint_test(y03: ModuleType, rep: dict[str, Any], index: int) -> None:
    """Y03's parametrised lint test for fragment `index`, run on `rep` (the batch fixture's value)."""
    snippet, rule = y03.LINT_SNIPPETS[index]
    getattr(y03, LINT_TEST)(rep, snippet, rule)


def test_s1_the_fragments_and_their_node_ids_are_the_ones_before_the_batching(y03: ModuleType) -> None:
    assert y03.LINT_SNIPPETS == EXPECTED_FRAGMENTS
    files = [y03.lint_fragment_file(i) for i in range(len(EXPECTED_FRAGMENTS))]
    assert len(set(files)) == len(files), "two fragments share a file: one would overwrite the other"
    assert all(f.startswith("src/") and f.endswith(".tsx") for f in files), files
    assert y03.LINT_CLEAN not in files
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", Y03_ID],
        cwd=ROOT,
        env=child_env(),
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert run.returncode == 0, run.stdout[-1500:] + run.stderr[-1500:]
    collected = [line.strip() for line in run.stdout.splitlines() if f"::{LINT_TEST}[" in line]
    assert collected == [f"{Y03_ID}::{LINT_TEST}[{s}-{r}]" for s, r in EXPECTED_FRAGMENTS]


def test_s1_a_report_with_every_fragment_rejected_passes_every_fragment_test(
    y03: ModuleType, tmp_path: Path
) -> None:
    # the positive control: without it the failures below could come from a test that never passes
    rep = report(y03, tmp_path, good_messages(y03))
    y03.assert_lint_batch_sane(rep)
    for index in range(len(y03.LINT_SNIPPETS)):
        run_lint_test(y03, rep, index)


@pytest.mark.parametrize("index", range(len(EXPECTED_FRAGMENTS)))
def test_s1_a_fragment_that_lints_clean_fails_its_own_test_only(
    y03: ModuleType, tmp_path: Path, index: int
) -> None:
    messages = good_messages(y03)
    messages[y03.lint_fragment_file(index)] = []
    rep = report(y03, tmp_path, messages)
    with pytest.raises(AssertionError, match="lint must reject"):
        run_lint_test(y03, rep, index)
    for other in range(len(y03.LINT_SNIPPETS)):
        if other != index:
            run_lint_test(y03, rep, other)


def test_s1_a_rule_named_only_in_another_files_message_does_not_count(
    y03: ModuleType, tmp_path: Path
) -> None:
    messages = good_messages(y03)
    style = y03.lint_fragment_file(0)
    assert y03.LINT_SNIPPETS[0][1] == "style"
    # fragment 0 is rejected for a reason that is not its rule, and its rule appears on fragment 1's file
    messages[style] = [(2, "some other complaint")]
    messages[y03.lint_fragment_file(1)].append((2, "inline style attributes are blocked by the CSP"))
    with pytest.raises(AssertionError, match="no error names 'style'"):
        run_lint_test(y03, report(y03, tmp_path, messages), 0)
    # and a fragment absent from the report (not linted at all) is not taken as rejected
    del messages[style]
    with pytest.raises(AssertionError, match="did not report"):
        run_lint_test(y03, report(y03, tmp_path, messages), 0)


def test_s1_a_warning_is_not_a_rejection(y03: ModuleType, tmp_path: Path) -> None:
    messages = good_messages(y03)
    rule = y03.LINT_SNIPPETS[3][1]
    messages[y03.lint_fragment_file(3)] = [(1, f"only a warning ({rule})")]
    with pytest.raises(AssertionError, match="lint must reject"):
        run_lint_test(y03, report(y03, tmp_path, messages), 3)


@pytest.mark.parametrize("exit_code", [0, None])
def test_s1_a_run_that_did_not_fail_rejects_nothing(
    y03: ModuleType, tmp_path: Path, exit_code: int | None
) -> None:
    rep = report(y03, tmp_path, good_messages(y03), exit_code=exit_code)
    with pytest.raises(AssertionError):
        y03.assert_lint_batch_sane(rep)
    with pytest.raises(AssertionError, match="lint must reject"):
        run_lint_test(y03, rep, 0)


def test_s1_the_clean_control_must_be_linted_and_accepted(y03: ModuleType, tmp_path: Path) -> None:
    flagged = good_messages(y03)
    flagged[y03.LINT_CLEAN] = [(2, "the token and session are never stored in the browser")]
    with pytest.raises(AssertionError, match="over-broad"):
        y03.assert_lint_batch_sane(report(y03, tmp_path, flagged))
    missing = good_messages(y03)
    del missing[y03.LINT_CLEAN]
    with pytest.raises(AssertionError, match="clean control was not linted"):
        y03.assert_lint_batch_sane(report(y03, tmp_path, missing))


def test_s1_a_run_over_the_fragments_only_is_not_a_run_over_the_copy(y03: ModuleType, tmp_path: Path) -> None:
    only = {rel: found for rel, found in good_messages(y03).items() if rel not in OTHER_FILES}
    with pytest.raises(AssertionError, match="whole copy"):
        y03.assert_lint_batch_sane(report(y03, tmp_path, only))


def test_s1_eslint_paths_are_read_relative_to_the_copy(y03: ModuleType, tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "link"
    link.symlink_to(real, target_is_directory=True)
    # eslint reports resolved paths; the copy may be named through a symlink (/var -> /private/var on macOS)
    parsed = y03.lint_messages(eslint_results(real, {"src/a.tsx": [(2, "x")]}), link)
    assert parsed == {"src/a.tsx": [{"severity": 2, "rule": "no-restricted-syntax", "message": "x"}]}
    with pytest.raises(ValueError):
        y03.lint_messages(eslint_results(tmp_path / "elsewhere", {"a.tsx": []}), real)


# ----------------------------------------------------------------------------- one Vitest run (S2)

WRAPPER = """#!/bin/sh
{{ printf '%s' {name}; for a in "$@"; do printf '\\t%s' "$a"; done; printf '\\n'; }} >> {log}
exec {real} "$@"
"""


def child_env(path: str | None = None) -> dict[str, str]:
    """A pytest child outside this session's xdist (same exclusions as I03's collection)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_XDIST", "PYTEST_CURRENT_TEST"))}
    env["FACTORY_NO_NETWORK"] = "1"
    if path is not None:
        env["PATH"] = path
    return env


def write_wrappers(bin_dir: Path, log: Path) -> None:
    bin_dir.mkdir()
    for tool in ("npm", "npx"):
        real = shutil.which(tool)
        assert real is not None, f"{tool} is not on PATH (a human installs Node; then `make console-setup`)"
        wrapper = bin_dir / tool
        text = WRAPPER.format(name=tool, log=shlex.quote(str(log)), real=shlex.quote(real))
        wrapper.write_text(text, encoding="utf-8")
        wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)


def test_s2_the_wrappers_log_every_call_and_run_the_real_tool(tmp_path: Path) -> None:
    # the counting harness itself: two calls are two lines, with their arguments, and the real npm answers
    log = tmp_path / "calls.log"
    write_wrappers(tmp_path / "bin", log)
    path = f"{tmp_path / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"
    for _ in range(2):
        done = subprocess.run(
            ["npm", "--version"], env=child_env(path), capture_output=True, text=True, timeout=60, check=False
        )
        assert done.returncode == 0, done.stderr
        assert done.stdout.strip()[:1].isdigit()
    assert log.read_text(encoding="utf-8").splitlines() == ["npm\t--version", "npm\t--version"]


def test_s2_the_exclusion_check_runs_vitest_once_with_filters(tmp_path: Path) -> None:
    log = tmp_path / "calls.log"
    write_wrappers(tmp_path / "bin", log)
    path = f"{tmp_path / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--basetemp",
            str(tmp_path / "basetemp"),
            f"{Y03_ID}::{VITEST_TEST}",
        ],
        cwd=ROOT,
        env=child_env(path),
        capture_output=True,
        text=True,
        timeout=270,
        check=False,
    )
    assert run.returncode == 0, run.stdout[-2500:] + run.stderr[-1000:]
    assert "1 passed" in run.stdout
    calls = [line.split("\t") for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(calls) == 1, f"the exclusion check must run Vitest once: {calls}"
    tool, *args = calls[0]
    assert tool == "npm" and args[:3] == ["run", "test", "--"], calls[0]
    # filtered: the failing unit test and the e2e specs, never the whole suite
    assert args[-2:] == ["src/failing.test.ts", "e2e/"], args
    assert "--reporter=json" in args
