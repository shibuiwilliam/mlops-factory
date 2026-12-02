"""Y18 mutation tests: a broken copy of the console must fail the checks (I03, ADR-0078 decision 2).

Moved verbatim out of `tests/unit/test_y18_resource_links.py`.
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
        "Y18 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def run_vitest(cwd: Path, out: Path, files: list[str]) -> dict[str, Any]:
    env = offline_env(os.environ, sys.executable)
    for name in ("Y04_LIVE_FIXTURES", "Y15_LIVE_FIXTURES", "Y22_LIVE_FIXTURES", "Y18_LIVE_FIXTURES"):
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


ANY_MODEL = (
    "    if (owner === undefined || owner === null || !isProject(owner) || !isModelOf(owner, id)) {",
    "    if (owner === undefined || owner === null || !isProject(owner)) {",
)


SELECTION_DROPPED = (
    "  return { ok: true, pathname: detailPath(kind, id), search: carriedSearch(currentSearch) };",
    '  return { ok: true, pathname: detailPath(kind, id), search: "" };',
)


ANY_RELEASE_SHAPE = (
    "  release: /^rel-[0-9a-f]{64}$/,",
    "  release: /^rel-/,",
)


NO_REASON = (
    '        <span className="hint resource-reason" data-resource-reason="true">',
    '        <span className="hint" data-resource-reason-removed="true">',
)


ANY_ADDRESS = (
    "  if (routeOf(pathname) === null) problems.push(`${href}: no screen has this address`);",
    '  if (routeOf(pathname) === "") problems.push(`${href}: no screen has this address`);',
)


ID_NOT_CHECKED = (
    "  const valid = id !== undefined && isResourceId(kind, id);",
    "  const valid = id !== undefined;",
)


ROUTE_MISSING = (
    '  { path: "/releases/:release", View: ReleaseDetail },\n',
    "",
)


NONE_FOR_UNREADABLE = (
    "      {unreadable ? (",
    "      {false ? (",
)


LEDGER_JOB_ON_THE_JOBS_LIST = (
    '  return id.startsWith("job-")\n    ? { label: t("views.job_detail.trail_ledger"), path: "/ledger" }',
    '  return true\n    ? { label: t("views.job_detail.trail_async_jobs"), path: "/async-jobs" }',
)


RELEASE_SLOT_FROM_ROUTE_ONLY = (
    '  unknown: {\n    term: "word.unknown",',
    '  unknown: {\n    term: "word.current",',
)


DETAIL_NOTE_ONLY_FOR_CANDIDATES = (
    "  const detail = DETAIL_PATTERNS.some((pattern) => matchPath(pattern, location.pathname) !== null);",
    '  const detail = matchPath("/models/:digest", location.pathname) !== null;',
)


@pytest.mark.parametrize(
    ("rel", "old_new", "test_file", "must_fail"),
    [
        (
            "links/resources.ts",
            ANY_MODEL,
            "src/links/resources.test.ts",
            "a model needs the case it belongs to, and must be a model of it",
        ),
        (
            "links/resources.ts",
            SELECTION_DROPPED,
            "src/links/resources.test.ts",
            "a link to a detail keeps the Project and the Model",
        ),
        (
            "links/resources.ts",
            ANY_RELEASE_SHAPE,
            "src/links/resources.test.ts",
            "has no shape: text with a reason",
        ),
        (
            "links/ResourceLink.tsx",
            NO_REASON,
            "src/links/ResourceLink.test.tsx",
            "a value without the shape is text with the reason in words, not a link",
        ),
        (
            "links/crawl.test.tsx",
            ANY_ADDRESS,
            "src/links/crawl.test.tsx",
            "the address /nowhere",
        ),
        (
            "links/DetailScreen.tsx",
            ID_NOT_CHECKED,
            "src/views/CaseDetail.test.tsx",
            "an id that is not a case is refused before any request",
        ),
        (
            "routes.tsx",
            ROUTE_MISSING,
            "src/links/crawl.test.tsx",
            "follows every link of every screen and each one leads to a screen that exists and answers",
        ),
        (
            "links/DetailParts.tsx",
            NONE_FOR_UNREADABLE,
            "src/views/ReleaseDetail.test.tsx",
            "a store that could not be read is said so, not shown as none",
        ),
        (
            "views/ReleaseDetail.tsx",
            RELEASE_SLOT_FROM_ROUTE_ONLY,
            "src/views/ReleaseDetail.test.tsx",
            "a route document that could not be read leaves the slot unknown",
        ),
        (
            "views/JobDetail.tsx",
            LEDGER_JOB_ON_THE_JOBS_LIST,
            "src/views/JobDetail.test.tsx",
            "the path back of",
        ),
        (
            "scope/ScopeBar.tsx",
            DETAIL_NOTE_ONLY_FOR_CANDIDATES,
            "src/views/CaseDetail.test.tsx",
            "says it is addressed by its id and not filtered by Project",
        ),
    ],
)
def test_a_broken_copy_of_the_source_fails_the_named_tests(
    tmp_path: Path, rel: str, old_new: tuple[str, str], test_file: str, must_fail: str
) -> None:
    require_toolchain()
    copy = _copy_console(tmp_path / "console")
    target = copy / "src" / rel
    text = target.read_text(encoding="utf-8")
    old, new = old_new
    assert old in text, f"{rel}: the text to break is not there any more: {old[:60]!r}"
    target.write_text(text.replace(old, new, 1), encoding="utf-8")
    report = run_vitest(copy, tmp_path / "report.json", [test_file])
    failed = [t["name"] for t in report["tests"] if t["status"] == "failed"]
    assert report["exit_code"] != 0, "the broken copy still passes"
    assert any(must_fail in name for name in failed), (must_fail, failed[:5])
