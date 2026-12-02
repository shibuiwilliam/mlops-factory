"""Y15 mutation tests: a broken copy of the console must fail the checks (I03, ADR-0078 decision 2).

Moved verbatim out of `tests/unit/test_y15_project_selector.py`.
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
        "Y15 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def run_vitest(cwd: Path, out: Path, files: list[str]) -> dict[str, Any]:
    env = offline_env(os.environ, sys.executable)
    for name in ("Y04_LIVE_FIXTURES", "Y15_LIVE_FIXTURES", "Y22_LIVE_FIXTURES"):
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


ANY_MODEL = (
    "  return modelsOf(project).some((m) => m === text);",
    "  return text !== null && text !== undefined;",
)


KEY_WITHOUT_SELECTION = (
    '["candidates", q.limit, q.offset, q.case ?? "", ...scopeKey(scope)]',
    '["candidates", q.limit, q.offset, q.case ?? ""]',
)


SELECTION_NOT_SENT = (
    "  return { project: q.project, model: q.model };",
    "  return {};",
)


GLOBAL_AS_FILTERED = (
    '  if (scope.applied === "global") {',
    '  if (scope.applied === "global" && selection.project === "") {',
)


HISTORY_REPLACED = (
    "    void navigate({ pathname: location.pathname, search: withSelection(location.search, next) });",
    "    void navigate(\n"
    "      { pathname: location.pathname, search: withSelection(location.search, next) },\n"
    "      { replace: true },\n"
    "    );",
)


NO_NOTICE = (
    "      {problems.length === 0 ? null : (",
    "      {true ? null : (",
)


STORAGE_READ = (
    "  const { search } = useLocation();\n  return useMemo(() => parseSelection(search), [search]);",
    "  const { search } = useLocation();\n"
    '  void window.localStorage.getItem("project");\n'
    "  return useMemo(() => parseSelection(search), [search]);",
)


NOTE_NOT_SHOWN = (
    "      {data.scope === undefined ? null : <ScopeNote scope={data.scope} sent={sent} />}\n",
    "",
)


NO_MISMATCH = (
    "  const mismatch = (scope.project ?? null) !== askedProject || (scope.model ?? null) !== askedModel;",
    "  const mismatch = false;",
)


ADDRESS_NOT_SENT = (
    "  const asked = sent ?? selection;",
    "  const asked = selection;",
)


NOT_PROJECT_SCOPED_SILENT = (
    "  if (project === undefined) return null;",
    "  return null;",
)


BANNER_WITHOUT_NOTE = (
    "      <KillSwitchScope />\n",
    "",
)


CASE_COMES_BACK = (
    '  const keep = params.getAll("case").filter((c) => !overridden(c));',
    '  const keep = params.getAll("case");',
)


ALL_VALUES_LISTED = (
    '  const head = values.slice(0, LISTED).map(shown).join(", ");',
    '  const head = values.map(shown).join(", ");',
)


BIDI_SHOWN_AS_ITSELF = (
    "  if (!INVISIBLE_RANGES.some(([low, high]) => code >= low && code <= high)) return char;",
    "  return char;",
)


NOT_ANNOUNCED = (
    '<div role="status" className="scope-announce"',
    '<div role="group" className="scope-announce"',
)


WHOLE_READ_UNLABELLED = (
    "  const wholeRead = data.ledger !== undefined && (sent ?? selection).project !== undefined;",
    "  const wholeRead = false;",
)


MODEL_KEPT = (
    '  for (const key of [...params.keys()]) if (key.endsWith("offset")) params.delete(key);',
    "",
)


@pytest.mark.parametrize(
    ("rel", "old_new", "test_file", "must_fail"),
    [
        (
            "scope/scope.ts",
            ANY_MODEL,
            "src/scope/ScopeBar.test.tsx",
            "falls back, says what was ignored and why, and sends nothing invalid",
        ),
        (
            "api/queries.ts",
            KEY_WITHOUT_SELECTION,
            "src/scope/projectQueries.test.tsx",
            "never shows the rows of the previous selection while another one loads",
        ),
        (
            "api/client.ts",
            SELECTION_NOT_SENT,
            "src/scope/projectQueries.test.tsx",
            "sends project and model once to every route that takes them",
        ),
        (
            "scope/ScopeNote.tsx",
            GLOBAL_AS_FILTERED,
            "src/scope/ScopeNote.test.tsx",
            "global with a project selected: says it is not filtered by Project",
        ),
        (
            "scope/useScope.ts",
            HISTORY_REPLACED,
            "src/scope/ScopeBar.test.tsx",
            "is restored by the back and forward buttons",
        ),
        (
            "scope/ScopeBar.tsx",
            NO_NOTICE,
            "src/scope/ScopeBar.test.tsx",
            "falls back, says what was ignored and why, and sends nothing invalid",
        ),
        (
            "scope/useScope.ts",
            STORAGE_READ,
            "src/scope/ScopeBar.test.tsx",
            "is not needed: with localStorage and sessionStorage throwing",
        ),
        (
            "components/FreshnessBar.tsx",
            NOTE_NOT_SHOWN,
            "src/scope/ScopeNote.test.tsx",
            "filtered: says Filtered to <project> / <model>",
        ),
        (
            "scope/scope.ts",
            MODEL_KEPT,
            "src/scope/ScopeBar.test.tsx",
            "drops the page offset of a list when the selection changes",
        ),
        (
            "scope/ScopeNote.tsx",
            NO_MISMATCH,
            "src/scope/ScopeNote.test.tsx",
            "a strong warning with asked and answered, no claim of filtering",
        ),
        (
            "scope/ScopeNote.tsx",
            ADDRESS_NOT_SENT,
            "src/scope/ScopeNote.test.tsx",
            "compares with what was SENT, not with the address now",
        ),
        (
            "scope/NotProjectScoped.tsx",
            NOT_PROJECT_SCOPED_SILENT,
            "src/scope/projectReach.test.tsx",
            "the confirmation says its target is not limited to the Project",
        ),
        (
            "components/KillSwitchBanner.tsx",
            BANNER_WITHOUT_NOTE,
            "src/scope/projectReach.test.tsx",
            "the banner on every page carries a compact note",
        ),
        (
            "scope/scope.ts",
            CASE_COMES_BACK,
            "src/scope/projectQueries.test.tsx",
            "does not bring it back with All projects",
        ),
        (
            "scope/scope.ts",
            ALL_VALUES_LISTED,
            "src/scope/ScopeBar.test.tsx",
            "lists at most five values of a repeated parameter",
        ),
        (
            "scope/scope.ts",
            BIDI_SHOWN_AS_ITSELF,
            "src/scope/ScopeBar.test.tsx",
            "shows control and bidirectional characters of a value as escapes",
        ),
        (
            "scope/ScopeBar.tsx",
            NOT_ANNOUNCED,
            "src/scope/ScopeBar.test.tsx",
            "has its status region on every page",
        ),
        (
            "components/FreshnessBar.tsx",
            WHOLE_READ_UNLABELLED,
            "src/scope/ScopeNote.test.tsx",
            "says the ledger and problem lines describe the whole read",
        ),
    ],
    ids=[
        "a-model-of-any-project-is-accepted",
        "the-selection-is-left-out-of-a-query-key",
        "the-selection-is-not-sent",
        "a-global-answer-is-shown-as-filtered",
        "a-selection-replaces-the-history-entry",
        "the-ignored-value-is-not-explained",
        "the-browsers-storage-is-read",
        "the-scope-note-is-not-shown",
        "a-page-offset-survives-a-new-selection",
        "a-contradicting-answer-is-not-warned",
        "the-address-is-compared-instead-of-what-was-sent",
        "a-project-says-nothing-of-the-targets-of-an-operation",
        "the-banner-has-no-global-note",
        "an-overridden-case-comes-back-with-all-projects",
        "every-repeated-value-is-listed",
        "a-bidi-character-is-shown-as-itself",
        "the-notice-is-not-in-a-status-region",
        "the-whole-read-is-not-labelled",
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
