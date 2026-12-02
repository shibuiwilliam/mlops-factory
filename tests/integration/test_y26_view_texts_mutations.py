"""Y26 mutation tests: a broken copy of the console must fail the checks (I03, ADR-0078 decision 2).

Moved verbatim out of `tests/integration/test_y26_view_texts.py`.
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
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.console.webcheck import offline_env

ROOT = Path(__file__).resolve().parents[2]


CONSOLE = ROOT / "console"


EN = "en: shows its messages in English and no Japanese"


JA = "ja: shows its messages in Japanese and none of its English"


SAME = "values and identifiers read the same in both languages"


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y26 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def run_vitest(cwd: Path, out: Path, files: list[str]) -> list[dict[str, str]]:
    env = offline_env(os.environ, sys.executable)
    for name in os.environ:
        if name.endswith("_LIVE_FIXTURES"):
            env.pop(name, None)
    run = subprocess.run(
        ["npx", "--no-install", "vitest", "run", "--reporter=json", f"--outputFile={out}", *files],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert out.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-800:]}"
    report: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    return [
        {"file": Path(s["name"]).name, "name": t["fullName"], "status": t["status"]}
        for s in report["testResults"]
        for t in s["assertionResults"]
    ]


def named(tests: list[dict[str, str]], stem: str, title: str) -> list[dict[str, str]]:
    prefix = f"{stem} i18n (Y26) {title}"
    return [t for t in tests if t["file"] == f"{stem}.test.tsx" and t["name"].startswith(prefix)]


def copy_console(dest: Path) -> Path:
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


def edit(copy: Path, rel: str, old: str, new: str) -> None:
    path = copy / "src" / rel
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{rel}: the text to change is not there: {old!r}"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def set_catalog_value(copy: Path, language: str, stem: str, key: str, value: str) -> None:
    """Replace the value of one catalog message by `value` (any quoting, one line or two)."""
    path = copy / "src" / "i18n" / "messages" / language / "views" / f"{stem}.ts"
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(
        rf'(^\s*"{re.escape(key)}":\s*\n?\s*)(?:"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'),?$', re.M
    )
    assert pattern.search(text), key
    path.write_text(
        pattern.sub(lambda m: f"{m.group(1)}{json.dumps(value, ensure_ascii=False)},", text, count=1), "utf-8"
    )


MUTATIONS = [
    {
        "why": "an English text is written into a view (it shows in Japanese)",
        "stem": "Cases",
        "edit": ("views/Cases.tsx", '{t("views.cases.none")}', "The API listed no case."),
        "fails": [(JA, "no case listed")],
        "passes": [(EN, "no case listed")],
    },
    {
        "why": "a view uses another message than its own (both languages show the wrong text)",
        "stem": "Ledger",
        "edit": ("views/Ledger.tsx", 't("views.ledger.jobs_note")', 't("views.ledger.jobs_title")'),
        "fails": [(EN, "jobs, aggregates and budget"), (JA, "jobs, aggregates and budget")],
        "passes": [(EN, "no budget row and no aggregate")],
    },
    {
        "why": "a Japanese message is left in English",
        "stem": "Development",
        "catalog": (
            "ja",
            "views.development.case_filter_note",
            "A case filter shows experiment loops of that case only: development loops belong to a task, "
            "not to a case, and are hidden while a case is chosen.",
        ),
        "fails": [(JA, "loops listed")],
        "passes": [(EN, "loops listed")],
    },
    {
        "why": "an English message is reworded (the older English tests catch it)",
        "stem": "Overview",
        "catalog": ("en", "views.overview.no_process", "No process runs."),
        "fails_older": "an empty running list is said in words",
        "passes": [(JA, "no process, and the active release operations unreadable")],
    },
    {
        "why": "an identifier is replaced by a translated label",
        "stem": "JobDetail",
        "edit": (
            "views/JobDetail.tsx",
            '<code data-job-id="true">{id}</code>',
            '<code data-job-id="true">{t("views.job_detail.job_id")}</code>',
        ),
        "fails": [(SAME, "")],
        "passes": [(EN, "a batch job")],
    },
]


@pytest.mark.parametrize("mutation", MUTATIONS, ids=[m["why"] for m in MUTATIONS])
def test_s2_the_checks_fail_on_a_broken_copy(
    tmp_path_factory: pytest.TempPathFactory, mutation: dict[str, Any]
) -> None:
    """Each break is made on a copy; the same copy, unbroken, passes the test it must make fail."""
    require_toolchain()
    stem = mutation["stem"]
    file = f"src/views/{stem}.test.tsx"
    copy = copy_console(tmp_path_factory.mktemp("y26-break") / "console")
    clean = run_vitest(copy, tmp_path_factory.mktemp("y26-break-clean") / "report.json", [file])
    targets = [(title, state) for title, state in mutation.get("fails", [])]
    for title, state in targets:
        hits = [t for t in named(clean, stem, f"{title}: {state}" if state else title)]
        assert hits and all(t["status"] == "passed" for t in hits), (
            f"the clean copy does not pass {title} {state}"
        )
    older = mutation.get("fails_older")
    if older is not None:
        hits = [t for t in clean if older in t["name"] and "i18n (Y26)" not in t["name"]]
        assert hits and all(t["status"] == "passed" for t in hits)

    if "edit" in mutation:
        rel, old, new = mutation["edit"]
        edit(copy, rel, old, new)
    else:
        language, key, value = mutation["catalog"]
        set_catalog_value(copy, language, stem, key, value)
    broken = run_vitest(copy, tmp_path_factory.mktemp("y26-break-out") / "report.json", [file])
    for title, state in targets:
        hits = named(broken, stem, f"{title}: {state}" if state else title)
        assert hits and any(t["status"] == "failed" for t in hits), (
            f"{mutation['why']}: {title} {state} did not fail"
        )
    if older is not None:
        hits = [t for t in broken if older in t["name"] and "i18n (Y26)" not in t["name"]]
        assert hits and all(t["status"] == "failed" for t in hits), (
            f"{mutation['why']}: {older!r} did not fail"
        )
    for title, state in mutation.get("passes", []):
        hits = named(broken, stem, f"{title}: {state}")
        assert hits and all(t["status"] == "passed" for t in hits), (
            f"{mutation['why']}: {title} {state} should still pass"
        )
