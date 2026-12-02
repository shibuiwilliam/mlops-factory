"""Y26 mutation tests: a broken copy of the console must fail the checks (I03, ADR-0078 decision 2).

Moved verbatim out of `tests/unit/test_y26_view_texts.py`.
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


# (file stem of the view, the prefix of its keys)
VIEWS = [
    ("Overview", "views.overview."),
    ("Cases", "views.cases."),
    ("CaseDetail", "views.case_detail."),
    ("Candidates", "views.candidates."),
    ("CandidateDetail", "views.candidate_detail."),
    ("Development", "views.development."),
    ("ExperimentDetail", "views.experiment_detail."),
    ("Inference", "views.inference."),
    ("Ledger", "views.ledger."),
    ("Monitoring", "views.monitoring."),
    ("Releases", "views.releases."),
    ("ReleaseDetail", "views.release_detail."),
    ("PermitDetail", "views.permit_detail."),
    ("JobDetail", "views.job_detail."),
]


SCAN_TEST = "has no text written into its source: every text is a message"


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


def vitest_env() -> dict[str, str]:
    env = offline_env(os.environ, sys.executable)
    for name in os.environ:
        if name.endswith("_LIVE_FIXTURES"):
            env.pop(name, None)
    return env


def run_vitest(cwd: Path, out: Path, files: list[str], *, name_filter: str | None = None) -> dict[str, Any]:
    args = ["npx", "--no-install", "vitest", "run", "--reporter=json", f"--outputFile={out}"]
    if name_filter is not None:
        args += ["-t", name_filter]
    run = subprocess.run(
        [*args, *files], cwd=cwd, env=vitest_env(), capture_output=True, text=True, timeout=600, check=False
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


def view_test_files() -> list[str]:
    return [f"src/views/{stem}.test.tsx" for stem, _ in VIEWS]


def scan_result(tests: list[dict[str, str]], stem: str) -> dict[str, str]:
    hits = [
        t for t in tests if t["file"] == f"{stem}.test.tsx" and f"{stem} i18n (Y26) {SCAN_TEST}" in t["name"]
    ]
    assert len(hits) == 1, f"{stem}: expected one scan test named {SCAN_TEST!r}, found {len(hits)}"
    return hits[0]


def copy_console(dest: Path) -> Path:
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


def edit(copy: Path, rel: str, old: str, new: str) -> None:
    path = copy / "src" / rel
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{rel}: the text to change is not there: {old!r}"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def tsc(cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["npx", "--no-install", "tsc", "--noEmit"],
        cwd=cwd,
        env=offline_env(os.environ, sys.executable),
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )


def test_s1_the_key_match_of_a_view_is_a_compile_error(tmp_path_factory: pytest.TempPathFactory) -> None:
    """The compiler, not a test, enforces that `ja` has exactly the keys of `en` for the new catalogs too.

    The tree may hold errors of work in progress elsewhere, so the clean copy is the baseline: the
    broken copies must add an error that NAMES the key, and the clean copy must not mention it.
    """
    require_toolchain()
    clean = tsc(copy_console(tmp_path_factory.mktemp("y26-tsc-clean") / "console"))

    missing = copy_console(tmp_path_factory.mktemp("y26-tsc-missing") / "console")
    edit(missing, "i18n/messages/ja/views/CaseDetail.ts", '  "views.case_detail.title": "ケース",\n', "")
    result = tsc(missing)
    assert result.returncode != 0 and "views.case_detail.title" in result.stdout, result.stdout[-800:]
    assert "views.case_detail.title" not in clean.stdout

    extra = copy_console(tmp_path_factory.mktemp("y26-tsc-extra") / "console")
    edit(
        extra,
        "i18n/messages/ja/views/Ledger.ts",
        '  "views.ledger.title":',
        '  "views.ledger.only_in_ja": "x",\n  "views.ledger.title":',
    )
    result = tsc(extra)
    assert result.returncode != 0 and "views.ledger.only_in_ja" in result.stdout, result.stdout[-800:]

    only_en = copy_console(tmp_path_factory.mktemp("y26-tsc-en") / "console")
    edit(
        only_en,
        "i18n/messages/en/views/JobDetail.ts",
        '  "views.job_detail.title":',
        '  "views.job_detail.only_in_en": "x",\n  "views.job_detail.title":',
    )
    result = tsc(only_en)
    assert result.returncode != 0 and "views.job_detail.only_in_en" in result.stdout, result.stdout[-800:]

    unknown = copy_console(tmp_path_factory.mktemp("y26-tsc-use") / "console")
    edit(unknown, "views/Inference.tsx", 't("views.inference.title")', 't("views.inference.titel")')
    result = tsc(unknown)
    assert result.returncode != 0 and "views.inference.titel" in result.stdout, result.stdout[-800:]
    assert "views.inference.titel" not in clean.stdout


WRITTEN_BACK = [
    # (view, file, text of the catalog call, what is written back, kind)
    ("Overview", "views/Overview.tsx", '{t("views.overview.title")}', "Overview", "a JSX text (a heading)"),
    (
        "CaseDetail",
        "views/CaseDetail.tsx",
        'title={t("views.case_detail.title")}',
        'title="Case"',
        "an attribute",
    ),
    (
        "JobDetail",
        "views/JobDetail.tsx",
        '<p className="hint">{t("views.job_detail.ledger_hint")}</p>',
        '<p className="hint">Id, operation and state only: a job\'s input and result are never shown.</p>',
        "a paragraph",
    ),
    (
        "Candidates",
        "views/Candidates.tsx",
        '<option value="">{t("views.candidates.all_cases")}</option>',
        '<option value="">all cases</option>',
        "an option",
    ),
]


def test_s1_the_scan_fails_when_a_text_is_written_back_into_a_view(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    require_toolchain()
    copy = copy_console(tmp_path_factory.mktemp("y26-scan-broken") / "console")
    for _, rel, old, new, _ in WRITTEN_BACK:
        edit(copy, rel, old, new)
    report = run_vitest(
        copy,
        tmp_path_factory.mktemp("y26-scan-broken-out") / "report.json",
        view_test_files(),
        name_filter="has no text written",
    )
    broken = {stem for stem, *_ in WRITTEN_BACK}
    for stem, _ in VIEWS:
        result = scan_result(report["tests"], stem)
        expected = "failed" if stem in broken else "passed"
        assert result["status"] == expected, f"{stem}: expected {expected}, got {result['status']}"
