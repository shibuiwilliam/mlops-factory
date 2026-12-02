"""Y29 mutation tests: a broken copy of the console must fail the checks (I03, ADR-0078 decision 2).

Moved verbatim out of `tests/unit/test_y29_view_texts.py`.
Each test copies the console (its `node_modules` linked, not copied), breaks one source in the copy and
runs the console tool (Vitest, the type check, lint or the console check) that must then fail. They are
slow, so they have their own file: a feature verify runs them when its task owns this file, and the
regression runs them all. Test names, parameters and ids are unchanged; the helpers and constants they
need are copied here (pytest's importlib mode: no shared test package). Without Node or
`console/node_modules` they FAIL with the reason (never skip), as in the source file.
"""


# ruff: noqa: E501  (the English sentences of the views are quoted as they are; a wrapped sentence would hide a change)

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


# the view file -> the prefix of its keys
VIEWS = {
    "AsyncJobs": "asyncJobs",
    "Operations": "operations",
    "Pipelines": "pipelines",
    "Search": "search",
    "WorkflowDetail": "workflowDetail",
    "Placeholder": "placeholder",
}


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y29 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def run_vitest(cwd: Path, out: Path, files: list[str], name_filter: str | None = None) -> dict[str, Any]:
    env = offline_env(os.environ, sys.executable)
    for name in ("Y04_LIVE_FIXTURES", "Y15_LIVE_FIXTURES", "Y24_LIVE_FIXTURES"):
        env.pop(name, None)
    command = ["npx", "--no-install", "vitest", "run", "--reporter=json", f"--outputFile={out}"]
    if name_filter is not None:
        command += ["-t", name_filter]
    run = subprocess.run(
        [*command, *files], cwd=cwd, env=env, capture_output=True, text=True, timeout=600, check=False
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


def tsc_errors(cwd: Path) -> list[str]:
    """The compiler's errors that name a file of this task (an area still being filled elsewhere is not read)."""
    env = offline_env(os.environ, sys.executable)
    run = subprocess.run(
        ["npx", "--no-install", "tsc", "--noEmit"],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    mine = tuple(f"src/views/{v}." for v in VIEWS) + tuple(f"/views/{v}.ts" for v in VIEWS)
    return [
        line for line in run.stdout.splitlines() if line.startswith("src/") and any(m in line for m in mine)
    ]


def test_s1_the_key_match_is_a_compile_error(tmp_path_factory: pytest.TempPathFactory) -> None:
    require_toolchain()
    base = copy_console(tmp_path_factory.mktemp("y29-tsc-base") / "console")
    assert tsc_errors(base) == []

    missing = copy_console(tmp_path_factory.mktemp("y29-tsc-missing") / "console")
    edit(missing, "i18n/messages/ja/views/Search.ts", '  "views.search.title": "パラメータ探索",\n', "")
    errors = tsc_errors(missing)
    assert errors and any("views.search.title" in e for e in errors), errors

    extra = copy_console(tmp_path_factory.mktemp("y29-tsc-extra") / "console")
    edit(
        extra,
        "i18n/messages/ja/views/Operations.ts",
        '  "views.operations.title":',
        '  "views.operations.only_in_ja": "x",\n  "views.operations.title":',
    )
    errors = tsc_errors(extra)
    assert errors and any("views.operations.only_in_ja" in e for e in errors), errors

    only_en = copy_console(tmp_path_factory.mktemp("y29-tsc-en") / "console")
    edit(
        only_en,
        "i18n/messages/en/views/AsyncJobs.ts",
        '  "views.asyncJobs.title":',
        '  "views.asyncJobs.only_in_en": "x",\n  "views.asyncJobs.title":',
    )
    errors = tsc_errors(only_en)
    assert errors and any("views.asyncJobs.only_in_en" in e for e in errors), errors

    wrong = copy_console(tmp_path_factory.mktemp("y29-tsc-param") / "console")
    edit(
        wrong,
        "views/Pipelines.tsx",
        't("views.pipelines.stages.caption", { workflow: workflow.workflow_id })',
        't("views.pipelines.stages.caption", { wf: workflow.workflow_id })',
    )
    errors = tsc_errors(wrong)
    assert errors and any("Pipelines.tsx" in e for e in errors), errors


# a text written back into the source of a view: (view, old code, new code)
WRITTEN_BACK = [
    ("AsyncJobs", '{t("views.asyncJobs.title")}', "Inference jobs"),
    (
        "AsyncJobs",
        '<caption>{t("views.asyncJobs.table.caption")}</caption>',
        "<caption>Jobs, newest first</caption>",
    ),
    ("Operations", '{t("views.operations.title")}', "Operations"),
    ("Operations", 'label: t("views.operations.cancel_job.id_label"),', 'label: "Job id",'),
    ("Operations", 'title={t("views.operations.stop.title")}', 'title="Stop"'),
    ("Pipelines", '{t("views.pipelines.title")}', "Pipelines"),
    ("Pipelines", 'term="field.stage">{t("views.pipelines.stages.col_stage")}', 'term="field.stage">Stage'),
    ("Search", '{t("views.search.title")}', "Parameter search"),
    ("Search", 't("views.search.card.not_stopped")', '"not stopped"'),
    ("WorkflowDetail", 'title={t("views.workflowDetail.title")}', 'title="Pipeline workflow"'),
    (
        "Placeholder",
        '{t("views.placeholder.not_implemented", { task })}',
        "Not implemented yet: this view is planned in task {task}.",
    ),
]


@pytest.mark.parametrize(
    ("view", "old", "new"), WRITTEN_BACK, ids=[f"{v}: {n[:32]}" for v, _o, n in WRITTEN_BACK]
)
def test_the_scan_fails_when_a_text_is_written_back_into_the_view(
    tmp_path_factory: pytest.TempPathFactory, view: str, old: str, new: str
) -> None:
    require_toolchain()
    copy = copy_console(tmp_path_factory.mktemp("y29-scan") / "console")
    edit(copy, f"views/{view}.tsx", old, new)
    report = run_vitest(
        copy, copy.parent / "report.json", [f"src/views/{view}.test.tsx"], "texts are in the catalog"
    )
    failed = [t["name"] for t in report["tests"] if t["status"] == "failed"]
    assert report["exit_code"] != 0, f"{view}: the scan still passes with a text written back"
    assert any("no text is written into the source" in n for n in failed), (view, failed)


def test_the_key_check_fails_when_a_key_is_missing_from_japanese_at_run_time(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Besides the compiler: the run-time check of the catalog test fails on a Japanese message with another placeholder."""
    require_toolchain()
    copy = copy_console(tmp_path_factory.mktemp("y29-keys") / "console")
    edit(
        copy,
        "i18n/messages/ja/views/Search.ts",
        '"views.search.ranges.caption": "{loop} の探索範囲"',
        '"views.search.ranges.caption": "{ループ} の探索範囲"',
    )
    report = run_vitest(
        copy, copy.parent / "report.json", ["src/views/Search.test.tsx"], "texts are in the catalog"
    )
    failed = [t["name"] for t in report["tests"] if t["status"] == "failed"]
    assert report["exit_code"] != 0
    assert any("same keys and the same placeholders" in n for n in failed), failed
