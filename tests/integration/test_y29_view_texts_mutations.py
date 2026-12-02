"""Y29 mutation tests: a broken copy of the console must fail the checks (I03, ADR-0078 decision 2).

Moved verbatim out of `tests/integration/test_y29_view_texts.py`.
Each test copies the console (its `node_modules` linked, not copied), breaks one source in the copy and
runs the console tool (Vitest, the type check, lint or the console check) that must then fail. They are
slow, so they have their own file: a feature verify runs them when its task owns this file, and the
regression runs them all. Test names, parameters and ids are unchanged; the helpers and constants they
need are copied here (pytest's importlib mode: no shared test package). Without Node or
`console/node_modules` they FAIL with the reason (never skip), as in the source file.
"""


# ruff: noqa: E501  (test names and English sentences are quoted as they are)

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


WHOLE_SCREEN = "Japanese: the whole screen has no English sentence outside an identifier"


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
    for name in (
        "Y04_LIVE_FIXTURES",
        "Y09_LIVE_FIXTURES",
        "Y15_LIVE_FIXTURES",
        "Y22_LIVE_FIXTURES",
        "Y24_LIVE_FIXTURES",
    ):
        env.pop(name, None)
    command = ["npx", "--no-install", "vitest", "run", "--reporter=json", f"--outputFile={out}"]
    if name_filter is not None:
        command += ["-t", name_filter]
    run = subprocess.run(
        [*command, *files], cwd=cwd, env=env, capture_output=True, text=True, timeout=900, check=False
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


# (label, file, old, new, the test of the view that must FAIL)
BREAKS = [
    (
        "AsyncJobs: a hard-coded English caption",
        "views/AsyncJobs.tsx",
        '<caption>{t("views.asyncJobs.table.caption")}</caption>',
        "<caption>Asynchronous inference jobs, newest first</caption>",
        "AsyncJobs",
        "Japanese: the view's own texts are Japanese",
    ),
    (
        "Operations: the introduction is always English",
        "views/Operations.tsx",
        '{runsAs !== undefined ? t("views.operations.open") : t("views.operations.not_available")} {t("views.operations.each_one")}',
        '{runsAs !== undefined ? "Operations are open: anyone who can reach this port can run them." : t("views.operations.not_available")} {t("views.operations.each_one")}',
        "Operations",
        "Japanese: the view's own texts are Japanese",
    ),
    (
        "Operations: the confirmation drops the id element",
        "views/Operations.tsx",
        'rich(t, "views.operations.cancel_job.impact", { job: <code>{v.job_id}</code> })',
        'rich(t, "views.operations.cancel_job.impact", { job: v.job_id ?? "" })',
        "Operations",
        "Japanese: the confirmation of Cancel a job",
    ),
    (
        "Operations: the operations notice loses its meaning in Japanese",
        "i18n/messages/ja/views/Operations.ts",
        "操作は開放されています: このポートに到達できる人は誰でも実行できます。",
        "操作は開放されています。",
        "Operations",
        "Japanese: the view's own texts are Japanese",
    ),
    (
        "Operations: the problem of the reason is always English",
        "views/Operations.tsx",
        "return problem === null ? null : sayMsg(problem, t);",
        'return problem === null ? null : "at least 3 characters";',
        "Operations",
        "the problem of the reason",
    ),
    (
        "Pipelines: the stage notes are always English",
        "views/Pipelines.tsx",
        '<span className="hint">{t(STAGE_NOTE[stage.status])}</span>',
        '<span className="hint">running per the ledger (liveness not checked)</span>',
        "Pipelines",
        "Japanese: the view's own texts are Japanese",
    ),
    (
        "Search: the notice about optimistic values is English in Japanese",
        "views/Search.tsx",
        "{t(OPTIMISM_NOTICE_KEY)}",
        '{"The value chosen by the search is optimistic: it is the best of many dev tries, so it overstates what the model will do. It is a dev result, never an acceptance result, and no acceptance (holdout) value is shown here."}',
        "Search",
        "the notice about optimistic values is in Japanese too",
    ),
    (
        "Search: a value is translated (the stop reason)",
        "views/Search.tsx",
        "<span data-i18n-skip>{words(t, search.stop_reason)}</span>",
        '<span data-i18n-skip>{t("views.search.card.not_stopped")}</span>',
        "Search",
        "the values are the same in both languages",
    ),
    (
        "WorkflowDetail: the unreadable notice is English",
        "views/WorkflowDetail.tsx",
        '{t("views.workflowDetail.related.requests_unreadable")}',
        'Unreadable: the search trials could not be read, so nothing is said about them (this is not "none").',
        "WorkflowDetail",
        "Japanese: the unreadable notices are Japanese too",
    ),
    (
        "AsyncJobs: a Japanese message left in English (the whole screen)",
        "i18n/messages/ja/views/AsyncJobs.ts",
        '"views.asyncJobs.batch.hint": "行とチャンクの状態と件数のみを表示します。行、スコア、エラーの文は表示しません。",',
        '"views.asyncJobs.batch.hint": "State and counts of rows and chunks only: never a row, a score or an error text.",',
        "AsyncJobs",
        WHOLE_SCREEN,
    ),
    (
        "Pipelines: the English text changed (the existing test sees it)",
        "i18n/messages/en/views/Pipelines.ts",
        '"views.pipelines.stage_note.running": "running per the ledger (liveness not checked)"',
        '"views.pipelines.stage_note.running": "running per the ledger"',
        "Pipelines",
        "shows a running workflow, its stages and which stage is running",
    ),
    (
        "Placeholder: the task is dropped from the Japanese sentence",
        "i18n/messages/ja/views/Placeholder.ts",
        "この画面はタスク {task} で実装する予定です。",
        "この画面は実装する予定です。",
        "Placeholder",
        "says it in Japanese",
    ),
]


@pytest.mark.parametrize(
    ("label", "rel", "old", "new", "view", "failing"), BREAKS, ids=[b[0] for b in BREAKS]
)
def test_the_checks_fail_when_a_view_is_broken(
    tmp_path_factory: pytest.TempPathFactory,
    label: str,
    rel: str,
    old: str,
    new: str,
    view: str,
    failing: str,
) -> None:
    require_toolchain()
    copy = copy_console(tmp_path_factory.mktemp("y29-broken") / "console")
    edit(copy, rel, old, new)
    report = run_vitest(copy, copy.parent / "report.json", [f"src/views/{view}.test.tsx"])
    failed = [t["name"] for t in report["tests"] if t["status"] == "failed"]
    assert report["exit_code"] != 0, f"{label}: the checks still pass on broken source"
    assert any(failing in name for name in failed), (
        f"{label}: expected a failure of {failing!r}, got {failed[:4]}"
    )
