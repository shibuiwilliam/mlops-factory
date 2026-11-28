"""Y29-S2 (integration): six views drawn in English and in Japanese from the fixtures of their tests.

The Vitest files `console/src/views/{AsyncJobs,Operations,Pipelines,Search,WorkflowDetail,Placeholder}.test.tsx` are
run in full and asserted BY NAME. They draw each screen through `renderApp` (the real application, router, query
client and API client over a scripted fetch: no network) with the fixtures the existing tests of the views use:

* English (the default locale): every existing test of the view still passes with no edit to its expectations (the
  English catalog equals the old English), the catalog's own texts are on the screen, and the view shows no Japanese
  (the language select of the header names both languages in both and is outside the view);
* Japanese: the texts the VIEW itself owns are the Japanese messages and none of its English sentences is left; the
  values (ids, digests, states, links, parameter paths) are the same in both languages; the confirmation of an
  operation names the ids and the quoted reason as typed; the notice that anyone who can reach the port can operate
  is kept in meaning;
* the whole screen has no English sentence outside an identifier (`englishSentences`). That check also covers the
  shared components and charts, so it holds only when Y25 (components), Y26 (the other views) and Y30 (charts) have
  moved their texts too: it is run here, at verify time, after all of them finished, and it is not skipped.

The real backend is not used: the fixtures of the views are the recorded shapes of its answers (Y24-S2 replays the real
backend's answers for the 13 screens with `?lang=ja`). The run is not vacuous: the same run FAILS on copies of the source
broken in the ways that matter (a text written back into a view, a Japanese message left in English, an English message
changed).

These tests need Node, npm and `console/node_modules` (`make console-setup`); without them they FAIL with that message
(never skip).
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
from filelock import FileLock

from mlops_factory.console.webcheck import offline_env

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
VIEWS = ["AsyncJobs", "Operations", "Pipelines", "Search", "WorkflowDetail", "Placeholder"]
FILES = [f"src/views/{view}.test.tsx" for view in VIEWS]
# the tests of each view that draw it in both languages (Placeholder has its own three)
BOTH = {
    "AsyncJobs": (
        "AsyncJobs in both languages (Y29)",
        [
            "English: the existing texts, and no Japanese in the view",
            "Japanese: the view's own texts are Japanese and none of its English texts is left",
            "the values are the same in both languages: job ids, states, ids of the release and of the candidate",
            "Japanese: the case filter and the counts line name the case, and the store that does not exist is explained",
            "Japanese: an empty page says so in Japanese, and the loading line is Japanese",
            "Japanese: the whole screen has no English sentence outside an identifier",
        ],
    ),
    "Operations": (
        "Operations in both languages (Y29)",
        [
            "English: the existing texts, and no Japanese in the view",
            "Japanese: the view's own texts are Japanese and none of its English texts is left",
            "Japanese: with nobody resolved the introduction says the operations are not available and does not say they are open",
            "Japanese: while who operations run as is unknown, and when it cannot be read, the panels say so in Japanese",
            "en: the kill switch states and the resume panel",
            "ja: the kill switch states and the resume panel",
            "en: a Project says what an operation is not limited by",
            "ja: a Project says what an operation is not limited by",
            "ja: the permit note keeps the command and the review screen address as typed",
            "Japanese: the confirmation of Cancel a job says what will happen, with the id as typed and the reason as quoted",
            "Japanese: the confirmation of Cancel a workflow names the workflow in its own element",
            "ja: the confirmation of the review decision keeps the values and says what happens to the item",
            "ja: a reason code that does not fit the decision says so, with the allowed codes as values",
            *[
                f"{language}: the problem of the reason {n}, said in the language of the screen"
                for n, language in enumerate(("en", "ja", "en", "ja", "en", "ja"))
            ],
            "Japanese: the whole screen has no English sentence outside an identifier",
        ],
    ),
    "Pipelines": (
        "Pipelines in both languages (Y29)",
        [
            "English: the existing texts, and no Japanese in the view",
            "Japanese: the view's own texts are Japanese and none of its English texts is left",
            "the values are the same in both languages: ids, statuses, stages, links",
            "an empty list of stages is 'none' in English and 'なし' in Japanese",
            "Japanese: an empty list and a list that cannot be read say so in Japanese",
            "Japanese: the whole screen has no English sentence outside an identifier",
        ],
    ),
    "Search": (
        "Search in both languages (Y29)",
        [
            "English: the existing texts, and no Japanese in the view",
            "Japanese: the view's own texts are Japanese and none of its English texts is left",
            "the notice about optimistic values is in Japanese too, whatever the answer is (loading, failed, empty)",
            "the values are the same in both languages: loop ids, trial numbers, parameter paths, settings, decisions",
            "Japanese: the whole screen has no English sentence outside an identifier",
        ],
    ),
    "WorkflowDetail": (
        "WorkflowDetail in both languages (Y29)",
        [
            "English: the existing texts, and no Japanese anywhere on the screen",
            "Japanese: the screen's own texts are Japanese and none of its English texts is left",
            "the values are the same in both languages: the ids, the digests, the status and the links",
            "Japanese: the unreadable notices are Japanese too (not 'none')",
            "Japanese: the whole screen has no English sentence outside an identifier",
        ],
    ),
}
WHOLE_SCREEN = "Japanese: the whole screen has no English sentence outside an identifier"
# how many tests each view's own (existing) describe has: they run with the English locale and must all pass
EXISTING = {
    "AsyncJobs": 14,
    "Operations": 40,
    "Pipelines": 15,
    "Search": 18,
    "WorkflowDetail": 9,
}  # as before Y29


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


@pytest.fixture(scope="module")
def vitest(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, str]]:
    """The tests of the six views, run once per pytest session."""
    require_toolchain()
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    cache = shared / "y29-s2-vitest-result.json"
    with FileLock(str(shared / "y29-s2-vitest.lock"), timeout=1200):
        if not cache.is_file():
            out = tmp_path_factory.mktemp("y29-s2") / "report.json"
            report = run_vitest(CONSOLE, out, FILES)
            cache.write_text(
                json.dumps({"tests": report["tests"], "exit_code": report["exit_code"]}), encoding="utf-8"
            )
    loaded = json.loads(cache.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    tests = loaded["tests"]
    failed = [(t["file"], t["name"]) for t in tests if t["status"] != "passed"]
    assert failed == [], failed[:8]
    assert loaded["exit_code"] == 0
    return tests


def hits(tests: list[dict[str, str]], file: str, title: str) -> list[dict[str, str]]:
    return [t for t in tests if t["file"] == file and t["name"] == title]


# ----------------------------------------------------------------------------- the screens in both languages


@pytest.mark.parametrize("view", list(BOTH))
def test_each_view_is_drawn_in_english_and_in_japanese_and_every_check_passes(
    view: str, vitest: list[dict[str, str]]
) -> None:
    describe, titles = BOTH[view]
    for title in titles:
        found = hits(vitest, f"{view}.test.tsx", f"{describe} {title}")
        assert len(found) == 1, f"{view}: expected one test named {title!r}, found {len(found)}"
        assert found[0]["status"] == "passed", (view, title)


def test_the_placeholder_is_drawn_in_both_languages(vitest: list[dict[str, str]]) -> None:
    for title in (
        "says in English that the view is not built yet, with its task, and shows no data",
        "says it in Japanese, with the same task id, and no English sentence",
        "the not-found page of the application is this view, in the language of the address",
    ):
        found = hits(vitest, "Placeholder.test.tsx", f"Placeholder {title}")
        assert len(found) == 1 and found[0]["status"] == "passed", title


@pytest.mark.parametrize("view", list(EXISTING))
def test_english_the_existing_tests_of_each_view_all_pass_unchanged(
    view: str, vitest: list[dict[str, str]]
) -> None:
    """The tests that were there before the texts moved run with the default locale (English) and are all green."""
    own = [
        t
        for t in vitest
        if t["file"] == f"{view}.test.tsx" and t["name"].startswith((f"{view} ", f"{view}:"))
    ]
    own = [t for t in own if "(Y29)" not in t["name"]]
    assert len(own) >= EXISTING[view], (view, len(own))
    assert {t["status"] for t in own} == {"passed"}


def test_the_whole_screen_check_runs_for_every_view_with_data_and_is_not_skipped(
    vitest: list[dict[str, str]],
) -> None:
    for view, (describe, _titles) in BOTH.items():
        found = hits(vitest, f"{view}.test.tsx", f"{describe} {WHOLE_SCREEN}")
        assert len(found) == 1, view
        assert found[0]["status"] == "passed", f"{view}: an English sentence is left on the Japanese screen"
    assert {t["status"] for t in vitest} == {"passed"}  # nothing was skipped, todo or pending


def test_the_test_files_say_when_the_whole_screen_check_can_hold() -> None:
    """The check is written so that it becomes meaningful at the end, and the files say why (not a skip)."""
    for view in BOTH:
        text = (CONSOLE / "src" / "views" / f"{view}.test.tsx").read_text(encoding="utf-8")
        assert "EXPECTED TO HOLD ONLY AFTER Y25" in text, view
        assert "englishSentences(container)).toEqual([])" in text, view
        assert "it.skip" not in text and "it.todo" not in text and "describe.skip" not in text, view


# ----------------------------------------------------------------------------- the checks can fail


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
