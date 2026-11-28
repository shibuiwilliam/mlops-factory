"""Y29-S1: the texts of six views (AsyncJobs, Operations, Pipelines, Search, WorkflowDetail, Placeholder) are in the
English and Japanese catalogs (ADR-0074 decision 2).

What is checked, and how, with sources that do not share code with the implementation:

* the Vitest files of the six views are run (only their catalog tests) and asserted BY NAME to pass: the scanner
  (`console/src/i18n/scan.ts`) finds NO text written into the source of each view (a restored literal is found);
* the catalog files are read by a regex (not by the code under test): each view has its own file in both languages,
  every key is `views.<view>.<name>`, the keys of `en` and `ja` are the same, every message has the same
  `{placeholders}`, no key is defined twice, no `eslint-disable` is left in a catalog that is filled, and the Japanese
  of every message holds Japanese (except the few that are identifiers or commands, listed here with a reason);
* the English is UNCHANGED: sentences copied from the sources before the move are in the English catalog character for
  character (the existing tests of the views, which run with the English locale, check the screens);
* the compiler enforces the key match: `tsc` is run on COPIES with a key removed from `ja`, and a key added only to
  `en` (errors are read for the files of this task only, so a half-finished area elsewhere cannot hide or fake them);
* the scan is not vacuous: the Vitest run is repeated on COPIES where a text is written back into a view (an English
  JSX text, an attribute, a field of an object passed as a prop); it must FAIL.

These tests need Node, npm and `console/node_modules` (`make console-setup`); without them they FAIL with that message
(never skip).
"""

# ruff: noqa: E501  (the English sentences of the views are quoted as they are; a wrapped sentence would hide a change)

from __future__ import annotations

import html
import json
import os
import re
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
SRC = CONSOLE / "src"
MESSAGES = SRC / "i18n" / "messages"

# the view file -> the prefix of its keys
VIEWS = {
    "AsyncJobs": "asyncJobs",
    "Operations": "operations",
    "Pipelines": "pipelines",
    "Search": "search",
    "WorkflowDetail": "workflowDetail",
    "Placeholder": "placeholder",
}
TEST_FILES = [f"src/views/{view}.test.tsx" for view in VIEWS]
MIN_KEYS = {
    "AsyncJobs": 55,
    "Operations": 60,
    "Pipelines": 55,
    "Search": 55,
    "WorkflowDetail": 10,
    "Placeholder": 1,
}
JAPANESE = re.compile("[\u3040-\u30ff\u4e00-\u9fff\u301c]")  # kana, kanji and the wave dash
# Japanese messages that hold no Japanese on purpose: a command or an identifier shape, a product name and a number
NO_JAPANESE_BECAUSE = {
    "views.search.card.adopted_then": "an arrow between two trial numbers, a separator with no word",
    "views.search.ranges.choice_sep": "a comma between two values of a choice, a separator with no word",
    "views.search.trials.param_sep": "a semicolon between two parameters, a separator with no word",
    "views.search.card.study_sep": "a Japanese comma between two counts, a separator with no word",
    "views.asyncJobs.table.http": "an HTTP status line: the protocol name and the status number",
    "views.asyncJobs.table.release": "the word release is kept in English (ADR-0074 terminology)",
    "views.operations.kill.heading": "kill switch is kept in English (ADR-0074 terminology)",
    "views.operations.permits.heading": "release permit is kept in English",
    "views.operations.permits.title": "permit is kept in English",
    "views.operations.cancel_workflow.id_hint": "the shape of a workflow id, an identifier",
    "views.pipelines.card.temporal_ui": "Temporal UI is a product name",
    "views.pipelines.last.col_workflow": "workflow is kept in English",
    "views.pipelines.stages.col_stage": "stage is kept in English",
}
# English sentences as they were written in the views before the texts moved (a sample from each view)
ENGLISH_BEFORE = {
    "views.placeholder.not_implemented": "Not implemented yet: this view is planned in task {task}.",
    "views.workflowDetail.title": "Pipeline workflow",
    "views.workflowDetail.related.requests_none": "none: no search trial of an improvement request names this workflow",
    "views.workflowDetail.related.jobs_none": "none that exist in the ledger",
    "views.search.optimistic_notice": (
        "The value chosen by the search is optimistic: it is the best of many dev tries, so it overstates what the "
        "model will do. It is a dev result, never an acceptance result, and no acceptance (holdout) value is shown here."
    ),
    "views.search.title": "Parameter search",
    "views.search.empty": "No parameter search has been recorded.",
    "views.search.trials.col_dev_value": "Dev value (optimistic)",
    "views.search.card.incumbent": "; the incumbent is trial {n}",
    "views.pipelines.hint": "A cache hit reused an earlier result: it is not a new training and it spent no time or memory.",
    "views.pipelines.stage_note.running": "running per the ledger (liveness not checked)",
    "views.pipelines.stage_note.hit": "cache hit: reused from the stage cache, not a new training",
    "views.pipelines.workflows.empty": "No workflow has been recorded.",
    "views.pipelines.temporal.states_hint": (
        "Workflow states below come from the ledger's record of each workflow, not from Temporal's own history."
    ),
    "views.asyncJobs.title": "Inference jobs",
    "views.asyncJobs.table.caption": "Asynchronous inference jobs, newest first",
    "views.asyncJobs.table.key_chosen": "yes (the key is not shown)",
    "views.asyncJobs.table.key_not_chosen": "no, the console made one",
    "views.asyncJobs.async.counts_case": (
        "Counts cover every status of case {case}; the status filter does not change them."
    ),
    "views.asyncJobs.store.absent": (
        "the job store does not exist: the job API was not used here (this is not an empty list)"
    ),
    "views.operations.open": "Operations are open: anyone who can reach this port can run them.",
    "views.operations.not_available": (
        "Operations are not available on this console: it has no operating actor, so every control is disabled."
    ),
    "views.operations.each_one": (
        "Each one shows what it will do, asks you to confirm, runs as the console's operating actor, is decided by "
        "the operation policy and is written to the audit log. Contracts, evaluation criteria, approval policy and "
        "budget caps cannot be changed here."
    ),
    "views.operations.locked.pending": "Operations are disabled until the console says who they run as.",
    "views.operations.stop.impact": (
        "Sets the kill switch now. Every active job is stopped (only processes the ledger proves to be ours; "
        "anything else is marked lost and left running) and new work is refused until someone resumes."
    ),
    "views.operations.cancel_job.impact": "Cancels job {job}. A job that has already ended is left as it is.",
    "views.operations.review.intro": (
        "Open the item on the review screen (:8200) first: the console shows no input and takes no label, so "
        "labelling, correcting and second reviews stay there. The review role is checked for the operating actor."
    ),
    "views.operations.review.hold_effect": "The item stays in the queue.",
    "views.operations.reason_code.problem": "a {action} takes one of: {allowed}",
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


@pytest.fixture(scope="module")
def vitest(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, str]]:
    """The catalog tests of the six views, run once per pytest session (the scan and the key match)."""
    require_toolchain()
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    cache = shared / "y29-s1-vitest-result.json"
    with FileLock(str(shared / "y29-s1-vitest.lock"), timeout=900):
        if not cache.is_file():
            out = tmp_path_factory.mktemp("y29-s1") / "report.json"
            report = run_vitest(CONSOLE, out, TEST_FILES, "texts are in the catalog")
            assert report["numFailedTests"] == 0, [t for t in report["tests"] if t["status"] == "failed"][:5]
            assert report["exit_code"] == 0
            cache.write_text(json.dumps(report["tests"]), encoding="utf-8")
    loaded = json.loads(cache.read_text(encoding="utf-8"))
    assert isinstance(loaded, list)
    return loaded


def passed(tests: list[dict[str, str]], file: str, title: str) -> None:
    hits = [t for t in tests if t["file"] == file and title in t["name"]]
    assert len(hits) == 1, f"{file}: expected one test named {title!r}, found {len(hits)}"
    assert hits[0]["status"] == "passed", f"{file}: {title!r} did not pass: {hits[0]}"


# ----------------------------------------------------------------------------- the scan


@pytest.mark.parametrize("view", list(VIEWS))
def test_s1_the_scan_of_the_view_finds_no_written_text(view: str, vitest: list[dict[str, str]]) -> None:
    passed(
        vitest,
        f"{view}.test.tsx",
        f"{view} texts are in the catalog (Y29) no text is written into the source",
    )


@pytest.mark.parametrize("view", list(VIEWS))
def test_s1_the_catalog_test_of_the_view_checks_the_keys_and_placeholders(
    view: str, vitest: list[dict[str, str]]
) -> None:
    passed(
        vitest,
        f"{view}.test.tsx",
        f"{view} texts are in the catalog (Y29) English and Japanese have the same keys and the same placeholders"
        if view != "Placeholder"
        else "Placeholder texts are in the catalog (Y29) English and Japanese have the same keys and placeholders",
    )


def test_s1_the_scanned_files_are_the_views_and_nothing_else_is_scanned_in_their_place() -> None:
    """The scan test of each view names its own source file (a test that scans another file would pass vacuously)."""
    for view in VIEWS:
        text = (SRC / "views" / f"{view}.test.tsx").read_text(encoding="utf-8")
        assert f'scanFiles(["src/views/{view}.tsx"])' in text, view
        assert (SRC / "views" / f"{view}.tsx").is_file()


# ----------------------------------------------------------------------------- the catalogs, read by a regex

ENTRY = re.compile(
    r"""^\s*"(?P<key>[A-Za-z][\w.]*)":\s*"""
    r"""(?P<value>(?:"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')(?:\s*\+\s*(?:"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'))*)\s*,\s*$""",
    flags=re.MULTILINE,
)
PIECE = re.compile(r""""((?:[^"\\]|\\.)*)"|'((?:[^'\\]|\\.)*)'""")


def unescape(text: str) -> str:
    return re.sub(r"\\(.)", lambda m: {"n": "\n", "t": "\t"}.get(m.group(1), m.group(1)), text)


def read_catalog(language: str, view: str) -> tuple[list[str], dict[str, str]]:
    """The keys (in order, with repeats) and the values of one view's catalog file."""
    text = (MESSAGES / language / "views" / f"{view}.ts").read_text(encoding="utf-8")
    keys = re.findall(r'^\s*"([A-Za-z][\w.]*)":', text, flags=re.MULTILINE)
    values = {}
    for found in ENTRY.finditer(text):
        pieces = PIECE.findall(found.group("value"))
        values[found.group("key")] = "".join(unescape(a or b) for a, b in pieces)
    return keys, values


def placeholders(text: str) -> list[str]:
    return sorted(re.findall(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", text))


@pytest.mark.parametrize("view", list(VIEWS))
def test_s1_the_catalogs_of_the_view_have_the_same_keys_under_its_own_prefix(view: str) -> None:
    prefix = f"views.{VIEWS[view]}."
    en_keys, en = read_catalog("en", view)
    ja_keys, ja = read_catalog("ja", view)
    assert len(en_keys) >= MIN_KEYS[view], (view, len(en_keys))
    assert len(en_keys) == len(set(en_keys)), f"{view}: a key is defined twice in en"
    assert len(ja_keys) == len(set(ja_keys)), f"{view}: a key is defined twice in ja"
    assert sorted(en_keys) == sorted(ja_keys), f"{view}: the keys differ between en and ja"
    assert all(k.startswith(prefix) for k in en_keys), [k for k in en_keys if not k.startswith(prefix)]
    # every key has a value the regex could read (a value of another shape would hide a key from the checks below)
    assert sorted(en) == sorted(en_keys), sorted(set(en_keys) - set(en))
    assert sorted(ja) == sorted(ja_keys), sorted(set(ja_keys) - set(ja))
    for key in en:
        assert en[key].strip() != "" and ja[key].strip() != "", key
        assert placeholders(en[key]) == placeholders(ja[key]), f"{key}: the placeholders differ"
    for text in (
        (MESSAGES / "en" / "views" / f"{view}.ts").read_text(encoding="utf-8"),
        (MESSAGES / "ja" / "views" / f"{view}.ts").read_text(encoding="utf-8"),
    ):
        assert "eslint-disable" not in text, f"{view}: the stub's lint exception is left in a filled catalog"


@pytest.mark.parametrize("view", list(VIEWS))
def test_s1_every_japanese_message_holds_japanese_unless_it_is_an_identifier(view: str) -> None:
    _keys, en = read_catalog("en", view)
    _keys, ja = read_catalog("ja", view)
    for key, text in ja.items():
        if key in NO_JAPANESE_BECAUSE:
            assert len(NO_JAPANESE_BECAUSE[key].split()) >= 3
            continue
        assert JAPANESE.search(text), (
            f"{key}: the Japanese message holds no Japanese: {text!r} (English: {en[key]!r})"
        )
    # the exceptions are real: each is a key of one of these views
    all_keys = {k for view_name in VIEWS for k in read_catalog("ja", view_name)[1]}
    assert set(NO_JAPANESE_BECAUSE) <= all_keys


def test_s1_the_japanese_keeps_the_terms_that_stay_in_english_and_translates_the_rest() -> None:
    """The shared terminology of ADR-0074 (kept in English: workflow, stage, release, permit, kill switch, review...)."""
    _k, ops = read_catalog("ja", "Operations")
    assert "kill switch" in ops["views.operations.kill.set"]
    assert "ジョブ" in ops["views.operations.cancel_job.title"]  # job -> ジョブ
    assert "workflow" in ops["views.operations.cancel_workflow.title"]  # workflow stays
    _k, async_jobs = read_catalog("ja", "AsyncJobs")
    assert "推論" in async_jobs["views.asyncJobs.title"] and "ジョブ" in async_jobs["views.asyncJobs.title"]
    assert "候補" in async_jobs["views.asyncJobs.batch_table.col_candidate"]  # candidate -> 候補
    _k, search = read_catalog("ja", "Search")
    assert "探索" in search["views.search.title"]
    assert "受入評価" in search["views.search.optimistic_notice"]  # acceptance -> 受入評価
    assert "holdout" in search["views.search.optimistic_notice"]  # holdout stays
    _k, pipelines = read_catalog("ja", "Pipelines")
    assert "台帳" in pipelines["views.pipelines.card.basis_recorded"]  # ledger -> 台帳
    assert "パイプライン" in pipelines["views.pipelines.title"]


def test_s1_the_operations_notice_keeps_its_meaning_in_japanese() -> None:
    """ADR-0073 decision 9: anyone who can reach the port can operate; every operation is confirmed and audited; the
    contracts, criteria, approval policy and budget caps cannot be changed here. The Japanese must say each of them."""
    _k, ja = read_catalog("ja", "Operations")
    assert "このポートに到達できる人は誰でも実行できます" in ja["views.operations.open"]
    assert "開放" in ja["views.operations.open"]
    each = ja["views.operations.each_one"]
    for word in ("確認", "操作の主体", "監査ログ", "契約", "評価基準", "承認", "予算", "変更できません"):
        assert word in each, word
    not_available = ja["views.operations.not_available"]
    assert "利用できません" in not_available and "無効" in not_available
    # a disabled control never reads as an authorization
    assert "安全" not in "".join(ja.values()) and "認証済み" not in "".join(ja.values())
    assert "{actor}" not in "".join(ja.values())


@pytest.mark.parametrize("view", list(VIEWS))
def test_s1_the_english_is_unchanged(view: str) -> None:
    _keys, en = read_catalog("en", view)
    sample = {k: v for k, v in ENGLISH_BEFORE.items() if k in en}
    assert sample, view
    for key, text in sample.items():
        assert en[key] == text, key


def test_s1_every_sample_of_the_old_english_is_in_a_catalog() -> None:
    present = {k for view in VIEWS for k in read_catalog("en", view)[1]}
    assert set(ENGLISH_BEFORE) <= present, sorted(set(ENGLISH_BEFORE) - present)


def test_s1_the_sources_use_only_their_own_keys_and_every_key_is_used() -> None:
    """A key of the catalog that no source uses is dead text; a view reads its own catalog (the shell's words are `shell.*`)."""
    for view, prefix in VIEWS.items():
        source = (SRC / "views" / f"{view}.tsx").read_text(encoding="utf-8")
        used = set(re.findall(r'"(views\.[A-Za-z]+\.[\w.]+)"', source))
        own = set(read_catalog("en", view)[1])
        foreign = {k for k in used if not k.startswith(f"views.{prefix}.")}
        assert foreign == set(), (view, foreign)
        assert used <= own, (
            view,
            sorted(used - own),
        )  # a key that does not exist throws when the screen is drawn
        assert own - used == set(), f"{view}: keys no source uses: {sorted(own - used)}"


# ----------------------------------------------------------------------------- the compiler and broken copies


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


# ----------------------------------------------------------------------------- terminology and the English, standing guards

# Words that a review of the Japanese ruled out (one term for one thing): the operating actor is `操作の主体`, a stage of a
# pipeline stays `stage`, a version is `版`, the search is `探索` (not `検索`), a workflow after Japanese has a space.
FORBIDDEN_JAPANESE = {
    "ステップ": "a stage is `stage`",
    "実行主体": "the operating actor is `操作の主体`",
    "検索で選": "the search of parameters is `探索`, not `検索`",
    "バージョン": "a version is `版`",
    "有効です（稼働": "a job that is active is `実行中として記録`, not `有効`",
    "採用された探索範囲": "an admitted range is not `採用` (that is the adopted trial)",
    "レビュー": "review stays `review`",
}
FORBIDDEN_PATTERNS = {
    r"[ぁ-んァ-ヶ一-龥]workflow": "a kept-English term has a space after Japanese: `の workflow`",
    r"workflow[ぁ-んァ-ヶ一-龥]": "a kept-English term has a space before Japanese: `workflow の`",
    r"[ぁ-んァ-ヶ一-龥](?:stage|release|permit|review|ID)\b": "a kept-English term has a space after Japanese",
    r"(?<![A-Za-z])(?:stage|release|permit|review|ID)[ぁ-んァ-ヶ一-龥]": "a kept-English term has a space before Japanese",
}


@pytest.mark.parametrize("view", list(VIEWS))
def test_s1_the_japanese_uses_one_term_for_one_thing(view: str) -> None:
    _keys, ja = read_catalog("ja", view)
    for key, text in ja.items():
        for word, why in FORBIDDEN_JAPANESE.items():
            assert word not in text, f"{key}: {word!r} ({why}): {text!r}"
        for pattern, why in FORBIDDEN_PATTERNS.items():
            assert re.search(pattern, text) is None, f"{key}: {why}: {text!r}"
    # an attempt is `試み` and a trial is `試行`: the word for an attempt is never the word for a trial
    for key in ("views.asyncJobs.job.attempt", "views.pipelines.card.attempt"):
        for name in VIEWS:
            if key in read_catalog("ja", name)[1]:
                assert read_catalog("ja", name)[1][key] == "試み", key
    _k, search = read_catalog("ja", "Search")
    assert search["views.search.card.incumbent"] == "。現時点の最良は試行 {n} です"
    assert search["views.search.optimistic_notice"].startswith("探索で選ばれた値は楽観的です。")


def head_norm(text: str) -> str:
    """A text as compared with the old source: entities decoded, one space, none before punctuation."""
    text = re.sub(r"\s+", " ", html.unescape(text)).strip()
    text = re.sub(r" ([;:,.)…])", r"\1", text)
    return re.sub(r"\( ", "(", text)


# a message that is put together from several texts of the old source (a sentence the old code built with a value that is
# now a placeholder or a separate message): each fragment must be in the old source, and the fragments make the message
COMPOSED = {
    "views.asyncJobs.async.loading": ["Loading", "the jobs", "…"],
    "views.asyncJobs.batch.loading": ["Loading", "the batch jobs", "…"],
    "views.asyncJobs.async.counts_all": [
        "Counts cover every status of",
        "all cases",
        "; the status filter does not change them.",
    ],
    "views.asyncJobs.async.counts_case": ["Counts cover every status of", "case"],
}
# an old text that the move split in two messages (one message per sentence): both must be in the catalog
SPLIT_IN_THE_CATALOG = {
    "Clears the kill switch: new work is accepted again. Reason:": [
        "Clears the kill switch: new work is accepted again.",
        "Reason:",
    ],
}
# old texts that are not console text any more: a state name, a screen key and a command are code constants now
NOT_IN_THE_CATALOG = {
    "unreadable": "the state name passed to the badge (a constant of the view)",
    "Operations": "the key of the screen in the table of screens without a chart (a constant of the view)",
    "factory permit ...": "the command shown in code (a constant of the view; the message names it as {command})",
    "Pipelines": "the breadcrumb: the shell's word (shell.nav.pipelines)",
}


@pytest.mark.parametrize("view", list(VIEWS))
def test_s1_every_english_message_is_the_old_english_of_its_view(view: str) -> None:
    """Direction one: no English message says anything the old source did not (a typo or a reworded sentence fails)."""
    _keys, en = read_catalog("en", view)
    head = head_norm(" ".join(HEAD_ENGLISH[view]["literals"]))
    for key, message in en.items():
        for piece in re.split(r"\{[A-Za-z_]\w*\}", message):
            piece = head_norm(piece)
            if not re.search(r"[A-Za-z]", piece) or piece in head:
                continue
            fragments = COMPOSED.get(key)
            assert fragments is not None, f"{key}: not in the old source of {view}: {piece!r}"
            assert all(head_norm(f) in head for f in fragments if re.search(r"[A-Za-z]", f)), key
            assert head_norm(" ".join(fragments)) == piece, key


@pytest.mark.parametrize("view", list(VIEWS))
def test_s1_no_old_english_text_was_dropped(view: str) -> None:
    """Direction two: every text the old screen showed is in the English catalog (nothing was lost in the move)."""
    _keys, en = read_catalog("en", view)
    catalog = head_norm(" ".join(re.sub(r"\{[A-Za-z_]\w*\}", "", m) for m in en.values()))
    for text in HEAD_ENGLISH[view]["prose"]:
        shown = head_norm(re.sub(r"^·\s*", "", text))
        if text in SPLIT_IN_THE_CATALOG:
            parts = SPLIT_IN_THE_CATALOG[text]
            assert all(head_norm(part) in catalog for part in parts), text
            assert head_norm(" ".join(parts)) == shown, text
            continue
        if text in NOT_IN_THE_CATALOG:
            assert len(NOT_IN_THE_CATALOG[text].split()) >= 3
            continue
        assert shown in catalog, f"{view}: the old text {text!r} is not in the English catalog"


def test_s1_the_fixture_of_the_old_english_is_not_vacuous() -> None:
    assert set(HEAD_ENGLISH) == set(VIEWS)
    assert sum(len(x["literals"]) for x in HEAD_ENGLISH.values()) > 400
    assert sum(len(x["prose"]) for x in HEAD_ENGLISH.values()) > 150
    # a made-up sentence is not covered, so the two checks above can fail
    head = head_norm(" ".join(HEAD_ENGLISH["Search"]["literals"]))
    assert head_norm("The value chosen by the search is pessimistic") not in head
    assert head_norm("No parameter search has been recorded.") in head


# --- the standing fixture of the English of the six views as they were before the texts moved (HEAD of M10 start).
# `literals`: every string literal and JSX text with a letter, in source order (a text once); `prose`: the texts the screen
# showed (the scanner's findings) and every literal of three words or more. Generated once; edit only with the sources.
HEAD_ENGLISH: dict[str, dict[str, list[str]]] = {
    "AsyncJobs": {
        "literals": [
            "queued",
            "running",
            "succeeded",
            "failed",
            "cancelled",
            "expired",
            "deleted",
            "completed",
            "tolerance_exceeded",
            "store",
            "the job store exists",
            "the job store does not exist: the job API was not used here (this is not an empty list)",
            "the job store cannot be read",
            "not recorded",
            "status",
            "Loading",
            "rows",
            "true",
            "Asynchronous inference jobs, newest first",
            "concept.job",
            "Job",
            "field.status",
            "Status",
            "metric.record_count",
            "Records",
            "field.client_chosen_key",
            "Client-chosen key",
            "field.release_and_candidate",
            "Release and candidate",
            "field.result_stored",
            "Result",
            "field.times",
            "Times",
            "none",
            "row",
            "job",
            "case",
            "· attempt",
            "hint",
            "HTTP",
            "yes (the key is not shown)",
            "no, the console made one",
            "release: not recorded",
            "release",
            "candidate: not recorded",
            "candidate",
            "· model version",
            "a result is stored",
            "no result is stored",
            "created",
            "started",
            "finished",
            "deadline",
            "Batch jobs, newest first",
            "metric.row_count",
            "Rows",
            "metric.chunk_count",
            "Chunks",
            "metric.committed_chunk_count",
            "Committed chunks",
            "metric.failed_row_count",
            "Failed rows",
            "concept.candidate",
            "Candidate",
            "flag",
            "cancel requested",
            "ended",
            "jobs-async",
            "panel",
            "async-jobs",
            "concept.async_job",
            "Asynchronous inference jobs",
            "State and counts only. A job&apos;s records, its result, its owner and its idempotency key are never shown, nor anything derived from the key: only whether the client chose one.",
            "filters",
            "Case",
            "all cases",
            "control.case_filter",
            "all statuses",
            "control.status_filter",
            "notice notice-warn",
            "note",
            "the jobs",
            "Job store:",
            "concept.job_store",
            "plain",
            "Counts cover every status of",
            "; the status filter does not change them.",
            "word",
            "Jobs that could not be read:",
            "metric.refused",
            "Asynchronous jobs",
            "No job on this page.",
            "batch",
            "batchstatus",
            "jobs-batch",
            "batch-jobs",
            "concept.batch_job",
            "Batch jobs",
            "State and counts of rows and chunks only: never a row, a score or an error text.",
            "the batch jobs",
            "Batch jobs that could not be read:",
            "No batch job on this page.",
            "jobs-title",
            "screen.jobs",
            "Inference jobs",
        ],
        "prose": [
            "; the status filter does not change them.",
            "Asynchronous inference jobs",
            "Asynchronous inference jobs, newest first",
            "Asynchronous jobs",
            "Batch jobs",
            "Batch jobs that could not be read:",
            "Batch jobs, newest first",
            "Candidate",
            "Case",
            "Chunks",
            "Client-chosen key",
            "Committed chunks",
            "Counts cover every status of",
            "Failed rows",
            "HTTP",
            "Inference jobs",
            "Job",
            "Job store:",
            "Jobs that could not be read:",
            "Loading",
            "No batch job on this page.",
            "No job on this page.",
            "Records",
            "Release and candidate",
            "Result",
            "Rows",
            "State and counts of rows and chunks only: never a row, a score or an error text.",
            "State and counts only. A job&apos;s records, its result, its owner and its idempotency key are never shown, nor anything derived from the key: only whether the client chose one.",
            "Status",
            "Times",
            "a result is stored",
            "all cases",
            "all statuses",
            "cancel requested",
            "candidate: not recorded",
            "case",
            "created",
            "deadline",
            "ended",
            "finished",
            "no result is stored",
            "no, the console made one",
            "not recorded",
            "release",
            "release: not recorded",
            "started",
            "the batch jobs",
            "the job store cannot be read",
            "the job store does not exist: the job API was not used here (this is not an empty list)",
            "the job store exists",
            "the jobs",
            "yes (the key is not shown)",
            "· attempt",
            "· model version",
        ],
    },
    "Operations": {
        "literals": [
            "reason",
            "Reason",
            "field.reason_text",
            "text",
            "One plain line (3 to 200 characters). It is written to the audit log.",
            "hold",
            "a",
            "takes one of:",
            "quoted",
            "pm_",
            "Operations are disabled: who they would run as could not be read.",
            "Operations are disabled until the console says who they run as.",
            "operations-title",
            "screen.operations",
            "Operations",
            "hint",
            "Operations are open: anyone who can reach this port can run them.",
            "Operations are not available on this console: it has no operating actor, so every control is disabled.",
            "Each one shows what it will do, asks you to confirm, runs as the console&apos;s operating actor, is decided by the operation policy and is written to the audit log. Contracts, evaluation criteria, approval policy and budget caps cannot be changed here.",
            "status",
            "Checking who operations run as…",
            "notice notice-info",
            "note",
            "true",
            "ops-kill-title",
            "panel",
            "kill-switch",
            "concept.kill_switch",
            "Kill switch",
            "The kill switch is one flag for the whole factory, not limited to",
            ": Stop and Resume apply to every project.",
            "unknown",
            "set",
            "The kill switch is set.",
            "clear",
            "The kill switch is clear.",
            "The kill switch state is unknown (it could not be read or is not measured).",
            "ops-resume",
            "Resume",
            "operation.resume",
            "resume",
            "Clears the kill switch. Work that the stop cancelled is not restarted.",
            "Resume is factory-wide, not limited to",
            ": new work is accepted again for every project.",
            "Clears the kill switch: new work is accepted again. Reason:",
            "ops-stop",
            "Stop",
            "operation.stop",
            "stop",
            "Sets the kill switch and stops the active jobs. Resuming is a separate operation.",
            "Stop is factory-wide, not limited to",
            ": the active jobs of every project are stopped and new work is refused for every project.",
            "Sets the kill switch now. Every active job is stopped (only processes the ledger proves to be ours; anything else is marked lost and left running) and new work is refused until someone resumes.",
            "Reason:",
            "Stop everything",
            "ops-cancel-title",
            "cancel",
            "concept.cancel",
            "Cancel",
            "A job id or a workflow id names one job or workflow of any project; it is not limited to",
            "ops-cancel-job",
            "Cancel a job",
            "operation.cancel_job",
            "job",
            "Cancels one ledger job. A running job is stopped only when the ledger proves the process is ours.",
            "job_id",
            "Job id",
            "field.job_id",
            "job- and 16 hex characters",
            "This job is named by its id; it is not limited to",
            "Cancels job",
            ". A job that has already ended is left as it is.",
            "Cancel the job",
            "ops-cancel-workflow",
            "Cancel a workflow",
            "operation.cancel_workflow",
            "workflow",
            "Asks Temporal to cancel one pipeline workflow: its running stage gets SIGTERM, a grace period, then SIGKILL, and the outputs are quarantined.",
            "workflow_id",
            "Workflow id",
            "field.workflow_id",
            "pipeline-<case>-<digits>",
            "This workflow is named by its id; it is not limited to",
            "Requests cancellation of workflow",
            ". A workflow that is not running is left as it is.",
            "Cancel the workflow",
            "ops-permit-title",
            "permits",
            "concept.permit",
            "Release permits",
            "Release permits are view-only here. A permit is issued and revoked with the CLI (",
            "factory permit ...",
            ") or on the review screen (:8200), each with its own authentication; the console has no control for either.",
            "ops-permit-list",
            "Permits",
            "Permit ids and their status are read from the same source as the Release view.",
            "ops-review-title",
            "review",
            "concept.review_queue",
            "Review queue",
            "An item id names one review item of any project; it is not limited to",
            "ops-review-decide",
            "Hold or reject an item",
            "operation.review_decide",
            "Open the item on the review screen (:8200) first: the console shows no input and takes no label, so labelling, correcting and second reviews stay there. The review role is checked for the operating actor.",
            "item_id",
            "Item id",
            "field.item_id",
            "ri- and 24 hex characters",
            "expected_revision",
            "Revision you saw",
            "field.expected_revision",
            "number",
            "the item's revision on the review screen (0 for a new item)",
            "action",
            "Decision",
            "field.review_decision",
            "select",
            "reject",
            "Reason code",
            "field.review_reason_code",
            "This item is named by its id; it is not limited to",
            "Records the decision",
            "for item",
            "(revision",
            ") with the reason code",
            "The item stays in the queue.",
            "The item leaves the labelling queue.",
            "Record the decision",
            "the reason code is not one of the choices",
        ],
        "prose": [
            "(revision",
            ") or on the review screen (:8200), each with its own authentication; the console has no control for either.",
            ") with the reason code",
            ". A job that has already ended is left as it is.",
            ". A workflow that is not running is left as it is.",
            ": Stop and Resume apply to every project.",
            ": new work is accepted again for every project.",
            ": the active jobs of every project are stopped and new work is refused for every project.",
            "A job id or a workflow id names one job or workflow of any project; it is not limited to",
            "A job id or a workflow id names one job or workflow of any project; it is not limited to .",
            "An item id names one review item of any project; it is not limited to",
            "An item id names one review item of any project; it is not limited to .",
            "Asks Temporal to cancel one pipeline workflow: its running stage gets SIGTERM, a grace period, then SIGKILL, and the outputs are quarantined.",
            "Cancel",
            "Cancel a job",
            "Cancel a workflow",
            "Cancel the job",
            "Cancel the workflow",
            "Cancels job",
            "Cancels one ledger job. A running job is stopped only when the ledger proves the process is ours.",
            "Checking who operations run as…",
            "Clears the kill switch. Work that the stop cancelled is not restarted.",
            "Clears the kill switch: new work is accepted again. Reason:",
            "Decision",
            "Each one shows what it will do, asks you to confirm, runs as the console&apos;s operating actor, is decided by the operation policy and is written to the audit log. Contracts, evaluation criteria, approval policy and budget caps cannot be changed here.",
            "Hold or reject an item",
            "Item id",
            "Job id",
            "Kill switch",
            "One plain line (3 to 200 characters). It is written to the audit log.",
            "Open the item on the review screen (:8200) first: the console shows no input and takes no label, so labelling, correcting and second reviews stay there. The review role is checked for the operating actor.",
            "Operations",
            "Operations are disabled until the console says who they run as.",
            "Operations are disabled: who they would run as could not be read.",
            "Operations are not available on this console: it has no operating actor, so every control is disabled.",
            "Operations are open: anyone who can reach this port can run them.",
            "Permit ids and their status are read from the same source as the Release view.",
            "Permits",
            "Reason code",
            "Record the decision",
            "Records the decision",
            "Release permits",
            "Release permits are view-only here. A permit is issued and revoked with the CLI (",
            "Requests cancellation of workflow",
            "Resume",
            "Resume is factory-wide, not limited to",
            "Resume is factory-wide, not limited to : new work is accepted again for every project.",
            "Review queue",
            "Revision you saw",
            "Sets the kill switch and stops the active jobs. Resuming is a separate operation.",
            "Sets the kill switch now. Every active job is stopped (only processes the ledger proves to be ours; anything else is marked lost and left running) and new work is refused until someone resumes.",
            "Stop",
            "Stop everything",
            "Stop is factory-wide, not limited to",
            "Stop is factory-wide, not limited to : the active jobs of every project are stopped and new work is refused for every project.",
            "The item leaves the labelling queue.",
            "The item stays in the queue.",
            "The kill switch is clear.",
            "The kill switch is one flag for the whole factory, not limited to",
            "The kill switch is one flag for the whole factory, not limited to : Stop and Resume apply to every project.",
            "The kill switch is set.",
            "The kill switch state is unknown (it could not be read or is not measured).",
            "This item is named by its id; it is not limited to",
            "This item is named by its id; it is not limited to .",
            "This job is named by its id; it is not limited to",
            "This job is named by its id; it is not limited to .",
            "This workflow is named by its id; it is not limited to",
            "This workflow is named by its id; it is not limited to .",
            "Workflow id",
            "factory permit ...",
            "for item",
            "job- and 16 hex characters",
            "pipeline-<case>-<digits>",
            "ri- and 24 hex characters",
            "takes one of:",
            "the item's revision on the review screen (0 for a new item)",
            "the reason code is not one of the choices",
        ],
    },
    "Pipelines": {
        "literals": [
            "status",
            "not started",
            "running per the ledger (liveness not checked)",
            "ran (a new run of the stage)",
            "cache hit: reused from the stage cache, not a new training",
            "failed",
            "cancelled",
            "status not recognised (not shown as a failure)",
            "rows",
            "Stages of",
            "field.stage",
            "Stage",
            "field.status",
            "Status",
            "field.trained",
            "Trained",
            "field.cache_key",
            "Cache key",
            "metric.wall_seconds",
            "Time",
            "metric.peak_rss_mib",
            "Peak memory",
            "field.reason",
            "Reason",
            "row",
            "hint",
            "yes: a new training ran",
            "no",
            "none",
            "not recorded",
            "flag flag-refused",
            "outputs quarantined",
            "job",
            "this job's record was not read, so its page is not known to exist",
            "workflow",
            "unreadable",
            "panel",
            "concept.workflow",
            "notice notice-unreadable",
            "note",
            "Unreadable: the recorded facts of this workflow cannot be read, so nothing is shown for it.",
            "facts",
            "Status basis",
            "field.status_basis",
            "running",
            "ledger: a stage job is active (liveness not checked: a dead worker would still show running)",
            "last state the ledger recorded",
            "Case",
            "field.case",
            "case",
            "Attempt",
            "metric.attempt",
            "Started",
            "dimension.started_at",
            "Ended",
            "dimension.ended_at",
            "Request",
            "field.request_digest",
            "New trainings",
            "metric.training_runs",
            "true",
            "Cache hits",
            "metric.cache_hits",
            "Temporal UI",
            "field.temporal_ui",
            "not available (see the Temporal server note above)",
            "pipelines-temporal",
            "temporal",
            "concept.temporal_server",
            "Temporal server",
            "Server:",
            "Temporal UI (this machine only):",
            "Open it in your browser yourself: the console does not embed it and does not link to it.",
            "Workflow states below come from the ledger&apos;s record of each workflow, not from Temporal&apos;s own history.",
            "ok",
            "this workflow is not on this page of the list, so its page is not known to exist",
            "pipelines-last",
            "last-runs",
            "concept.latest_runs",
            "Latest run of each case",
            "Latest pipeline run record of each case",
            "Workflow",
            "metric.exit_code",
            "Exit code",
            "field.stages_ran",
            "Stages that ran",
            "pipelines-title",
            "screen.pipelines",
            "Pipelines",
            "A cache hit reused an earlier result: it is not a new training and it spent no time or memory.",
            "all cases",
            "control.case_filter",
            "notice notice-warn",
            "Loading the pipelines…",
            "Workflows that could not be read:",
            "metric.refused",
            "pipelines-workflows",
            "workflows",
            "Workflows",
            "No workflow has been recorded.",
        ],
        "prose": [
            "A cache hit reused an earlier result: it is not a new training and it spent no time or memory.",
            "Attempt",
            "Cache hits",
            "Cache key",
            "Case",
            "Ended",
            "Exit code",
            "Latest pipeline run record of each case",
            "Latest run of each case",
            "Loading the pipelines…",
            "New trainings",
            "No workflow has been recorded.",
            "Open it in your browser yourself: the console does not embed it and does not link to it.",
            "Peak memory",
            "Pipelines",
            "Reason",
            "Request",
            "Stage",
            "Stages of",
            "Stages that ran",
            "Started",
            "Status",
            "Status basis",
            "Temporal UI",
            "Temporal UI (this machine only):",
            "Temporal server",
            "Time",
            "Trained",
            "Unreadable: the recorded facts of this workflow cannot be read, so nothing is shown for it.",
            "Workflow",
            "Workflow states below come from the ledger&apos;s record of each workflow, not from Temporal&apos;s own history.",
            "Workflows",
            "Workflows that could not be read:",
            "all cases",
            "cache hit: reused from the stage cache, not a new training",
            "job",
            "last state the ledger recorded",
            "ledger: a stage job is active (liveness not checked: a dead worker would still show running)",
            "no",
            "none",
            "not available (see the Temporal server note above)",
            "not recorded",
            "outputs quarantined",
            "ran (a new run of the stage)",
            "running per the ledger (liveness not checked)",
            "status not recognised (not shown as a failure)",
            "this job's record was not read, so its page is not known to exist",
            "this workflow is not on this page of the list, so its page is not known to exist",
            "unreadable",
            "yes: a new training ran",
        ],
    },
    "Search": {
        "literals": [
            "The value chosen by the search is optimistic: it is the best of many dev tries, so it overstates what the",
            "model will do. It is a dev result, never an acceptance result, and no acceptance (holdout) value is shown here.",
            "not recorded",
            "number",
            "none",
            "No search range was admitted.",
            "rows",
            "true",
            "Searched ranges of",
            "field.proposal_range",
            "Range",
            "field.parameter",
            "Parameter",
            "field.range_kind",
            "Kind",
            "field.range_bounds",
            "field.points_drawn",
            "Points drawn",
            "row",
            "proposal",
            "(closed)",
            "(open)",
            "choice",
            "to",
            "(log scale)",
            "of",
            "No trial was recorded.",
            "Trials of",
            ", in the order they ran",
            "field.trial",
            "Trial",
            "field.status",
            "Status",
            "field.parameters",
            "Parameters",
            "metric.dev_objective_value",
            "Dev value (optimistic)",
            "field.decision",
            "Decision",
            "field.marks",
            "Marks",
            "adopted",
            "false",
            "number not recorded",
            "(loop trial",
            "hint",
            "flag",
            "best dev value (optimistic)",
            "experiment",
            "unreadable",
            "panel",
            "concept.search",
            "notice notice-unreadable",
            "note",
            "Unreadable: the recorded facts of this search cannot be read, so nothing is shown for it.",
            "facts",
            "Status basis",
            "field.status_basis",
            "last state the ledger recorded (liveness not checked)",
            "Case",
            "field.case",
            "case",
            "Stopped because",
            "field.stop_reason",
            "not stopped",
            "Sampler",
            "field.sampler",
            ", seed",
            "Trials",
            "metric.trial_count",
            "only the first trials are listed",
            "Best dev value of all trials",
            "metric.best_dev_value",
            "(trial",
            "Adopted chain",
            "field.adopted_chain",
            "no trial was adopted",
            "trial",
            "then",
            "; the incumbent is trial",
            "Study database",
            "field.study_database",
            "too_large",
            "not scanned: larger than the scan limit",
            "refused:",
            "studies:",
            "; trials in it:",
            "search-title",
            "screen.search",
            "Parameter search",
            "notice notice-warn",
            "optimism-notice",
            "concept.optimistic_dev_value",
            "all cases",
            "control.case_filter",
            "status",
            "Loading the searches…",
            "Searches:",
            "metric.search_count",
            "Searches that could not be read:",
            "metric.refused",
            "Searches",
            "No parameter search has been recorded.",
        ],
        "prose": [
            "(closed)",
            "(log scale)",
            "(loop trial )",
            "(open)",
            "(trial )",
            ", in the order they ran",
            ", seed",
            "; the incumbent is trial",
            "; trials in it:",
            "Adopted chain",
            "Best dev value of all trials",
            "Case",
            "Decision",
            "Dev value (optimistic)",
            "Kind",
            "Loading the searches…",
            "Marks",
            "No parameter search has been recorded.",
            "No search range was admitted.",
            "No trial was recorded.",
            "Parameter",
            "Parameter search",
            "Parameters",
            "Points drawn",
            "Range",
            "Sampler",
            "Searched ranges of",
            "Searches",
            "Searches that could not be read:",
            "Status",
            "Status basis",
            "Stopped because",
            "Study database",
            "The value chosen by the search is optimistic: it is the best of many dev tries, so it overstates what the",
            "Trial",
            "Trials",
            "Trials of",
            "Unreadable: the recorded facts of this search cannot be read, so nothing is shown for it.",
            "adopted",
            "all cases",
            "best dev value (optimistic)",
            "last state the ledger recorded (liveness not checked)",
            "model will do. It is a dev result, never an acceptance result, and no acceptance (holdout) value is shown here.",
            "no trial was adopted",
            "none",
            "not recorded",
            "not scanned: larger than the scan limit",
            "not stopped",
            "number not recorded",
            "of",
            "only the first trials are listed",
            "proposal",
            "then",
            "to",
        ],
    },
    "WorkflowDetail": {
        "literals": [
            "Temporal server:",
            "hint",
            "workflow-related",
            "facts",
            "Case",
            "field.case",
            "not recorded",
            "case",
            "Improvement requests whose trials ran here",
            "field.workflow_experiments",
            "notice notice-unreadable",
            "true",
            "Unreadable: the search trials could not be read, so nothing is said about them (this is not &quot;none&quot;).",
            "none",
            "none: no search trial of an improvement request names this workflow",
            "plain",
            "experiment",
            "Ledger jobs of its stages",
            "field.stage_jobs",
            "Unreadable: the ledger&apos;s jobs could not be read, so no job of its stages is linked (this is not &quot;none&quot;).",
            "none that exist in the ledger",
            "job",
            "workflow",
            "workflow-detail-title",
            "Pipeline workflow",
            "screen.workflow_detail",
            "Pipelines",
            "/pipelines",
            "(not a workflow id)",
        ],
        "prose": [
            "(not a workflow id)",
            "Case",
            "Improvement requests whose trials ran here",
            "Ledger jobs of its stages",
            "Pipeline workflow",
            "Pipelines",
            "Temporal server:",
            "Unreadable: the ledger&apos;s jobs could not be read, so no job of its stages is linked (this is not &quot;none&quot;).",
            "Unreadable: the search trials could not be read, so nothing is said about them (this is not &quot;none&quot;).",
            "none that exist in the ledger",
            "none: no search trial of an improvement request names this workflow",
            "not recorded",
        ],
    },
    "Placeholder": {
        "literals": [
            "placeholder-title",
            "notice notice-info",
            "placeholder",
            "Not implemented yet: this view is planned in task",
        ],
        "prose": ["Not implemented yet: this view is planned in task"],
    },
}
