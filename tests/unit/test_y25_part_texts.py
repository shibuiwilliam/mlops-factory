"""Y25-S1: the text of the shared parts (components, links, scope) is in the catalogs (ADR-0074 decision 2).

The areas `components`, `links` and `scope` of the English and Japanese catalogs hold every word
the shared parts
of the console say (the confirm-then-act panel, the error and freshness panels, the pager and tables, the kill
switch banner, the operations bar, the resource links, the detail screen frame, the Project and
Model bar and its
notes). This is checked with sources that do not share code with the implementation:

* the catalog files are read by a regex (not by the code under test): the same keys in English and
Japanese, each
  under its area, none defined twice, the same `{placeholders}`, and a Japanese message that holds Japanese
  wherever the English holds words;
* the sources of the parts do not contain an English message of the catalog written out (a sentence of three
    words or more that is in `en` must not also be in a component), and `console/src/i18n/scan.ts`
  (run by the Vitest
  file `src/scope/parts.i18n.test.tsx` and asserted BY NAME) finds no written text in them;
* the stubs of the three areas no longer carry the "empty until" directive;
* the run is not vacuous: the same Vitest file FAILS on COPIES of the console where a literal is written back
  into a component, a Japanese message is left in English, and a Japanese key is missing.

Without Node or `console/node_modules` the Vitest part FAILS with that message (never skip).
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
from filelock import FileLock

from mlops_factory.console.webcheck import offline_env

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
SRC = CONSOLE / "src"
MESSAGES = SRC / "i18n" / "messages"
PARTS_TEST = "src/scope/parts.i18n.test.tsx"
AREAS = ("components", "links", "scope")
SOURCE_DIRS = (*AREAS, "format")  # `format` (the time and number display) has a catalog area of its own
JAPANESE = re.compile(r"[぀-ヿ一-鿿]")
PLACEHOLDER = re.compile(r"\{([A-Za-z_]\w*)\}")
# English loanwords that stay as they are in the Japanese (CLAUDE.md terms): the Japanese differs
# only by its case
LOANWORDS = {"components.kill.aria", "links.workflows.col_workflow", "links.kind.permit"}
OWNED_ELSEWHERE = ("InfoChip", "ViewBoundary")


def part_sources() -> list[Path]:
    """The source files of the parts (no tests), without the two components that other tasks own."""
    files: list[Path] = []
    for area in SOURCE_DIRS:
        for path in sorted((SRC / area).glob("*.ts*")):
            if ".test." in path.name or any(path.name.startswith(n) for n in OWNED_ELSEWHERE):
                continue
            files.append(path)
    return files


def catalog(language: str, area: str) -> dict[str, str]:
    """key -> text of an area file, read with a regex (a value may sit on the line after its key)."""
    text = (MESSAGES / language / f"{area}.ts").read_text(encoding="utf-8")
    pairs = re.findall(r'^\s*"([A-Za-z][\w.]*)":\s*\n?\s*"((?:[^"\\]|\\.)*)",?\s*$', text, flags=re.MULTILINE)
    keys = re.findall(r'^\s*"([A-Za-z][\w.]*)":', text, flags=re.MULTILINE)
    assert len(pairs) == len(keys), f"{language}/{area}.ts: a key whose value was not read"
    assert len(keys) == len(set(keys)), f"{language}/{area}.ts: a key is defined twice"
    return {key: json.loads(f'"{value}"') for key, value in pairs}


# ----------------------------------------------------------------------------- the catalogs


@pytest.mark.parametrize("area", AREAS)
def test_s1_each_area_is_filled_with_the_same_keys_in_both_languages(area: str) -> None:
    en, ja = catalog("en", area), catalog("ja", area)
    assert len(en) >= 20, f"{area}: the area is not filled ({len(en)} messages)"
    assert sorted(en) == sorted(ja), f"{area}: the keys differ between en and ja"
    for key in en:
        assert key.startswith(f"{area}."), f"{key} is not under {area}."
        assert en[key].strip() and ja[key].strip(), key
        assert sorted(PLACEHOLDER.findall(en[key])) == sorted(PLACEHOLDER.findall(ja[key])), (
            f"{key}: the placeholders differ"
        )


@pytest.mark.parametrize("area", AREAS)
def test_s1_the_japanese_is_japanese_where_the_english_has_words(area: str) -> None:
    en, ja = catalog("en", area), catalog("ja", area)
    for key, text in en.items():
        words = PLACEHOLDER.sub("", text)
        if re.search(r"[A-Za-z]{4,}", words) and key not in LOANWORDS:
            assert JAPANESE.search(ja[key]), f"{key}: the Japanese message is not Japanese: {ja[key]!r}"
            assert ja[key] != text, key


def test_s1_the_format_area_is_filled_in_both_languages() -> None:
    en, ja = catalog("en", "format"), catalog("ja", "format")
    assert sorted(en) == sorted(ja) and len(en) == 5
    assert en["format.time.not_recorded"] == "not recorded"
    assert en["format.time.invalid"] == "invalid date: {raw}"
    assert en["format.num.exact"] == "exact value: {raw}"
    for key, text in en.items():
        assert key.startswith("format.") and JAPANESE.search(ja[key]), key
        assert sorted(PLACEHOLDER.findall(text)) == sorted(PLACEHOLDER.findall(ja[key])), key
    stub = (MESSAGES / "ja" / "format.ts").read_text(encoding="utf-8")
    assert "no-generated-empty-object-type" not in stub


def test_s1_the_dead_english_of_the_api_helpers_is_gone() -> None:
    """`errorTitle`, `conflictHint` and `OUTCOME_TEXT` held English nobody used (the catalog says it now)."""
    errors = (SRC / "api" / "errors.ts").read_text(encoding="utf-8")
    operations = (SRC / "api" / "operations.ts").read_text(encoding="utf-8")
    for name in ("errorTitle", "conflictHint", "TITLES", "CONFLICT_HINTS"):
        assert name not in errors, name
    assert "OUTCOME_TEXT" not in operations
    users = [
        p
        for p in SRC.rglob("*.ts*")
        if re.search(r"\b(?:errorTitle|conflictHint|OUTCOME_TEXT)\b", p.read_text(encoding="utf-8"))
    ]
    assert users == [], users


def test_s1_the_english_is_what_the_parts_always_said() -> None:
    """A sample of the English words that the earlier tests and the earlier screens rely on."""
    en = {**catalog("en", "components"), **catalog("en", "links"), **catalog("en", "scope")}
    expect = {
        "components.action.review": "Review and confirm",
        "components.action.back": "Back",
        "components.action.start_another": "Start another",
        "components.action.working": "Working…",
        "components.error.retry": "Try again",
        "components.error.title.forbidden": "Refused",
        "components.freshness.stale": "STALE: the last refresh failed.",
        "components.kill.set": "Kill switch is SET",
        "components.kill.clear": "Kill switch: clear",
        "components.ops.read_only": "Read-only.",
        "components.pager.previous": "Previous",
        "components.pager.per_page": "Rows per page",
        "components.paged.no_rows": "No rows on this page.",
        "components.rows.refused_row": "refused row",
        "components.unreadable.title": "Unreadable: {what}",
        "links.detail.not_found_title": "Not found",
        "links.kind.workflow": "pipeline workflow",
        "links.related.title": "Related resources",
        "scope.bar.project": "Project",
        "scope.bar.all_projects": "All projects",
        "scope.note.filtered": "Filtered to {named}",
        "scope.global": "Global: not filtered by Project",
    }
    for key, text in expect.items():
        assert en[key] == text, key


def test_s1_the_project_and_model_are_in_japanese_as_the_decision_says() -> None:
    """ADR-0073 decision 2: a Project is a case. The selector's words are Japanese; case names are not."""
    ja = catalog("ja", "scope")
    assert ja["scope.bar.project"] == "プロジェクト"
    assert ja["scope.bar.model"] == "モデル"
    assert "プロジェクト" in ja["scope.bar.all_projects"]
    assert ja["scope.global"].startswith("全体の情報")
    # the bilingual literal of the earlier version is gone: each language holds its own words
    for language in ("en", "ja"):
        text = catalog(language, "scope")["scope.global"]
        assert not (JAPANESE.search(text) and re.search(r"[A-Za-z]{3,}", text)), text


def test_s1_the_terminology_of_the_decision_is_used() -> None:
    """m10 terminology: 整合性, キャッシュヒット, ルートの世代, ケース; a loanword (permit) stays English."""
    ja = {**catalog("ja", "components"), **catalog("ja", "links"), **catalog("ja", "scope")}
    assert ja["components.candidate.field_integrity"] == "整合性"
    assert ja["links.workflows.col_cache_hits"] == "キャッシュヒット"
    assert ja["components.case.field_route_generation"] == "ルートの世代"
    assert ja["links.kind.permit"] == "permit"
    assert "ケースの絞り込み" in ja["scope.problem.case_ignored"]
    for key, text in ja.items():
        assert "完全性" not in text and "バージョン" not in text and "配備許可（permit）" not in text, key
    # the console's words for the states and flags are translated (the API values stay in attributes)
    assert (
        ja["components.state.measured"],
        ja["components.state.not_measured"],
        ja["components.state.refused"],
    ) == (
        "測定済み",
        "未測定",
        "拒否",
    )
    assert (ja["components.flag.simulated"], ja["components.flag.estimated"]) == ("シミュレーション", "推定")
    # a joiner carries its own spacing: no ASCII space is added after a Japanese one
    assert (
        not ja["components.ops.or"].endswith(" ")
        and catalog("en", "components")["components.ops.or"] == ", or "
    )


def test_s1_a_failure_the_console_finds_is_a_message_and_not_an_english_string() -> None:
    client = (SRC / "api" / "client.ts").read_text(encoding="utf-8")
    assert "KIND_WORDS" not in client
    for sentence in ("the identifier is not a", "no answer within 15 seconds", "does not match the schema"):
        assert sentence not in strip_comments(client), sentence
    assert client.count("clientError(") >= 8
    errors = (SRC / "api" / "errors.ts").read_text(encoding="utf-8")
    assert "export function clientError" in errors and "messages: readonly Msg[]" in errors
    # only the reasons the backend answered with are skipped by the language check
    panel = strip_comments((SRC / "components" / "ErrorPanel.tsx").read_text(encoding="utf-8"))
    assert panel.count("data-i18n-skip") == 1 and "error.messages.length > 0" in panel


def test_s1_the_stubs_no_longer_say_they_are_empty() -> None:
    for language in ("en", "ja"):
        for area in AREAS:
            text = (MESSAGES / language / f"{area}.ts").read_text(encoding="utf-8")
            assert "no-generated-empty-object-type" not in text, f"{language}/{area}.ts"
            assert "empty until" not in text, f"{language}/{area}.ts"


# ----------------------------------------------------------------------------- the sources


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*[\s\S]*?\*/", "", text)
    return re.sub(r"(?m)^\s*//.*$", "", text)


def test_s1_no_message_of_the_catalog_is_written_out_in_a_part() -> None:
    """The scanner reads the syntax tree; this reads the messages against the sources, the other way round:
    a sentence the catalog holds must not also be written into a part."""
    english = {
        **catalog("en", "components"),
        **catalog("en", "links"),
        **catalog("en", "scope"),
        **catalog("en", "format"),
    }
    sentences = {
        text.strip()
        for text in english.values()
        if len(PLACEHOLDER.sub("", text).split()) >= 3 and "{" not in text
    }
    assert len(sentences) >= 40, len(sentences)
    found: list[str] = []
    for path in part_sources():
        code = strip_comments(path.read_text(encoding="utf-8"))
        flat = re.sub(r"\s+", " ", code)
        for sentence in sentences:
            if sentence in flat:
                found.append(f"{path.relative_to(SRC)}: {sentence!r}")
    assert found == [], found


def test_s1_the_parts_take_their_words_from_the_catalog() -> None:
    """Every part that had text now asks `t` for it (a part with no `t(` and no catalog key says nothing)."""
    expected_users = [
        "components/ActionPanel.tsx",
        "components/ErrorPanel.tsx",
        "components/ErrorNotice.tsx",
        "components/FreshnessBar.tsx",
        "components/KillSwitchBanner.tsx",
        "components/OperationsBar.tsx",
        "components/Pager.tsx",
        "components/RowsTable.tsx",
        "components/SourcesPanel.tsx",
        "components/MeasureValue.tsx",
        "links/DetailParts.tsx",
        "links/DetailScreen.tsx",
        "links/ResourceLink.tsx",
        "scope/ScopeBar.tsx",
        "scope/ScopeNote.tsx",
        "scope/NotProjectScoped.tsx",
    ]
    for rel in expected_users:
        text = (SRC / rel).read_text(encoding="utf-8")
        assert re.search(r'\bt\(\s*"(?:components|links|scope)\.', text), rel
    # helpers that return text take `t`, they do not hold English
    assert "t: Translate" in (SRC / "components" / "measure.ts").read_text(encoding="utf-8")
    assert "t: Translate" in (SRC / "links" / "resources.ts").read_text(encoding="utf-8")
    scope_ts = (SRC / "scope" / "scope.ts").read_text(encoding="utf-8")
    assert "problemText" in scope_ts and "message:" not in strip_comments(scope_ts)


# ----------------------------------------------------------------------------- Vitest, by name, and
# broken copies


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y25 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def run_vitest(cwd: Path, out: Path, files: list[str]) -> dict[str, Any]:
    env = offline_env(os.environ, sys.executable)
    for name in ("Y04_LIVE_FIXTURES", "Y15_LIVE_FIXTURES", "Y24_LIVE_FIXTURES"):
        env.pop(name, None)
    run = subprocess.run(
        ["npx", "--no-install", "vitest", "run", "--reporter=json", f"--outputFile={out}", *files],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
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
    """The parts' i18n test, run once per pytest session."""
    require_toolchain()
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    cache = shared / "y25-parts-vitest-result.json"
    with FileLock(str(shared / "y25-parts-vitest.lock"), timeout=900):
        if not cache.is_file():
            report = run_vitest(CONSOLE, tmp_path_factory.mktemp("y25-parts") / "report.json", [PARTS_TEST])
            assert report["numFailedTests"] == 0, [t for t in report["tests"] if t["status"] == "failed"][:5]
            assert report["exit_code"] == 0
            cache.write_text(json.dumps(report["tests"]), encoding="utf-8")
    loaded = json.loads(cache.read_text(encoding="utf-8"))
    assert isinstance(loaded, list)
    return loaded


def passed(tests: list[dict[str, str]], title: str, *, at_least: int = 1) -> None:
    hits = [t for t in tests if t["file"] == "parts.i18n.test.tsx" and title in t["name"]]
    assert len(hits) >= at_least, f"expected {at_least}+ test(s) named {title!r}, found {len(hits)}"
    bad = [t for t in hits if t["status"] != "passed"]
    assert bad == [], f"{title!r} did not pass: {bad}"


def test_s1_the_scan_of_the_parts_is_empty(vitest: list[dict[str, str]]) -> None:
    passed(
        vitest,
        "the scan: no text is written into the sources of the parts finds nothing in",
    )


def test_s1_the_catalogs_of_the_parts_agree_at_run_time(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "the catalogs of the parts are filled in both languages with the same keys")
    passed(vitest, "the catalogs of the parts keep the English words the parts always showed")


def copy_console(dest: Path) -> Path:
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


def edit(copy: Path, rel: str, old: str, new: str) -> None:
    path = copy / "src" / rel
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{rel}: the text to change is not there: {old!r}"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


BREAKS = [
    (
        "a literal is written back into the pager",
        "components/Pager.tsx",
        '{t("components.pager.previous")}',
        "Previous",
        "the scan: no text is written into the sources of the parts",
    ),
    (
        "a sentence is written back into the scope bar",
        "scope/ScopeBar.tsx",
        '{t("scope.bar.detail")}',
        "This detail is addressed by its id and is not filtered by Project.",
        "the scan: no text is written into the sources of the parts",
    ),
    (
        "a Japanese message is left in English",
        "i18n/messages/ja/components.ts",
        '"components.pager.next": "次へ"',
        '"components.pager.next": "Next"',
        "the catalogs of the parts",
    ),
    (
        "a Japanese key is missing",
        "i18n/messages/ja/links.ts",
        '  "links.not_stopped": "停止していません",\n',
        "",
        "the catalogs of the parts",
    ),
    (
        "the freshness bar shows English whatever the language",
        "components/FreshnessBar.tsx",
        '{t("components.freshness.generated")}',
        '{t("components.freshness.generated").replace(/生成/, "generated")}',
        "FreshnessBar: a refresh that failed, a replay and a missing ledger",
    ),
]


@pytest.mark.parametrize(("label", "rel", "old", "new", "caught_by"), BREAKS, ids=[b[0] for b in BREAKS])
def test_s1_the_checks_fail_on_a_broken_copy(
    tmp_path_factory: pytest.TempPathFactory, label: str, rel: str, old: str, new: str, caught_by: str
) -> None:
    require_toolchain()
    copy = copy_console(tmp_path_factory.mktemp("y25-break") / "console")
    edit(copy, rel, old, new)
    report = run_vitest(copy, tmp_path_factory.mktemp("y25-break-out") / "report.json", [PARTS_TEST])
    failed = [t for t in report["tests"] if t["status"] == "failed" and caught_by in t["name"]]
    assert report["exit_code"] != 0 and failed, f"{label}: the parts' test did not fail ({caught_by!r})"
