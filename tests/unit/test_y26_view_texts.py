"""Y26-S1: the texts of the first fourteen views are messages of the catalog (ADR-0074 decision 2).

The views: Overview, Cases, CaseDetail, Candidates, CandidateDetail, Development, ExperimentDetail,
Inference, Ledger, Monitoring, Releases, ReleaseDetail, PermitDetail, JobDetail
(`console/src/views/<View>.tsx`; one catalog file per view,
`console/src/i18n/messages/{en,ja}/views/<View>.ts`, keys `views.<view>.<name>`).

What is checked, with sources that do not share code with the implementation:
* the scanner of Y24 (`console/src/i18n/scan.ts`, run by Vitest in each view's test file) finds NO
  text written into the source of any of the fourteen views; asserted BY NAME for each view;
* the keys of the English and the Japanese catalog of each view are the same, in the file of the
  view, under its own prefix, each key is defined once in the whole console; the placeholders are
  the same; every Japanese message is Japanese (or one of the few loanwords the project keeps in
  English); read from the TypeScript by a regex here;
* every key of a view is used by that view's source, and every key the view uses exists in its own
  catalog;
* the compiler enforces the key match: `tsc` on COPIES with a Japanese key removed, a key only in
  Japanese, a key only in English (the error names the key);
* the scan is not vacuous: on COPIES where a view's text is written back into the source (a
  heading, an attribute, a paragraph), the scan test of exactly those views FAILS and the others
  pass;
* the views use no `i18n-allow` directive (the budget of the whole tree is small and the next task
  needs it).

Without Node or `console/node_modules` these tests FAIL with that message (never skip).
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
# loanwords the project keeps in English in Japanese text (CLAUDE.md terms; the glossary does the same)
LOANWORDS = {"release", "permit", "drift", "release ID", "permit ID", "Model Card"}
JAPANESE = re.compile(r"[぀-ヿ一-鿿]")
KEY = re.compile(r'^\s*"(views\.[a-z_]+\.[a-z_]+)":', re.MULTILINE)
VALUE = re.compile(
    r"""^\s*"(views\.[a-z_]+\.[a-z_]+)":\s*\n?\s*(?:"((?:[^"\\]|\\.)*)"|'((?:[^'\\]|\\.)*)'),?$""",
    re.MULTILINE,
)
PLACEHOLDER = re.compile(r"\{(\w+)\}")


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


@pytest.fixture(scope="module")
def scans(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, str]]:
    """The scan test of every view, run once per pytest session."""
    require_toolchain()
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    cache = shared / "y26-scan-vitest-result.json"
    with FileLock(str(shared / "y26-scan-vitest.lock"), timeout=900):
        if not cache.is_file():
            report = run_vitest(
                CONSOLE,
                tmp_path_factory.mktemp("y26-scan") / "report.json",
                view_test_files(),
                name_filter="has no text written",
            )
            cache.write_text(json.dumps(report["tests"]), encoding="utf-8")
    loaded = json.loads(cache.read_text(encoding="utf-8"))
    assert isinstance(loaded, list)
    return loaded


def scan_result(tests: list[dict[str, str]], stem: str) -> dict[str, str]:
    hits = [
        t for t in tests if t["file"] == f"{stem}.test.tsx" and f"{stem} i18n (Y26) {SCAN_TEST}" in t["name"]
    ]
    assert len(hits) == 1, f"{stem}: expected one scan test named {SCAN_TEST!r}, found {len(hits)}"
    return hits[0]


# ----------------------------------------------------------------------------- the scan is empty


@pytest.mark.parametrize(("stem", "prefix"), VIEWS)
def test_s1_the_scan_of_a_view_finds_no_written_text(
    scans: list[dict[str, str]], stem: str, prefix: str
) -> None:
    result = scan_result(scans, stem)
    assert result["status"] == "passed", f"{stem}: the scanner found text written into the source"
    assert prefix.startswith("views.")


def test_s1_the_views_use_no_scan_directive() -> None:
    """The directive is capped for the whole tree; the views need none (a name of a screen is a constant)."""
    for stem, _ in VIEWS:
        text = (SRC / "views" / f"{stem}.tsx").read_text(encoding="utf-8")
        assert "i18n-allow" not in text, stem


def test_s1_no_sentence_of_the_old_english_is_left_in_a_view_source() -> None:
    """Independent of the scanner: no English sentence of the catalog is written in the source of its view."""
    for stem, prefix in VIEWS:
        code = (SRC / "views" / f"{stem}.tsx").read_text(encoding="utf-8")
        code = re.sub(
            r"/\*[\s\S]*?\*/", "", code
        )  # the doc comments name the screens in English: they are not text
        code = re.sub(r"(?m)^\s*//.*$", "", code)
        source = re.sub(r"\s+", " ", code)
        values = catalog_values("en", stem)
        assert values, stem
        for key, text in values.items():
            assert key.startswith(prefix)
            if len(text.split()) < 3:
                continue
            probe = re.sub(r"\s+", " ", re.sub(r"\{\w+\}", "", text)).strip()
            probe = probe.split(".")[0].strip(" :,")
            if len(probe.split()) >= 3:
                assert probe not in source, (
                    f"{stem}: the English of {key} is written in the source: {probe!r}"
                )


# ----------------------------------------------------------------------------- the catalogs


def catalog_text(language: str, stem: str) -> str:
    return (MESSAGES / language / "views" / f"{stem}.ts").read_text(encoding="utf-8")


def catalog_keys(language: str, stem: str) -> list[str]:
    return KEY.findall(catalog_text(language, stem))


def catalog_values(language: str, stem: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for key, double, single in VALUE.findall(catalog_text(language, stem)):
        out[key] = double or single
    return out


@pytest.mark.parametrize(("stem", "prefix"), VIEWS)
def test_s1_the_catalogs_of_a_view_have_the_same_keys_under_its_prefix(stem: str, prefix: str) -> None:
    en, ja = catalog_keys("en", stem), catalog_keys("ja", stem)
    assert len(en) >= 3, f"{stem}: the English catalog is not filled"
    assert sorted(en) == sorted(ja), f"{stem}: the keys differ between en and ja"
    assert len(en) == len(set(en)), f"{stem}: a key is defined twice"
    for key in en:
        assert key.startswith(prefix), f"{key} is not under {prefix}"
    # the values were all read (a value the regex cannot read would hide a key from the checks below)
    assert sorted(catalog_values("en", stem)) == sorted(en)
    assert sorted(catalog_values("ja", stem)) == sorted(ja)
    # the stub's empty-object marker is gone
    for language in ("en", "ja"):
        assert "no-generated-empty-object-type" not in catalog_text(language, stem)


def test_s1_a_key_is_defined_in_one_view_only() -> None:
    every = [key for stem, _ in VIEWS for key in catalog_keys("en", stem)]
    assert len(every) == len(set(every))
    # the catalogs of the other six views (Y29) do not use the prefixes of these
    others = [
        key
        for path in sorted((MESSAGES / "en" / "views").glob("*.ts"))
        if path.stem not in {stem for stem, _ in VIEWS} and path.name != "index.ts"
        for key in KEY.findall(path.read_text(encoding="utf-8"))
    ]
    assert not set(others) & set(every)


@pytest.mark.parametrize(("stem", "prefix"), VIEWS)
def test_s1_the_japanese_is_japanese_with_the_same_placeholders(stem: str, prefix: str) -> None:
    en, ja = catalog_values("en", stem), catalog_values("ja", stem)
    assert set(en) == set(ja) and prefix
    for key, text in en.items():
        assert text.strip() and ja[key].strip(), key
        assert sorted(PLACEHOLDER.findall(text)) == sorted(PLACEHOLDER.findall(ja[key])), key
        if re.search(r"[A-Za-z]{4,}", text):
            assert JAPANESE.search(ja[key]) or ja[key] in LOANWORDS, f"{key}: not Japanese: {ja[key]!r}"
            if ja[key] not in LOANWORDS:
                assert ja[key] != text, key
    # headings that the shell names too are said the same way in the navigation and in the view
    shell = {
        k: v
        for k, v in re.findall(
            r'^\s*"(shell\.nav\.[a-z_]+)":\s*"([^"]*)"',
            (MESSAGES / "ja" / "shell.ts").read_text(encoding="utf-8"),
            flags=re.MULTILINE,
        )
    }
    titles = {
        "Overview": ("views.overview.title", "shell.nav.overview"),
        "Cases": ("views.cases.title", "shell.nav.cases"),
        "Inference": ("views.inference.title", "shell.nav.inference"),
        "Ledger": ("views.ledger.title", "shell.nav.ledger"),
        "Monitoring": ("views.monitoring.title", "shell.nav.monitoring"),
    }
    if stem in titles:
        view_key, nav_key = titles[stem]
        assert ja[view_key] == shell[nav_key], f"{stem}: the heading differs from the navigation"


# ----------------------------------------------------------------------------- the views use their keys


@pytest.mark.parametrize(("stem", "prefix"), VIEWS)
def test_s1_every_key_is_used_by_its_view_and_every_used_key_exists(stem: str, prefix: str) -> None:
    source = (SRC / "views" / f"{stem}.tsx").read_text(encoding="utf-8")
    used = set(re.findall(r'"(views\.[a-z_]+\.[a-z_]+)"', source))
    defined = set(catalog_keys("en", stem))
    assert used <= defined, f"{stem}: uses keys that do not exist: {sorted(used - defined)}"
    assert defined <= used, f"{stem}: defines keys it never uses: {sorted(defined - used)}"
    assert all(key.startswith(prefix) for key in used)


def test_s1_the_views_take_t_from_the_provider_and_pass_it_to_pure_functions() -> None:
    for stem, _ in VIEWS:
        source = (SRC / "views" / f"{stem}.tsx").read_text(encoding="utf-8")
        assert "useT" in source, stem
        assert 'from "../i18n/I18nProvider"' in source, stem
    # a pure function that produces text takes the translate function (it is not hidden in a module constant)
    job = (SRC / "views" / "JobDetail.tsx").read_text(encoding="utf-8")
    assert re.search(r"function parentOfJob\(id: string, t: Translate\)", job)
    release = (SRC / "views" / "ReleaseDetail.tsx").read_text(encoding="utf-8")
    assert "words: MessageKey" in release


# ------------------------------------------------------------------- the compiler enforces the match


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


# ----------------------------------------------------------------------------- the scan can fail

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


def test_s1_the_scan_test_is_part_of_each_views_test_file() -> None:
    for stem, _ in VIEWS:
        text = (SRC / "views" / f"{stem}.test.tsx").read_text(encoding="utf-8")
        assert f'view: "{stem}"' in text, stem
        assert f'sources: ["src/views/{stem}.tsx"]' in text, stem
    helper = (SRC / "testFixtures.ts").read_text(encoding="utf-8")
    assert SCAN_TEST in helper and "describeFindings(scanFiles(spec.sources))" in helper


# ----------------------------------------------------------------------------- the wording (standing guards)

FORBIDDEN_JA = ["ステップ", "実行主体", "検索で選", "バージョン", "配備許可"]
JA_CHAR = "ぁ-ヺー一-鿿"  # the katakana middle dot (・) is a separator, not a letter


@pytest.mark.parametrize(("stem", "prefix"), VIEWS)
def test_s1_the_japanese_follows_the_terminology_and_spacing_rules(stem: str, prefix: str) -> None:
    """One style for the Japanese: a kept-English term is set off by spaces, a value is followed by a space,
    `ID` is upper case, and the words the project does not use are absent (stage stays `stage`, the operating
    actor is 操作の主体, a version is 版, the permit is plain `permit`, a search is 探索, not 検索)."""
    assert prefix
    for key, text in catalog_values("ja", stem).items():
        for term in FORBIDDEN_JA:
            assert term not in text, f"{key}: uses {term!r}"
        assert not re.search(rf"[{JA_CHAR}][A-Za-z]|[A-Za-z][{JA_CHAR}]", text), (
            f"{key}: no space between Japanese and an English term: {text!r}"
        )
        assert not re.search(rf"\}}[{JA_CHAR}]", text), (
            f"{key}: a value is followed by Japanese with no space: {text!r}"
        )
        assert not re.search(r"(?<![A-Za-z])id(?![A-Za-z])", text), f"{key}: write ID in capitals: {text!r}"
        assert not re.search(r"ジョブID|要求ID", text), f"{key}: put a space before ID: {text!r}"


def original_source(stem: str) -> str:
    """The text of the view before it moved to the catalog: the newest commit of the file without `useT`."""
    path = f"console/src/views/{stem}.tsx"
    log = subprocess.run(
        ["git", "log", "--format=%H", "--", path], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    assert log, f"{path} has no history"
    for commit in log:
        shown = subprocess.run(
            ["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout
        if "useT(" not in shown:
            return shown
    raise AssertionError(f"{path}: no commit holds the original text")


def squashed(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


# messages the original wrote in pieces around a JSX expression or a ternary
FRAGMENTS = {
    "views.release_detail.jobs_unreadable_async": [
        "Unreadable: the",
        "asynchronous job store",
        "could not be read, so the jobs listed are only those of the other store.",
    ],
    "views.release_detail.jobs_unreadable_batch": [
        "Unreadable: the",
        "batch job tables",
        "could not be read, so the jobs listed are only those of the other store.",
    ],
}


@pytest.mark.parametrize(("stem", "prefix"), VIEWS)
def test_s1_every_english_message_is_the_text_the_view_had_before(stem: str, prefix: str) -> None:
    """English identity, a standing guard: each English message (a `{placeholder}` splits it into pieces)
    is found in the original source of its view, after the entities, the string concatenations and the
    whitespace are normalised."""
    original = original_source(stem)
    original = original.replace("&quot;", '"').replace("&apos;", "'")
    original = re.sub(r"\"\s*\+\s*\"", "", original)
    original = squashed(original)
    values = catalog_values("en", stem)
    assert values, stem
    for key, text in values.items():
        assert key.startswith(prefix)
        text = text.replace('\\"', '"').replace("\\'", "'")
        pieces = FRAGMENTS.get(key) or [p for p in re.split(r"\{\w+\}", text) if p.strip()]
        for piece in pieces:
            assert squashed(piece) in original, f"{stem}: {key}: not in the original source: {piece!r}"
