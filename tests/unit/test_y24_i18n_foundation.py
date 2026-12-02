"""Y24-S1 / Y24-S3: the language of the console (ADR-0074 decision 2).

S1 (the foundation): `parseLang`, `defaultLocale` and `withLang` are pure functions of a query string and of
the browser's language list (an unknown, empty or repeated `lang` is ignored; `project`, `model` and the other
parameters survive; `ja` and `ja-JP` give Japanese, `jv` does not); `t` fills `{name}`, throws for an unknown
key and for a missing parameter, and never falls back to English; the English and Japanese catalogs have
exactly the same keys, enforced by the compiler (a missing or an extra key in `ja` is a type error) and
checked at run time; the links of the console keep `lang`.

S3 (the scanner): `console/src/i18n/scan.ts` finds text written into the source (a JSX text, a text-bearing
attribute, English and Japanese) with the TypeScript syntax tree, passes translated code, identifiers and the
allowed literals (a reason each), and the shell's own files are clean.

How it is checked, with sources that do not share code with the implementation:
* the Vitest files `console/src/i18n/*.test.ts(x)` are run and asserted BY NAME;
* the catalog keys are read from the TypeScript files by this module with a regex (not by the code under
  test), must be equal in both languages, in the file of their area, and each Japanese message holds Japanese;
* `tsc` is run on COPIES of the console with a key removed from `ja`, a key added only to `ja`, and a key
  added only to `en`: each must fail the type check (and the unmodified copy must pass it);
* the Vitest run is repeated on COPIES of the source broken in the ways that matter (a repeated `lang`
  accepted, `withLang` dropping the other parameters, an unknown key answered with the key, a missing
  parameter answered with nothing, a scanner that does not read JSX text, a link that loses `lang`, a
  hard-coded text in `App.tsx`): the tests must then FAIL, so they cannot pass vacuously.

Without Node or `console/node_modules` these tests FAIL with that message (never skip).

The mutation tests (a broken copy of the console must fail the checks) are in
`test_y24_i18n_foundation_mutations.py` (I03).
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
I18N = SRC / "i18n"
MESSAGES = I18N / "messages"
FILES = [
    "src/i18n/locale.test.ts",
    "src/i18n/messages.test.ts",
    "src/i18n/scan.test.ts",
    "src/i18n/I18nProvider.test.tsx",
    "src/i18n/links.test.tsx",
    "src/i18n/nav.test.ts",
    "src/components/ViewBoundary.test.tsx",
]
AREAS = ["shell", "components", "charts", "links", "scope", "chip", "gettingStarted"]
JAPANESE = re.compile(r"[぀-ヿ一-鿿]")


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y24 tests need the frontend toolchain, not a skip: "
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
        timeout=300,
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
    """The i18n tests of the console, run once per pytest session."""
    require_toolchain()
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    cache = shared / "y24-i18n-vitest-result.json"
    with FileLock(str(shared / "y24-i18n-vitest.lock"), timeout=900):
        if not cache.is_file():
            report = run_vitest(CONSOLE, tmp_path_factory.mktemp("y24-i18n") / "report.json", FILES)
            assert report["numFailedTests"] == 0, [t for t in report["tests"] if t["status"] == "failed"][:5]
            assert report["exit_code"] == 0
            cache.write_text(json.dumps(report["tests"]), encoding="utf-8")
    loaded = json.loads(cache.read_text(encoding="utf-8"))
    assert isinstance(loaded, list)
    return loaded


def passed(tests: list[dict[str, str]], file: str, title: str, *, at_least: int = 1) -> list[dict[str, str]]:
    hits = [t for t in tests if t["file"] == file and title in t["name"]]
    assert len(hits) >= at_least, f"{file}: expected {at_least}+ test(s) named {title!r}, found {len(hits)}"
    bad = [t for t in hits if t["status"] != "passed"]
    assert bad == [], f"{file}: {title!r} did not pass: {bad}"
    return hits


# ----------------------------------------------------------------------------- S1: the address query


def test_s1_parse_lang_reads_one_exact_value_and_ignores_the_rest(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "locale.test.ts", "parseLang reads", at_least=4)
    passed(vitest, "locale.test.ts", "parseLang ignores", at_least=14)
    passed(vitest, "locale.test.ts", "any single value outside the closed list is ignored")


def test_s1_default_locale_follows_the_browser_language(vitest: list[dict[str, str]]) -> None:
    hits = passed(vitest, "locale.test.ts", "defaultLocale", at_least=13)
    joined = " | ".join(t["name"] for t in hits)
    for case in (
        '["ja-JP"] gives ja',
        '["jv"] gives en',
        '["zh-CN","ja"] gives en',
        "reads navigator.language",
    ):
        assert case in joined, case


def test_s1_with_lang_keeps_the_other_parameters(vitest: list[dict[str, str]]) -> None:
    for title in (
        "sets the language on an empty query",
        "keeps project, model and the other parameters",
        "replaces an old language, and every repeat of it",
        "removes the language with undefined",
        "round-trips with parseLang for every language",
        "is idempotent",
    ):
        passed(vitest, "locale.test.ts", f"withLang {title}")


def test_s1_the_provider_reads_writes_and_announces_the_language(vitest: list[dict[str, str]]) -> None:
    for title in (
        "is English with no lang when the browser is English",
        "is the language of the address",
        "is Japanese with no lang for a Japanese browser, and the address wins over the browser",
        "ignores an unknown, empty or repeated lang and uses the default",
        "sets <html lang> and the document title, and follows a change",
        "setLocale writes lang to the address, replacing the entry and keeping the other parameters",
        "a hook outside the provider is an error, not a silent default",
        "keeps lang when a link to an address with no lang is followed",
        "does not invent a language when the address never had one",
    ):
        passed(vitest, "I18nProvider.test.tsx", title)


def test_s1_links_keep_the_language(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "links.test.tsx", "a link to a", at_least=7)
    for title in (
        "a link to a model sets the Project and Model of that model and keeps lang",
        "a list link sets the Project and keeps lang",
        "the breadcrumbs keep lang",
        "an unusable lang is not carried",
        "carriedSearch adds it after the selection",
        "changing the selection keeps lang",
    ):
        passed(vitest, "links.test.tsx", title)
    passed(
        vitest,
        "I18nProvider.test.tsx",
        "the navigation links carry lang (and the Project and Model) to every view",
    )
    passed(vitest, "I18nProvider.test.tsx", "following a navigation link keeps the language")
    passed(vitest, "I18nProvider.test.tsx", "changing the Project keeps the language")


def test_s1_the_language_is_never_sent_and_nothing_is_stored(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "I18nProvider.test.tsx", "builds each query from named fields: a lang smuggled")
    passed(vitest, "I18nProvider.test.tsx", "nothing is written when the language changes")
    passed(vitest, "I18nProvider.test.tsx", "changing the language changes the address, <html lang>")


def test_s1_the_header_has_one_labelled_select_with_constant_names(vitest: list[dict[str, str]]) -> None:
    passed(
        vitest,
        "I18nProvider.test.tsx",
        "has a labelled language select with the two languages named as constants",
    )
    select = (I18N / "LanguageSelect.tsx").read_text(encoding="utf-8")
    assert 'LANGUAGE_LABEL = "Language / 言語"' in select
    assert re.search(r'LANGUAGE_NAMES[^=]*=\s*\{\s*en:\s*"English",\s*ja:\s*"日本語"\s*\}', select)
    app = (SRC / "App.tsx").read_text(encoding="utf-8")
    header = app[app.index('<header className="topbar">') : app.index("</header>")]
    assert "<LanguageSelect />" in header
    css = (SRC / "styles.css").read_text(encoding="utf-8")
    assert ".language-select" in css
    assert not re.search(r"style=", select), "an inline style is blocked by the CSP"


# ----------------------------------------------------------------------------- S1: `t` and the catalogs


def test_s1_t_fills_placeholders_and_throws_instead_of_falling_back(vitest: list[dict[str, str]]) -> None:
    for title in (
        "returns the text of the language",
        "fills {name} from the parameters, numbers too, in any language",
        "fills in one pass: a value that looks like a placeholder is text",
        "throws for a parameter the message does not use, also for a key only known as a union",
        "throws for an unknown key: it never falls back to English or to the key",
        "throws when a {param} has no value",
    ):
        passed(vitest, "messages.test.ts", f"translate {title}")
    passed(vitest, "messages.test.ts", "a message with placeholders needs them; one without takes none")


def catalog_keys(language: str) -> dict[str, list[str]]:
    """The keys of each area file, read by a regex from the TypeScript source (not by the code under test)."""
    out: dict[str, list[str]] = {}
    for area in AREAS:
        text = (MESSAGES / language / f"{area}.ts").read_text(encoding="utf-8")
        out[area] = re.findall(r'^\s*"([A-Za-z][\w.]*)":', text, flags=re.MULTILINE)
    views = MESSAGES / language / "views"
    out["views"] = [
        key
        for f in sorted(views.glob("*.ts"))
        if f.name != "index.ts"
        for key in re.findall(r'^\s*"([A-Za-z][\w.]*)":', f.read_text(encoding="utf-8"), flags=re.MULTILINE)
    ]
    return out


def catalog_values(language: str, area: str) -> dict[str, str]:
    text = (MESSAGES / language / f"{area}.ts").read_text(encoding="utf-8")
    pairs = re.findall(r'^\s*"([A-Za-z][\w.]*)":\s*\n?\s*"((?:[^"\\]|\\.)*)",?$', text, flags=re.MULTILINE)
    return dict(pairs)


def test_s1_the_catalogs_have_the_same_keys_in_the_file_of_their_area() -> None:
    en, ja = catalog_keys("en"), catalog_keys("ja")
    assert set(en) == set(ja)
    for area in en:
        assert sorted(en[area]) == sorted(ja[area]), f"{area}: the keys differ between en and ja"
        assert len(en[area]) == len(set(en[area])), f"{area}: a key is defined twice"
        for key in en[area]:
            assert key.startswith(f"{area}."), f"{key} is not under {area}."
    flat = [k for keys in en.values() for k in keys]
    assert len(flat) == len(set(flat)), "a key is defined in two areas"
    assert len(en["shell"]) >= 20, "the shell area is not filled"
    # each area is empty or filled in BOTH languages (the owner of an area adds English and Japanese together)
    for area in en:
        assert bool(en[area]) == bool(ja[area]), area


def test_s1_the_shell_messages_are_real_japanese_with_the_same_placeholders() -> None:
    en, ja = catalog_values("en", "shell"), catalog_values("ja", "shell")
    assert set(en) == set(ja) and len(en) >= 20
    placeholder = re.compile(r"\{(\w+)\}")
    for key, text in en.items():
        assert text.strip() and ja[key].strip(), key
        assert sorted(placeholder.findall(text)) == sorted(placeholder.findall(ja[key])), key
        if re.search(r"[A-Za-z]{4,}", text):
            assert JAPANESE.search(ja[key]), f"{key}: the Japanese message is not Japanese: {ja[key]!r}"
            assert ja[key] != text, key
    asked = {
        "shell.nav.overview": "概要",
        "shell.nav.cases": "ケース",
        "shell.nav.models": "モデル",
        "shell.nav.release": "リリース",
        "shell.nav.inference": "推論",
        "shell.nav.monitoring": "監視とレビュー",
        "shell.nav.ledger": "台帳",
        "shell.nav.operations": "操作",
        "shell.nav.pipelines": "パイプライン",
        "shell.nav.search": "検索",
        "shell.nav.development": "開発",
        "shell.nav.async_jobs": "推論ジョブ",
        "shell.nav.getting_started": "はじめに",
    }
    for key, text in asked.items():
        assert ja[key] == text, key


def test_s1_the_catalogs_agree_at_run_time_and_the_navigation_uses_them(vitest: list[dict[str, str]]) -> None:
    for title in (
        "English and Japanese have exactly the same keys",
        "every message is a non-empty string in both languages",
        "the placeholders of a key are the same in both languages",
        "Japanese is not English left as it is",
        "each key is `<area>.<name>` and lives in the file of its area",
        "the shell area is filled and has the navigation, in Japanese as asked",
    ):
        passed(vitest, "messages.test.ts", title)
    passed(vitest, "nav.test.ts", "every view has a key, and the English text is the English name")
    passed(vitest, "nav.test.ts", "every view has its own Japanese name")
    passed(vitest, "nav.test.ts", "a view with no key is an error")


# ----------------------------------------------------------------------------- S3: the scanner


def test_s3_the_scanner_finds_written_text_and_passes_translated_code(vitest: list[dict[str, str]]) -> None:
    for title in (
        "finds an English JSX text",
        "finds a Japanese JSX text",
        "finds a single English word (it is text, not an identifier)",
        "finds a label attribute with a plain string",
        "finds an aria-label, a title and a placeholder",
        "finds Japanese in an attribute",
        "finds a string in an attribute expression, a template and the branches of a conditional",
        "finds a string written as a JSX child, in a template and in a branch",
        "reports where the text is (line and column)",
        "finds text of an unknown aria attribute but not of one that names a state",
        "passes a component that takes every text from the catalog",
        "passes text with no letter: numbers, punctuation, a separator, an entity",
        "passes the identifiers, with the reason of each",
        "does not pass a word or a sentence that only looks technical",
        "passes a line with an i18n-allow directive that has a reason",
        "does not pass a directive with no reason",
        "does not read a call argument, a comparison or a class name as text",
        "finds a plain string in the prop",
        "finds a text prop whose value is a branch, an array or a template",
        "does not read the props that never hold words",
        "finds a concatenation",
        "finds Yes/No",
        "finds Cancel/Retry",
        "finds Error.Retry",
        "finds a call argument",
        "finds an arrow function that returns text",
        "finds an arrow function with a block that returns text",
        "finds an object field passed as a prop",
        "finds a field named like a label",
        "reports the field of an object as part of the prop name",
        "does not read a call to t, a key, a class name or a comparison",
        "does not pass a sentence that starts like a command",
        "passes the commands in a real shape",
        "a standalone comment allows the next line of code only",
        "a line comment above an attribute allows that line only",
        "blank lines and comment lines between the directive and the code are skipped",
        "a trailing comment allows its own line and does not reach the next one",
        "a trailing comment on unrelated code does not silence the next line",
        "a directive with no reason allows nothing",
        "the words inside a text or a string are not a directive, so a text cannot silence itself",
        "a comment that merely mentions the directive later in its text is not one",
        "counts the uses",
        "the application uses at most the capped number of i18n-allow directives",
        "reads files from disk and reports each finding with its file",
        "finds nothing in the files of the shell (this task's area)",
    ):
        passed(vitest, "scan.test.ts", title)


def test_s3_the_error_boundary_is_in_the_catalog_in_both_languages(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "ViewBoundary.test.tsx", "says it in the language of the address, from the catalog")
    passed(vitest, "ViewBoundary.test.tsx", "says only the view failed")
    boundary = (SRC / "components" / "ViewBoundary.tsx").read_text(encoding="utf-8")
    assert "shell.view_failed.title" in boundary and "shell.view_failed.body" in boundary
    assert "This screen failed to render" not in boundary


def test_s3_the_allowlist_has_a_reason_for_every_entry() -> None:
    text = (I18N / "scan.ts").read_text(encoding="utf-8")
    block = text[
        text.index("export const ALLOWLIST") : text.index("};", text.index("export const ALLOWLIST"))
    ]
    entries = re.findall(r'^\s*(?:"([^"]+)"|(\w+)):\s*"([^"]*)",\s*$', block, flags=re.MULTILINE)
    assert len(entries) >= 8
    for quoted, bare, reason in entries:
        assert len(reason.split()) >= 3, f"{quoted or bare}: the reason is not a reason: {reason!r}"


def test_s3_the_scanner_reads_the_syntax_tree_not_text() -> None:
    text = (I18N / "scan.ts").read_text(encoding="utf-8")
    assert 'import ts from "typescript"' in text and "createSourceFile" in text
    assert "isJsxText" in text and "isJsxAttribute" in text
    code = re.sub(r"/\*[\s\S]*?\*/", "", text)
    code = re.sub(r"(?m)^\s*//.*$", "", code)
    assert not re.search(
        r"\.(?:match|exec|matchAll)\(\s*(?:text|source|code)\b",
        code.split("export function allowedBecause")[0],
    )
    package = json.loads((CONSOLE / "package.json").read_text(encoding="utf-8"))
    assert "typescript" in package["devDependencies"], "the compiler API is a devDependency already"


def test_s3_the_scanner_is_not_part_of_the_application_bundle() -> None:
    """Nothing the application imports reaches `scan.ts` (it needs Node's `fs` and the compiler)."""
    importers = [
        p.relative_to(SRC).as_posix()
        for p in SRC.rglob("*.ts*")
        if "/api/generated/" not in p.as_posix()
        and ".test." not in p.name
        and p.name != "testFixtures.ts"  # test-only helpers (Y26), never imported by the application
        and re.search(r"from \"(?:\.\.?/)+(?:i18n/)?scan\"", p.read_text(encoding="utf-8"))
    ]
    assert importers == [], importers
    assert "i18n/scan" not in (SRC / "main.tsx").read_text(encoding="utf-8")


# ----------------------------------------------------------------------------- the address is the only state


def app_files() -> list[Path]:
    support = {"testing.tsx", "testFixtures.ts", "setup.ts"}
    return [
        p
        for p in sorted(SRC.rglob("*"))
        if p.suffix in {".ts", ".tsx"}
        and "generated" not in p.parts
        and ".test." not in p.name
        and p.name not in support
        and not p.name.endswith(".fixture.tsx")
    ]


def test_s1_the_language_uses_no_browser_storage_and_no_dependency() -> None:
    ban = re.compile(
        r"\b(?:localStorage|sessionStorage|indexedDB)\b|document\s*\.\s*cookie|\bwindow\s*\.\s*(?:history|name)\b"
    )
    for path in sorted(I18N.rglob("*.ts*")):
        if ".test." in path.name:
            continue
        text = path.read_text(encoding="utf-8")
        assert not ban.search(text), f"{path.relative_to(SRC)}: browser state"
        assert "dangerouslySetInnerHTML" not in text and "innerHTML" not in text
    package = json.loads((CONSOLE / "package.json").read_text(encoding="utf-8"))
    assert set(package["dependencies"]) == {"@tanstack/react-query", "react", "react-dom", "react-router"}
    banned = ("i18next", "react-intl", "formatjs", "lingui", "polyglot", "typesafe-i18n", "rosetta")
    assert not [
        d for d in {**package["dependencies"], **package["devDependencies"]} if any(b in d for b in banned)
    ]


def test_s1_the_clients_files_never_name_the_language() -> None:
    """The behaviour (no request carries `lang`, even a smuggled one) is the Vitest test and the live replay;
    this only keeps the client's files free of the language altogether."""
    for path in sorted((SRC / "api").glob("*.ts*")):
        if ".test." in path.name:
            continue
        assert not re.search(r"\blang\b|withLang|parseLang|Locale", path.read_text(encoding="utf-8")), (
            path.name
        )


def test_s1_the_static_page_is_english_until_the_script_sets_the_language() -> None:
    index = (CONSOLE / "index.html").read_text(encoding="utf-8")
    assert '<html lang="en">' in index and "<title>MLOps Factory console</title>" in index
