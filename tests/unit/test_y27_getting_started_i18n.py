"""Y27-S2: Getting Started and the explanation chips in English and in Japanese (ADR-0074 decision 2).

The page (`views/GettingStarted.tsx` and `gettingStarted/**`) and the chip (`components/InfoChip.tsx`)
say their text from the catalog (`gettingStarted.*`, `chip.*`) and the explanations of the chips come
from the glossary of the language of the screen (`glossary/entries/*.json` and `entries/en/*.json`).

What is checked, by running the Vitest files BY NAME (never skipped: without Node or
`console/node_modules` these tests FAIL with that message):

* the page renders in `en` with no Japanese character in the console text, and in `ja` with no English
  sentence (three ASCII words in a row) outside an identifier; the sections, the walkthrough, the screen
  map, the numbers and times, the operations list, the permit note and the glossary lookup are all in
  the language of the address;
* the values and identifiers (commands, operation names, roles, exact numbers, the time) are the same in
  both;
* the language select switches the page and the lookup, and the lookup searches only the glossary of the
  screen's language; the chips open with Enter or Space and close with Escape, or when the focus leaves,
  in both languages;
* an explanation DESCRIBES: no advice, no cause, no pass or fail except to deny it, in both glossaries;
* the existing English tests of the page, of the banner and of the chip still pass with the default
  language, and the page against the real backend's answers (`live.test.tsx`) reads the same in both
  languages;
* the sources of the page hold no written text (`scanFiles` is empty) and the catalogs have the same
  keys and the same placeholders in both languages.

The Vitest run is repeated on COPIES of the source broken in the ways that matter (a text written into
the page, a Japanese message left in English, a glossary that falls back to the other language, an
English entry with a Japanese character or a missing one, a chip that ignores the language or does not
close on Escape, a lookup that searches the wrong glossary): the tests must then FAIL, so they cannot
pass vacuously.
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
FILES = [
    "src/gettingStarted/i18n.test.tsx",
    "src/views/GettingStarted.test.tsx",
    "src/gettingStarted/FirstVisitBanner.test.tsx",
    "src/gettingStarted/live.test.tsx",
    "src/components/InfoChip.test.tsx",
    "src/glossary/glossary.test.ts",
    "src/glossary/locale.test.ts",
]
I18N = "i18n.test.tsx"


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y27 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def run_vitest(cwd: Path, out: Path, files: list[str]) -> dict[str, Any]:
    env = offline_env(os.environ, sys.executable)
    for name in ("Y04_LIVE_FIXTURES", "Y15_LIVE_FIXTURES", "Y19_BACKEND_FACTS", "Y24_LIVE_FIXTURES"):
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
    """The tests of the page, the chip and the glossary, run once per pytest session."""
    require_toolchain()
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    cache = shared / "y27-getting-started-vitest-result.json"
    with FileLock(str(shared / "y27-getting-started-vitest.lock"), timeout=900):
        if not cache.is_file():
            report = run_vitest(CONSOLE, tmp_path_factory.mktemp("y27") / "report.json", FILES)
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


# ----------------------------------------------------------------------------- the page in both languages


def test_the_page_shows_english_and_japanese_each_in_its_own_language(vitest: list[dict[str, str]]) -> None:
    passed(vitest, I18N, "shows its text in English, with no Japanese in the console text")
    passed(vitest, I18N, "shows its text in Japanese, with no English sentence in the console text")
    passed(vitest, I18N, "names the screens as the navigation does in the language of the address")


def test_the_values_and_identifiers_are_the_same_in_both_languages(vitest: list[dict[str, str]]) -> None:
    passed(vitest, I18N, "keeps the values and the identifiers the same in both languages")
    passed(vitest, "GettingStarted.test.tsx", "shows the examples through the console's own formatting")


def test_the_language_select_switches_the_page_and_the_lookup(vitest: list[dict[str, str]]) -> None:
    passed(vitest, I18N, "switches the page with the language select, and the glossary lookup with it")
    passed(vitest, I18N, "searches the glossary of the language of the screen only")
    passed(vitest, "GettingStarted.test.tsx", "is the entrance to the glossary")
    passed(vitest, "GettingStarted.test.tsx", "announces the result to a screen reader when asked")
    passed(vitest, "GettingStarted.test.tsx", "lists at most a bounded number of entries and says so")


def test_the_existing_tests_of_the_page_pass_in_both_languages(vitest: list[dict[str, str]]) -> None:
    for title in (
        "shows every section, each with a heading and an explanation chip",
        "says what the console can and cannot do",
        "every step of the walkthrough begins with the name its link has",
        "has a note for every screen of the navigation and for no other, short enough for its box",
        "says there is no login, who operations run as, and where a permit is issued instead",
        "explains the Project and Model and the chips with the real words of the controls",
        "keeps a hostile search text as text, and sends and stores nothing of it",
    ):
        passed(vitest, "GettingStarted.test.tsx", title)
    passed(vitest, "FirstVisitBanner.test.tsx", "is shown on a first visit", at_least=1)
    passed(
        vitest,
        "live.test.tsx",
        "live: the backend has no login, session or permit write route, and the page claims none",
    )


# ----------------------------------------------------------------------------- the chips in both languages


def test_the_chips_open_and_close_with_the_keyboard_in_both_languages(vitest: list[dict[str, str]]) -> None:
    passed(vitest, I18N, "opens and closes with the keyboard in both languages")
    passed(vitest, I18N, "opens with its own labels in English")
    passed(vitest, I18N, "opens with its own labels in Japanese, and the term stays the English name")
    passed(vitest, I18N, "announces the explanation in the language of the screen")
    passed(vitest, I18N, "announces a term of three words or more with the term as an identifier")
    passed(vitest, "InfoChip.test.tsx", "closes on Escape and puts the focus back on its button")
    passed(vitest, "InfoChip.test.tsx", "opens on a press")
    passed(vitest, "InfoChip.test.tsx", "closes when the keyboard focus moves away from it")


def test_a_term_with_no_entry_is_said_so_in_the_language_of_the_screen(vitest: list[dict[str, str]]) -> None:
    passed(vitest, I18N, "says that a term has no entry in the language of the screen")
    passed(vitest, "InfoChip.test.tsx", "an id with no entry is a visible chip that says so")
    passed(vitest, "locale.test.ts", "has exactly the same ids in English and in Japanese")
    passed(vitest, "locale.test.ts", "gives the entry of the language asked, never the other one")
    passed(
        vitest, "locale.test.ts", "does not make up an entry for an id it does not have, in either language"
    )


def test_an_explanation_describes_and_does_not_decide_in_both_languages(vitest: list[dict[str, str]]) -> None:
    passed(vitest, I18N, "an explanation describes: no advice, no cause, no verdict, in either language")
    passed(vitest, "glossary.test.ts", "explains in Japanese")


# ----------------------------------------------------------------------------- the catalog


def test_the_sources_hold_no_written_text_and_the_catalogs_agree(vitest: list[dict[str, str]]) -> None:
    passed(vitest, I18N, "has no text written into the sources of the page, its parts and the chip")
    passed(vitest, I18N, "has the same keys and the same placeholders in English and in Japanese")
    passed(vitest, I18N, "keeps the English text of the shared labels as it was")


def catalog_keys(language: str, area: str) -> list[str]:
    text = (SRC / "i18n" / "messages" / language / f"{area}.ts").read_text(encoding="utf-8")
    return re.findall(rf'^\s*"({area}\.[A-Za-z0-9_.]+)":', text, re.MULTILINE)


@pytest.mark.parametrize("area", ["gettingStarted", "chip"])
def test_the_catalog_files_have_the_same_keys_in_both_languages(area: str) -> None:
    """Read from the source files (not by the code under test): equal key lists, none repeated, every Japanese
    message holds Japanese and no English message does."""
    en, ja = catalog_keys("en", area), catalog_keys("ja", area)
    assert len(en) == len(set(en)) and len(en) > 15, en
    assert sorted(en) == sorted(ja), set(en) ^ set(ja)
    for language in ("en", "ja"):
        text = (SRC / "i18n" / "messages" / language / f"{area}.ts").read_text(encoding="utf-8")
        assert "eslint-disable" not in text, f"{language}/{area}.ts: the stub's directive must go"
    ja_text = (SRC / "i18n" / "messages" / "ja" / f"{area}.ts").read_text(encoding="utf-8")
    en_text = (SRC / "i18n" / "messages" / "en" / f"{area}.ts").read_text(encoding="utf-8")
    assert re.search(r"[぀-ヿ㐀-鿿]", ja_text)
    assert not re.search(r"[぀-ヿ㐀-鿿]", re.sub(r"/\*[\s\S]*?\*/", "", en_text))


def test_the_glossary_loader_keeps_no_other_language_and_no_storage() -> None:
    index = (SRC / "glossary" / "index.ts").read_text(encoding="utf-8")
    assert "entries/en/" in index
    # a missing English entry is dropped, never filled from the Japanese text
    assert "home === undefined ? []" in index
    for rel in ("glossary/index.ts", "gettingStarted/rich.tsx", "gettingStarted/GlossaryLookup.tsx"):
        text = (SRC / rel).read_text(encoding="utf-8")
        assert not re.search(r"localStorage|sessionStorage|document\.cookie|fetch\(", text), rel


# ------------------------------------------------------------------ the tests fail on broken source


def copy_console(dest: Path) -> Path:
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


def edit(copy: Path, rel: str, old: str, new: str) -> None:
    path = copy / "src" / rel
    text = path.read_text(encoding="utf-8")
    assert old in text, f"{rel}: the text to change is not there: {old!r}"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


BREAKS: list[tuple[str, str, str, str, tuple[str, ...]]] = [
    (
        "an English heading written into the page",
        "views/GettingStarted.tsx",
        '{t("gettingStarted.scope.title")}',
        "What you can and cannot do",
        (I18N,),
    ),
    (
        "a Japanese heading written into the page",
        "views/GettingStarted.tsx",
        '{t("gettingStarted.walk.title")}',
        "3分の案内",
        (I18N,),
    ),
    (
        "a Japanese message left in English",
        "i18n/messages/ja/gettingStarted.ts",
        "サインインの画面も、tokenの入力欄もありません。",
        "There is no sign-in screen at all and no token field.",
        (I18N, "GettingStarted.test.tsx"),
    ),
    (
        "an English message in Japanese",
        "i18n/messages/en/gettingStarted.ts",
        '"gettingStarted.operating.entry": "Nothing asks you to identify yourself: there is no entry screen and no field for entering a token."',  # noqa: E501
        '"gettingStarted.operating.entry": "ログインはありません。"',
        (I18N, "GettingStarted.test.tsx", "live.test.tsx"),
    ),
    (
        "a glossary that falls back to the Japanese entries",
        "glossary/index.ts",
        'return locale === "ja" ? JAPANESE : ENGLISH;',
        "return JAPANESE;",
        (I18N, "locale.test.ts", "InfoChip.test.tsx", "GettingStarted.test.tsx"),
    ),
    (
        "a chip that ignores the language of the screen",
        "components/InfoChip.tsx",
        "const entry = entryOf(id, locale);\n  return (\n    <Chip",
        'const entry = entryOf(id, "en");\n  return (\n    <Chip',
        (I18N, "InfoChip.test.tsx"),
    ),
    (
        "a lookup that searches the wrong glossary",
        "gettingStarted/GlossaryLookup.tsx",
        "return Object.entries(glossaryOf(locale))",
        'return Object.entries(glossaryOf("en"))',
        (I18N, "GettingStarted.test.tsx"),
    ),
    (
        "a chip that does not close on Escape",
        "components/InfoChip.tsx",
        'if (event.key !== "Escape") return;',
        'if (event.key !== "F13") return;',
        (I18N, "InfoChip.test.tsx"),
    ),
    (
        "an English glossary entry with a Japanese sentence",
        "glossary/entries/en/words.json",
        "The state in which the job has been planned. No budget has been reserved yet.",
        "jobが計画された状態。",
        ("locale.test.ts",),
    ),
    (
        "an English glossary entry that is missing",
        "glossary/entries/en/words.json",
        '"word.planned": {',
        '"word.planned_gone": {',
        ("locale.test.ts", I18N),
    ),
    (
        "a chip label that is English in Japanese",
        "i18n/messages/ja/chip.ts",
        '"chip.explain": "説明：{name}"',
        '"chip.explain": "Explain the term {name}"',
        (I18N, "InfoChip.test.tsx"),
    ),
    (
        "a source heading shown with no note that it is Japanese",
        "i18n/messages/en/chip.ts",
        '"chip.source_note": "(heading of a Japanese document)"',
        '"chip.source_note": ""',
        (I18N,),
    ),
    (
        "an announcer that does not mark the term as an identifier",
        "components/InfoChip.tsx",
        '<span key={`${String(index)}-${part}`} data-i18n-skip="true">',
        "<span key={`${String(index)}-${part}`}>",
        (I18N,),
    ),
    (
        "a footer that advises",
        "i18n/messages/en/chip.ts",
        "It is not a basis for a pass or fail verdict, a deployment decision, or a cause.",
        "You should deploy a candidate that looks good.",
        (I18N, "InfoChip.test.tsx"),
    ),
    (
        "an explanation that gives a cause",
        "glossary/entries/en/metrics.json",
        "Not an assertion of a cause.",
        "The cause is the new data.",
        (I18N,),
    ),
]


@pytest.mark.parametrize(("label", "rel", "old", "new", "failing"), BREAKS, ids=[b[0] for b in BREAKS])
def test_the_tests_fail_when_the_page_the_chip_or_the_glossary_is_broken(
    tmp_path_factory: pytest.TempPathFactory,
    label: str,
    rel: str,
    old: str,
    new: str,
    failing: tuple[str, ...],
) -> None:
    require_toolchain()
    copy = copy_console(tmp_path_factory.mktemp("y27-broken") / "console")
    edit(copy, rel, old, new)
    report = run_vitest(copy, copy.parent / "report.json", FILES)
    failed = {t["file"] for t in report["tests"] if t["status"] == "failed"}
    assert report["exit_code"] != 0, f"{label}: the tests still pass on broken source"
    assert failed & set(failing), f"{label}: expected a failure in {failing}, got {sorted(failed)}"
