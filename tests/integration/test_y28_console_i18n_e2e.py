"""Y28-S1: the console's English/Japanese switch (ADR-0074 decision 2) in a REAL browser (Playwright,
chromium),
against a real console process.

The stack is the one `factory console-e2e` builds (`console.e2echeck`): a fixture project (a released
candidate,
permits, prediction records, jobs, a budget, a pipeline workflow, a parameter search, canary strings
and hostile
strings), the frontend built fresh from `console/`, `factory console serve --as operator` as its own
process, and a
second console with no `--as` (read-only). Chromium runs `m10.spec.ts` of `console/e2e/`, one test per
point:

1. in `en` no screen shows Japanese: the 13 navigation entries, the 4 Project views, one detail screen
of each of the 7
   kinds, the error panel of an id that is not there, the unknown route, the operations confirmation
   step, the
   read-only console's two screens, and the note and live region of every distinct chip;
2. in `ja` no screen shows an English sentence (three or more ASCII words in a row) outside identifier
elements, the
   same screens, the same chips. The rules are `console/src/i18n/mixed.ts` itself, installed in the page;
3. the language select changes the address' `lang`, `<html lang>`, the title and the navigation; the
choice survives a
   reload, a copy of the address in a fresh page, a click on an internal link, back and forward, and it
   lives beside the
   Project and the Model in one address; the links of a Project screen keep both;
4. the browser's language is the default (`ja-JP` opens in Japanese, `en-US` in English), an unknown,
empty, repeated or
   differently spelled `lang` is ignored, a `lang` that is named wins over the browser's language;
5. the browser's own storage holds nothing of the language.

Each test also asserts what the browser did: no request to another origin, no CSP violation, no console
error (but the
404 of the one id that is not there), no script error, no dialog. `m10-self.spec.ts` runs the same
checks on pages that
are broken on purpose, to show each can fail.

Then, in Python, from the files the browser run wrote: every screen's console texts read again by a second
implementation of the English-sentence rule (`e2echeck.english_runs`, written by walking words, not by
the spec's
regular expression); the count of screens per language; the visible text and the wire scanned for the
canaries, the
secret and the actor tokens; and, on the real console, three faults put into its bundle that the specs
must catch (a
Japanese label in `en`, an English sentence in `ja`, a frozen `<html lang>`), each followed by the same
run on the
restored bundle.

What this does not show: other engines (Firefox, WebKit), another operating system, a console reached
over anything but
loopback. The tests need Node, `console/node_modules` with `@playwright/test` and the chromium
Playwright pins in its
browser cache. Without them they FAIL with the reason (never skip). `Y07_CONSOLE_DIR` points them at
another copy of
`console/` (honoured only for the repository's `console/` or a directory under a temp root)."""

from __future__ import annotations

import contextlib
import json
import os
import re
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.console import e2echeck as e2e
from mlops_factory.console.screens_generated import DETAIL_ROUTES, NAV_PATHS

CONSOLE, CONSOLE_NOTE = e2e.console_dir_from_env(os.environ)
print(CONSOLE_NOTE, file=sys.stderr)
# Under the default distribution (`-n 4`) the tests of a module are spread over workers and each worker
# builds its OWN
# stack, so a test must not rely on traffic of another test.
pytestmark = pytest.mark.xdist_group("y28-e2e")

SPECS = ("m10.spec.ts", "m10-self.spec.ts")
POINTS = (
    "(1) in en no screen shows Japanese",
    "(2) in ja no screen shows an English sentence outside identifier elements",
    "(3) the language select changes the address, <html lang>, the title and the navigation",
    "(4) the browser's language is the default",
    "(5) the browser's own storage holds nothing of the language",
)
SELF_CHECKS = (
    "the rules are the console's own",
    "the ja check fails on an English sentence",
    "the en check fails on Japanese",
    "the language checks fail on a wrong <html lang>",
    "the noscript notice is left out of the reading",
    "the chip check fails on an English sentence in an opened note",
    "the storage check fails on a language in local storage",
    "the injection check fails on script that ran",
    "the loading words of both languages are recognised",
    "settled() fails on a page that never stops loading",
)
MISSING_RELEASE = "/api/releases/rel-" + "0" * 64


def toolchain_or_fail() -> e2e.Toolchain:
    result = e2e.check_toolchain(CONSOLE, dict(os.environ))
    assert isinstance(result, e2e.Toolchain), (
        f"Y28 needs the browser toolchain, not a skip: reason={result.reason}: {result.text()}"
    )
    return result


@dataclass
class Visit:
    project: e2e.FixtureProject
    console: e2e.ConsoleProcess
    read_only: e2e.ConsoleProcess
    toolchain: e2e.Toolchain
    work: Path
    run: e2e.PlaywrightRun


@pytest.fixture(scope="module")
def visit(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Visit]:
    from mlops_factory.testing.kits.approval import shared_template

    tool = toolchain_or_fail()
    work = tmp_path_factory.mktemp("y28-e2e")
    project: e2e.FixtureProject | None = None
    console: e2e.ConsoleProcess | None = None
    read_only: e2e.ConsoleProcess | None = None
    try:
        built = e2e.prepare_stack(
            CONSOLE, work, base_env=dict(os.environ), template=shared_template(tmp_path_factory)
        )
        assert not isinstance(built, e2e.Refusal), built.text()
        project, console = built
        read_only = e2e.start_console(project, work, operate_as=None, name="console-read-only")
        run = e2e.run_playwright(
            CONSOLE,
            base_url=console.base_url,
            tokens=project.tokens,
            out_dir=work / "playwright",
            specs=SPECS,
            timeout_s=500,
            secrets=project.secrets(),
            read_only_base_url=read_only.base_url,
        )
        yield Visit(project, console, read_only, tool, work, run)
    finally:
        if read_only is not None:
            read_only.stop()
        if console is not None:
            console.stop()
        if project is not None:
            project.close()


def clean_apart_from_point_2(run: e2e.PlaywrightRun) -> None:
    """Every spec ran and passed except, possibly, point (2), which reports the console's own
    residual English in `ja` (it fails honestly until the owners of that wording fix it;
    `test_every_point_...` is the test that requires it). The tests below do not depend on it, so a
    residual in one place does not hide a fault elsewhere."""
    assert not run.timed_out and run.results, run.output[-2000:]
    failed = [r for r in run.results if r.status != "expected"]
    assert all(r.title.startswith(POINTS[1]) for r in failed), [(r.title, r.status) for r in failed]
    assert not [r for r in run.results if set(r.annotations) & set(e2e.FORBIDDEN_ANNOTATIONS)]
    for name in SPECS:
        assert any(r.file.endswith(name) for r in run.results), name


def spec_text(name: str) -> str:
    return (CONSOLE / "e2e" / name).read_text(encoding="utf-8")


# ----------------------------------------------------------------------------- S1: the five points


def test_every_point_of_the_request_passes_in_a_real_chromium(visit: Visit) -> None:
    run = visit.run
    assert run.problems(SPECS) == [], run.output[-6000:]
    for start in (*POINTS, *SELF_CHECKS):
        assert any(r.title.startswith(start) for r in run.results), (start, [r.title for r in run.results])
    assert len(run.results) == len(POINTS) + len(SELF_CHECKS), [r.title for r in run.results]
    assert all(r.status == "expected" and r.annotations == () for r in run.results)
    # the engine is the real chromium of Playwright's browser cache, not a DOM emulation
    assert {r.project for r in run.results} == {"chromium"}
    assert visit.toolchain.chromium == e2e._browser_revisions(CONSOLE)["chromium"]
    assert (
        visit.toolchain.browsers / f"chromium-{visit.toolchain.chromium}" / "INSTALLATION_COMPLETE"
    ).is_file()
    stats = json.loads((run.out_dir / "report.json").read_text(encoding="utf-8"))["stats"]
    assert stats["unexpected"] == 0 and stats["flaky"] == 0 and stats["skipped"] == 0
    assert stats["expected"] == len(run.results)


def test_the_specs_cannot_hide_a_check_and_use_the_consoles_own_rules() -> None:
    names = ("m10.spec.ts", "m10-self.spec.ts", "m10checks.ts", "m10-security.spec.ts")
    for name in names:
        text = spec_text(name)
        assert not re.search(r"\.(skip|fixme|fail|only)\(|test\.slow\(|retries", text), name
        # no sentence rule of its own (the rule is read from the console's file) and no ignore list
        assert "ENGLISH_SENTENCE" not in text and not re.search(r"\bignore\w*\s*[=:]", text, re.I), name
    # every live test is one of the five points, and every point has its test
    titles = re.findall(r'^test\("(\([0-9)(]+\) [^"]*)"', spec_text("m10.spec.ts"), flags=re.M)
    assert len(titles) == len(POINTS)
    for start in POINTS:
        assert len([t for t in titles if t.startswith(start)]) == 1, (start, titles)
    checks = spec_text("m10checks.ts")
    # the rules are the console's file, transpiled and installed in the page: not a copy
    assert 'src", "i18n", "mixed.ts"' in checks and "transpileModule" in checks
    # the only left-out parts of a screen: the language select and the <noscript> notice of index.html
    assert '".language-select, noscript"' in checks
    # `mixed.ts` is not an e2e file: the specs may not widen its skip rules (nothing here edits it, and
    # it is read whole)
    mixed = (CONSOLE / "src" / "i18n" / "mixed.ts").read_text(encoding="utf-8")
    assert 'const SKIP = "code, pre, td, th, [data-raw], [data-i18n-skip]";' in mixed


def test_the_browser_saw_only_the_console_with_no_error_and_no_cookie_but_the_csrf_value(
    visit: Visit,
) -> None:
    clean_apart_from_point_2(visit.run)
    labels = e2e.net_labels(("m10.spec.ts",))
    assert labels == tuple(f"m10-{p}" for p in e2e.M10_POINTS)
    records = {k: json.loads(v) for k, v in e2e.read_network(visit.run.out_dir).items()}
    assert set(records) == {f"net/{label}.json" for label in labels}
    posts = 0
    missing = 0
    for name, record in records.items():
        assert not [m for m in record["console"] if re.search(r"content security policy|refused to", m, re.I)]
        # the one console error that is allowed is the browser's log of the 404 of the id that is not there
        assert all("404" in e for e in record["console_errors"]), (name, record["console_errors"])
        assert record["responses"], name
        for r in record["responses"]:
            if "x-e2e-unread" in r["headers"]:  # (the page closed while its headers were being read)
                continue
            assert "access-control-allow-origin" not in r["headers"], r["url"]
            assert "default-src 'self'" in r["headers"].get("content-security-policy", ""), r["url"]
            cookies = [c for c in r["headers"].get("set-cookie", "").split("\n") if c]
            assert all(c.startswith("fct_csrf_") for c in cookies), (r["url"], cookies)
            if r["method"] != "GET":
                posts += 1
            elif r["status"] == 404 and r["url"] == MISSING_RELEASE:
                missing += 1
            else:
                assert r["status"] in (200, 304), (name, r["url"], r["status"])
    assert posts == 0, "looking at the screens in two languages changed something"
    assert missing >= 2, "the id that is not there was read in en and in ja"


def test_the_visible_text_and_the_wire_of_both_languages_hold_no_raw_data_secret_or_token(
    visit: Visit,
) -> None:
    clean_apart_from_point_2(visit.run)
    forbidden = visit.project.secrets()
    forbidden.update({f"hostile:{k}": v for k, v in e2e.HOSTILE.items()})
    texts = {
        **e2e.read_i18n_dumps(visit.run.out_dir),
        **e2e.read_network(visit.run.out_dir),
        "console.log": visit.console.raw_output(),
        "console-read-only.log": visit.read_only.raw_output(),
    }
    assert len(texts) >= 2 * 29 + len(e2e.M10_POINTS)
    assert e2e.scan_texts(texts, forbidden) == []
    log = visit.console.raw_output()
    assert re.findall(r"HTTP/1\.1\" 5\d\d", log) == [] and "Traceback" not in log


# --------------------------------------- the screens as text, read again by a second implementation of
# the rule


def test_the_english_sentence_rule_of_this_module_can_fail() -> None:
    assert e2e.english_runs("概要を読み込み中…") == []
    assert e2e.english_runs("候補（candidate）と Overview") == []  # one word or two: a term, not a sentence
    assert e2e.english_runs("Kill switch") == []
    assert e2e.english_runs("Loading the overview") == ["Loading the overview"]
    assert e2e.english_runs("これは Open the main menu です") == ["Open the main menu"]
    assert e2e.english_runs("a b c") == ["a b c"]
    # a run is cut by anything that is not whitespace: a full-width space is whitespace for `.strip()`,
    # a comma is not
    assert e2e.english_runs("one two, three four") == []
    assert e2e.english_runs("one two three, four five six") == ["one two three", "four five six"]
    assert e2e.english_runs("don't stop me") == ["don't stop me"]
    assert e2e.english_runs("sha256:abcdef0123 and x") == []
    assert e2e.has_japanese("概要") and e2e.has_japanese("ケース") and e2e.has_japanese("ｶﾅ")
    assert not e2e.has_japanese("Overview 123 ::")


def i18n_pages(visit: Visit) -> list[dict[str, Any]]:
    return [
        json.loads(f.read_text(encoding="utf-8"))
        for f in sorted((visit.run.out_dir / "i18n").glob("m10-*.json"))
    ]


def test_every_screen_was_read_in_both_languages_and_holds_the_right_words(visit: Visit) -> None:
    clean_apart_from_point_2(visit.run)
    out = visit.run.out_dir
    required = e2e.required_i18n(CONSOLE, ("m10.spec.ts",))
    # every declared screen, 4 Project views, one detail screen of each declared kind, the error panel, the
    # unknown route, the confirmation step and the read-only console's two screens (39 with M12's 18 screens)
    per_language = len(NAV_PATHS) + 4 + len(DETAIL_ROUTES) + 1 + 1 + 1 + 2
    assert required == {("m10", "en"): per_language, ("m10", "ja"): per_language}, required
    assert e2e.i18n_screen_problems(out, required) == []
    pages = i18n_pages(visit)
    assert len(pages) == 2 * per_language
    by_lang = {lang: [p for p in pages if p["lang"] == lang] for lang in ("en", "ja")}
    # the two languages read the same screens
    assert sorted(p["route"] for p in by_lang["en"]) == sorted(p["route"] for p in by_lang["ja"])
    routes = {p["route"] for p in by_lang["en"]}
    for route in (
        *e2e.nav_routes(CONSOLE),
        "/models?project=anomaly_demo (Project)",
        "unknown route",
        "operations (confirmation step)",
    ):
        assert route in routes, route
    for page in pages:
        assert page["html_lang"] == page["lang"], page["route"]
        assert len(page["texts"]) >= 5 and page["text"].strip(), page["route"]
    # non-vacuity: Japanese pages hold Japanese and English pages do not; the navigation words are the
    # catalogs'
    for page in by_lang["ja"]:
        assert any(e2e.has_japanese(t) for t in page["texts"]), page["route"]
        assert "はじめに" in page["texts"] and page["title"] == "MLOps Factory コンソール", page["route"]
    for page in by_lang["en"]:
        assert not any(e2e.has_japanese(t) for t in page["texts"]), page["route"]
        assert "Getting Started" in page["texts"] and page["title"] == "MLOps Factory console", page["route"]
    chips = [p["chips_opened"] for p in pages if p["chips_opened"]]
    assert sum(chips) >= 60 and len(chips) >= 20, chips  # (every distinct chip of a language is opened once)


def test_no_screen_shows_an_english_sentence_in_ja_or_japanese_in_en_by_two_implementations(
    visit: Visit,
) -> None:
    """What the browser's own rules (`mixed.ts`) found on each screen is empty, and so is what a
    second implementation (`e2echeck.english_runs`) finds in the texts the browser kept. A residual
    of the console's own wording is reported here with its screen and text (never filtered out):
    this fails until its owner fixes it."""
    clean_apart_from_point_2(visit.run)
    out = visit.run.out_dir
    found = [
        f"{p['route']} ({p['lang']}): {t[:100]!r}"
        for p in i18n_pages(visit)
        for t in (p["english"] if p["lang"] == "ja" else p["japanese"])
    ]
    assert found == [], "what the browser's rules found"
    assert e2e.i18n_problems(out) == []


# ------------------------------------------- the checks catch the fault on the real console, and pass
# without it


def bundle(visit: Visit) -> Path:
    files = sorted((visit.project.root / "console" / "dist" / "assets").glob("*.js"))
    assert len(files) == 1, files
    return files[0]


def run_one(visit: Visit, tmp: Path, title: str, label: str) -> e2e.PlaywrightRun:
    """One test of `m10.spec.ts` (selected by its title) against the console of `visit`."""
    return e2e.run_playwright(
        CONSOLE,
        base_url=visit.console.base_url,
        tokens=visit.project.tokens,
        out_dir=tmp / label,
        specs=("m10.spec.ts", "--grep", re.escape(title)),
        timeout_s=300,
        secrets=visit.project.secrets(),
        read_only_base_url=visit.read_only.base_url,
    )


def assert_caught(run: e2e.PlaywrightRun, title: str, *needles: str) -> None:
    assert run.returncode != 0, run.output[-2000:]
    failed = [r.title for r in run.results if r.status != "expected"]
    assert len(failed) == 1 and failed[0].startswith(title), (failed, run.output[-1500:])
    for needle in needles:
        assert needle in run.output, (needle, run.output[-3000:])


@contextlib.contextmanager
def with_fault(visit: Visit, old: bytes, new: bytes) -> Iterator[None]:
    """The bundle with `old` replaced by `new` (it must occur exactly once: a bundle that changed
    cannot take the fault
    silently); the original is put back at the end."""
    file = bundle(visit)
    original = file.read_bytes()
    assert original.count(old) == 1, f"the fault cannot be placed: {old!r} occurs {original.count(old)} times"
    try:
        file.write_bytes(original.replace(old, new))
        yield
    finally:
        file.write_bytes(original)


def test_a_japanese_label_in_en_fails_point_1_and_the_restored_bundle_passes(
    visit: Visit, tmp_path: Path
) -> None:
    clean_apart_from_point_2(visit.run)
    title = POINTS[0]
    with with_fault(
        visit,
        b'"shell.nav.getting_started":`Getting Started`',
        '"shell.nav.getting_started":`はじめに`'.encode(),
    ):
        broken = run_one(visit, tmp_path, title, "en-japanese")
        assert_caught(broken, title, "Japanese in en", "はじめに")
    restored = run_one(visit, tmp_path, title, "en-restored")
    assert restored.problems(("m10.spec.ts",)) == [] and len(restored.results) == 1


def test_an_english_sentence_in_ja_fails_point_2_and_only_that_sentence_is_new(
    visit: Visit, tmp_path: Path
) -> None:
    clean_apart_from_point_2(visit.run)
    title = POINTS[1]
    sentence = "Open the start page now"
    baseline = run_one(visit, tmp_path, title, "ja-baseline")
    with with_fault(
        visit,
        '"shell.nav.getting_started":`はじめに`'.encode(),
        f'"shell.nav.getting_started":`{sentence}`'.encode(),
    ):
        broken = run_one(visit, tmp_path, title, "ja-english")
        assert_caught(broken, title, "English sentence in ja", sentence)
    restored = run_one(visit, tmp_path, title, "ja-restored")

    def found(run: e2e.PlaywrightRun) -> set[str]:
        return {
            m.group(0) for m in re.finditer(r'^\s*\+\s+"ja [^\n]*English sentence[^\n]*', run.output, re.M)
        }

    # the restored bundle is the baseline again; the broken one differs from it by the sentence, and
    # only by that
    assert sentence not in restored.output
    assert found(restored) == found(baseline)
    assert all(sentence in line for line in found(broken) - found(baseline)) and found(broken) - found(
        baseline
    )
    # (what the baseline itself holds is the console's own residual wording, reported by the spec, not
    # hidden)
    if not baseline.problems(("m10.spec.ts",)):
        assert restored.problems(("m10.spec.ts",)) == []


def test_a_frozen_html_lang_fails_point_3_and_the_restored_bundle_passes(
    visit: Visit, tmp_path: Path
) -> None:
    clean_apart_from_point_2(visit.run)
    title = POINTS[2]
    with with_fault(visit, b"document.documentElement.lang=c,", b"document.documentElement.lang=`en`,"):
        broken = run_one(visit, tmp_path, title, "frozen")
        assert_caught(broken, title)
        assert re.search(r"Expected: \"ja\"|Received: \"en\"", broken.output), broken.output[-2500:]
    restored = run_one(visit, tmp_path, title, "frozen-restored")
    assert restored.problems(("m10.spec.ts",)) == [] and len(restored.results) == 1
