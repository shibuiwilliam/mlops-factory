"""Y26-S2 (integration): the first fourteen views, rendered in English and in Japanese from fixtures.

How: the Vitest file of each view (`console/src/views/<View>.test.tsx`) holds, next to its older
tests, the block `<View> i18n (Y26)` that `describeScreenTexts` (console/src/testFixtures.ts)
builds. Every state of the screen (the loaded answer, the empty, unreadable and still-loading
states, an id that is not valid, a long list ...) is rendered in both languages with the scripted
API of the older tests. This file runs the Vitest files and asserts the tests BY NAME (so a
renamed, removed or skipped test is a failure here):

* English: the older tests of every view pass unchanged (the English is the text it always had),
  each state shows its own messages (read from the English catalog) and the view holds no Japanese;
* Japanese: each state shows the Japanese messages of the view, none of the view's English messages
  is left on the screen (the explanation chips, the charts and the shared components are not the
  view's: what they say is checked by the last test), and the values and identifiers (digests, ids,
  state names, `code`) read the same in both languages;
* every message of a view is rendered by some state, or is named as not reachable with the reason;
* the checks are not vacuous: the same run on COPIES of the console broken in five ways must FAIL
  exactly there (an English text written into a view, a message that is not the one the view should
  use, a Japanese message left in English, an English message reworded, an identifier replaced by a
  translated label), and each baseline copy passes.

The data are fixtures built from the OpenAPI types (as the older tests), not a recorded backend: the
views read the same JSON shapes either way, and the recorded-backend replay of the whole console is
Y24's (`selectLive`).

THE LAST TEST (`test_s2_the_whole_screen_has_no_english_sentence_in_japanese`) is the end-of-M10
check: the whole Japanese screen, with the shared components (Y25), the charts (Y30), the explanation
chips (Y27) and the other views (Y29), holds no English sentence outside an identifier. It holds only
when those tasks are done; the orchestrator runs it at verify time, after all of them, and it is not
weakened here.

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

# view -> (states, the number of tests of the file that are not Y26's: the older tests, which must still pass)
VIEWS: dict[str, tuple[int, int]] = {
    "Overview": (5, 10),
    "Cases": (4, 7),
    "CaseDetail": (6, 11),
    "Candidates": (4, 15),
    "CandidateDetail": (5, 6),  # Y33: a state for the recorded dev metrics that cannot be shown as numbers
    "Development": (4, 11),
    "ExperimentDetail": (4, 8),
    "Inference": (4, 8),  # Y36: states for incomplete, not-recorded and empty answers of the supplement
    "Ledger": (3, 13),
    "Monitoring": (1, 6),
    "Releases": (4, 9),
    "ReleaseDetail": (6, 13),
    "PermitDetail": (3, 8),
    "JobDetail": (5, 12),
}
EN = "en: shows its messages in English and no Japanese"
JA = "ja: shows its messages in Japanese and none of its English"
SAME = "values and identifiers read the same in both languages"
EVERY = "every message of the view is rendered by a state here"
WHOLE = "ja: the whole screen holds no English sentence outside an identifier"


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


def run_vitest(cwd: Path, out: Path, files: list[str]) -> list[dict[str, str]]:
    env = offline_env(os.environ, sys.executable)
    for name in os.environ:
        if name.endswith("_LIVE_FIXTURES"):
            env.pop(name, None)
    run = subprocess.run(
        ["npx", "--no-install", "vitest", "run", "--reporter=json", f"--outputFile={out}", *files],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert out.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-800:]}"
    report: dict[str, Any] = json.loads(out.read_text(encoding="utf-8"))
    return [
        {"file": Path(s["name"]).name, "name": t["fullName"], "status": t["status"]}
        for s in report["testResults"]
        for t in s["assertionResults"]
    ]


def view_files() -> list[str]:
    return [f"src/views/{stem}.test.tsx" for stem in VIEWS]


@pytest.fixture(scope="module")
def renders(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, str]]:
    """Every test of the fourteen view files, run once per pytest session."""
    require_toolchain()
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    cache = shared / "y26-render-vitest-result.json"
    with FileLock(str(shared / "y26-render-vitest.lock"), timeout=1200):
        if not cache.is_file():
            tests = run_vitest(CONSOLE, tmp_path_factory.mktemp("y26-render") / "report.json", view_files())
            cache.write_text(json.dumps(tests), encoding="utf-8")
    loaded = json.loads(cache.read_text(encoding="utf-8"))
    assert isinstance(loaded, list)
    return loaded


def named(tests: list[dict[str, str]], stem: str, title: str) -> list[dict[str, str]]:
    prefix = f"{stem} i18n (Y26) {title}"
    return [t for t in tests if t["file"] == f"{stem}.test.tsx" and t["name"].startswith(prefix)]


def passed(tests: list[dict[str, str]], stem: str, title: str, *, at_least: int = 1) -> None:
    hits = named(tests, stem, title)
    assert len(hits) >= at_least, f"{stem}: expected {at_least}+ test(s) named {title!r}, found {len(hits)}"
    bad = [t["name"] for t in hits if t["status"] != "passed"]
    assert bad == [], f"{stem}: did not pass: {bad}"


# ----------------------------------------------------------------------------- English


@pytest.mark.parametrize("stem", list(VIEWS))
def test_s2_the_older_tests_of_the_view_still_pass_in_english(
    renders: list[dict[str, str]], stem: str
) -> None:
    """The English is the text it always was: the tests written before the catalogs pass without an edit."""
    older = [t for t in renders if t["file"] == f"{stem}.test.tsx" and "i18n (Y26)" not in t["name"]]
    assert len(older) >= VIEWS[stem][1], (
        f"{stem}: older tests were removed ({len(older)} of {VIEWS[stem][1]})"
    )
    assert [t["name"] for t in older if t["status"] != "passed"] == []


@pytest.mark.parametrize("stem", list(VIEWS))
def test_s2_every_state_shows_its_messages_in_english_and_no_japanese(
    renders: list[dict[str, str]], stem: str
) -> None:
    passed(renders, stem, EN, at_least=VIEWS[stem][0])


# ----------------------------------------------------------------------------- Japanese


@pytest.mark.parametrize("stem", list(VIEWS))
def test_s2_every_state_shows_japanese_and_none_of_the_views_english(
    renders: list[dict[str, str]], stem: str
) -> None:
    passed(renders, stem, JA, at_least=VIEWS[stem][0])


@pytest.mark.parametrize("stem", list(VIEWS))
def test_s2_values_and_identifiers_read_the_same_in_both_languages(
    renders: list[dict[str, str]], stem: str
) -> None:
    passed(renders, stem, SAME)


@pytest.mark.parametrize("stem", list(VIEWS))
def test_s2_every_message_of_the_view_is_rendered_by_a_state(
    renders: list[dict[str, str]], stem: str
) -> None:
    passed(renders, stem, EVERY)


def test_s2_the_states_cover_what_a_screen_can_be() -> None:
    """The states are named in the test files: loaded, empty, unreadable, loading, an invalid id."""
    for stem in VIEWS:
        text = (SRC / "views" / f"{stem}.test.tsx").read_text(encoding="utf-8")
        states = re.findall(r'^\s*name: "([^"]+)",$', text, flags=re.MULTILINE)
        assert len(states) == VIEWS[stem][0], (stem, states)
    detail = (
        "CaseDetail",
        "CandidateDetail",
        "ExperimentDetail",
        "ReleaseDetail",
        "PermitDetail",
        "JobDetail",
    )
    for stem in detail:
        text = (SRC / "views" / f"{stem}.test.tsx").read_text(encoding="utf-8")
        assert "data-kind='invalid'" in text, f"{stem}: no state for an id that is not valid"
    for stem in ("Overview", "Cases", "Candidates", "Development", "Releases"):
        text = (SRC / "views" / f"{stem}.test.tsx").read_text(encoding="utf-8")
        assert "[role='status']" in text, f"{stem}: no state for a screen that is still loading"
    # the unreadable and the empty states are rendered too
    for stem in ("CaseDetail", "CandidateDetail", "Development", "ReleaseDetail", "JobDetail"):
        text = (SRC / "views" / f"{stem}.test.tsx").read_text(encoding="utf-8")
        assert "[data-unreadable='true']" in text, stem
        assert "[data-empty='true']" in text, stem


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


def set_catalog_value(copy: Path, language: str, stem: str, key: str, value: str) -> None:
    """Replace the value of one catalog message by `value` (any quoting, one line or two)."""
    path = copy / "src" / "i18n" / "messages" / language / "views" / f"{stem}.ts"
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(
        rf'(^\s*"{re.escape(key)}":\s*\n?\s*)(?:"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)*\'),?$', re.M
    )
    assert pattern.search(text), key
    path.write_text(
        pattern.sub(lambda m: f"{m.group(1)}{json.dumps(value, ensure_ascii=False)},", text, count=1), "utf-8"
    )


MUTATIONS = [
    {
        "why": "an English text is written into a view (it shows in Japanese)",
        "stem": "Cases",
        "edit": ("views/Cases.tsx", '{t("views.cases.none")}', "The API listed no case."),
        "fails": [(JA, "no case listed")],
        "passes": [(EN, "no case listed")],
    },
    {
        "why": "a view uses another message than its own (both languages show the wrong text)",
        "stem": "Ledger",
        "edit": ("views/Ledger.tsx", 't("views.ledger.jobs_note")', 't("views.ledger.jobs_title")'),
        "fails": [(EN, "jobs, aggregates and budget"), (JA, "jobs, aggregates and budget")],
        "passes": [(EN, "no budget row and no aggregate")],
    },
    {
        "why": "a Japanese message is left in English",
        "stem": "Development",
        "catalog": (
            "ja",
            "views.development.case_filter_note",
            "A case filter shows experiment loops of that case only: development loops belong to a task, "
            "not to a case, and are hidden while a case is chosen.",
        ),
        "fails": [(JA, "loops listed")],
        "passes": [(EN, "loops listed")],
    },
    {
        "why": "an English message is reworded (the older English tests catch it)",
        "stem": "Overview",
        "catalog": ("en", "views.overview.no_process", "No process runs."),
        "fails_older": "an empty running list is said in words",
        "passes": [(JA, "no process, and the active release operations unreadable")],
    },
    {
        "why": "an identifier is replaced by a translated label",
        "stem": "JobDetail",
        "edit": (
            "views/JobDetail.tsx",
            '<code data-job-id="true">{id}</code>',
            '<code data-job-id="true">{t("views.job_detail.job_id")}</code>',
        ),
        "fails": [(SAME, "")],
        "passes": [(EN, "a batch job")],
    },
]


@pytest.mark.parametrize("mutation", MUTATIONS, ids=[m["why"] for m in MUTATIONS])
def test_s2_the_checks_fail_on_a_broken_copy(
    tmp_path_factory: pytest.TempPathFactory, mutation: dict[str, Any]
) -> None:
    """Each break is made on a copy; the same copy, unbroken, passes the test it must make fail."""
    require_toolchain()
    stem = mutation["stem"]
    file = f"src/views/{stem}.test.tsx"
    copy = copy_console(tmp_path_factory.mktemp("y26-break") / "console")
    clean = run_vitest(copy, tmp_path_factory.mktemp("y26-break-clean") / "report.json", [file])
    targets = [(title, state) for title, state in mutation.get("fails", [])]
    for title, state in targets:
        hits = [t for t in named(clean, stem, f"{title}: {state}" if state else title)]
        assert hits and all(t["status"] == "passed" for t in hits), (
            f"the clean copy does not pass {title} {state}"
        )
    older = mutation.get("fails_older")
    if older is not None:
        hits = [t for t in clean if older in t["name"] and "i18n (Y26)" not in t["name"]]
        assert hits and all(t["status"] == "passed" for t in hits)

    if "edit" in mutation:
        rel, old, new = mutation["edit"]
        edit(copy, rel, old, new)
    else:
        language, key, value = mutation["catalog"]
        set_catalog_value(copy, language, stem, key, value)
    broken = run_vitest(copy, tmp_path_factory.mktemp("y26-break-out") / "report.json", [file])
    for title, state in targets:
        hits = named(broken, stem, f"{title}: {state}" if state else title)
        assert hits and any(t["status"] == "failed" for t in hits), (
            f"{mutation['why']}: {title} {state} did not fail"
        )
    if older is not None:
        hits = [t for t in broken if older in t["name"] and "i18n (Y26)" not in t["name"]]
        assert hits and all(t["status"] == "failed" for t in hits), (
            f"{mutation['why']}: {older!r} did not fail"
        )
    for title, state in mutation.get("passes", []):
        hits = named(broken, stem, f"{title}: {state}")
        assert hits and all(t["status"] == "passed" for t in hits), (
            f"{mutation['why']}: {title} {state} should still pass"
        )


# ----------------------------------------------------------------------------- the end of M10


def test_s2_the_whole_screen_has_no_english_sentence_in_japanese(renders: list[dict[str, str]]) -> None:
    """EXPECTED TO HOLD ONLY AFTER Y25, Y27, Y29 and Y30 ARE DONE (the orchestrator runs it at verify time).

    The whole Japanese screen of each view, in every state, has no English sentence (three English
    words in a row) outside an identifier. What a shared component, a chart or an explanation chip
    still says in English fails it.
    """
    failing = []
    for stem in VIEWS:
        hits = named(renders, stem, WHOLE)
        assert len(hits) == 1, f"{stem}: the whole-screen test is missing"
        if hits[0]["status"] != "passed":
            failing.append(stem)
    assert failing == [], f"English sentences remain in the Japanese screen of: {failing}"
