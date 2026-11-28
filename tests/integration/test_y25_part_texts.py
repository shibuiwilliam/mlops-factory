"""Y25-S2: each shared part is shown in English and in Japanese (ADR-0074 decision 2).

The Vitest file `console/src/scope/parts.i18n.test.tsx` renders every part (the confirm-then-act
panel, the error
and freshness panels, the pager and the tables, the kill switch banner, the operations bar, the
resource links, the
detail screen frame, the Project and Model bar and its notes) twice, on the fixtures of the
existing view tests (the
typed fixtures of the read API and a scripted client; there is no real backend in this file, the
parts are shown
with the values the backend's answers have):

* English shows the English the parts always showed and no Japanese;
* Japanese shows Japanese for the console's own text and no English sentence outside an identifier;
* the values (digests, ids, state names, reason codes, numbers, times) read the same in both languages.

Here those tests are run and asserted BY NAME (each case in both languages), the EXISTING tests of
the parts (the
ones written before the language existed, which run in English) are run and must all pass, so
English is shown to be
unchanged, and the run is not vacuous: it FAILS on copies of the console where a part shows English
in Japanese, a
value is translated, or English shows Japanese.

Without Node or `console/node_modules` these tests FAIL with that message (never skip).
"""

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
PARTS_TEST = "src/scope/parts.i18n.test.tsx"
# the tests of the parts that were written before the language: they run in English
EXISTING = [
    "src/components/ActionPanel.test.tsx",
    "src/components/DigestText.test.tsx",
    "src/components/ErrorPanel.test.tsx",
    "src/components/FreshnessBar.test.tsx",
    "src/components/KillSwitchBanner.test.tsx",
    "src/components/MeasureValue.test.tsx",
    "src/components/Pager.test.tsx",
    "src/components/RowsTable.test.tsx",
    "src/components/UnreadablePanel.test.tsx",
    "src/links/ResourceLink.test.tsx",
    "src/links/resources.test.ts",
    "src/scope/scope.test.ts",
    "src/scope/ScopeBar.test.tsx",
    "src/scope/ScopeNote.test.tsx",
    "src/scope/projectReach.test.tsx",
    "src/scope/projectQueries.test.tsx",
    "src/links/crawl.test.tsx",
]

# every case of the parts' test, each shown in both languages
CASES = [
    "Time and Num: the original in the title, the exact digits in data-raw, a missing and an unreadable time",
    "ErrorPanel: a conflict with a hint and the console's own reasons",
    "ErrorPanel: no answer from the console",
    "ErrorPanel and ErrorNotice: a failure that is not an ApiError",
    "ErrorNotice: a forbidden answer",
    "UnreadablePanel",
    "NotFoundPanel and an id of the wrong shape in DetailScreen",
    "Pager with an address the console would refuse",
    "RowsTable: a row with no dimensions and no values, and a refused row",
    "SourcesPanel: a source with its digest, one without, and none at all",
    "PagedRowsPanel: loading, then an empty page with refused rows",
    "FreshnessBar: a refresh that failed, a replay and a missing ledger",
    "FreshnessBar: a time that was never fetched",
    "MeasureValue: the flags, the sample size, the reason and the source",
    "StatusBadge: a status and a missing one",
    "DigestText: the full digest in the title, the copy control in the language",
    "CandidateFacts and a legacy candidate",
    "CandidateFacts: a candidate whose bytes do not match",
    "CaseFacts and ContractsTable",
    "ActionPanel: the edit step with a problem in a field",
    "ActionPanel: a check that returns a catalog message is said in the language of the screen",
    "ActionPanel: the confirmation step",
    "ActionPanel: locked with a reason",
    "ResultSummary: each outcome",
    "LastOperation: a failure that may have been applied",
    "OperationsBar: open, the actor chosen by the console",
    "OperationsBar: read-only with the commands that fix it",
    "OperationsBar: the answer could not be read, and a refresh that failed",
    "ScopeBar: an address that names a Project and a Model that cannot be used, on a detail",
    "ScopeBar: a Project with its Model, and what is addressed by its id",
    "ScopeNote: filtered, partial and global",
    "ScopeNote: an answer that does not match the selection, and one that did not apply it",
    "NotProjectScoped: what is not limited by the Project",
    "KillSwitchScope",
    "ResourceLink: a link with its title, and the values that are not links with the reason",
    "Breadcrumbs, Related and Part",
    "CandidatesTable, WorkflowsTable and LoopsTable",
]
EN = "English shows the English it always showed, and no Japanese"
JA = "Japanese shows Japanese for the console's text and no English sentence; the values are the same"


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
        timeout=900,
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


def shared_report(
    tmp_path_factory: pytest.TempPathFactory, label: str, files: list[str]
) -> list[dict[str, str]]:
    """One Vitest run per pytest session, shared by the workers of `-n`."""
    require_toolchain()
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    cache = shared / f"y25-{label}-result.json"
    with FileLock(str(shared / f"y25-{label}.lock"), timeout=1200):
        if not cache.is_file():
            report = run_vitest(CONSOLE, tmp_path_factory.mktemp(f"y25-{label}") / "report.json", files)
            cache.write_text(
                json.dumps(
                    {
                        "tests": report["tests"],
                        "failed": report["numFailedTests"],
                        "exit": report["exit_code"],
                    }
                ),
                encoding="utf-8",
            )
    loaded = json.loads(cache.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    assert loaded["failed"] == 0, [t for t in loaded["tests"] if t["status"] == "failed"][:5]
    assert loaded["exit"] == 0
    return loaded["tests"]  # type: ignore[no-any-return]


@pytest.fixture(scope="module")
def parts(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, str]]:
    return shared_report(tmp_path_factory, "parts", [PARTS_TEST])


@pytest.fixture(scope="module")
def existing(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, str]]:
    return shared_report(tmp_path_factory, "existing", EXISTING)


def named(tests: list[dict[str, str]], file: str, case: str, which: str) -> list[dict[str, str]]:
    return [t for t in tests if t["file"] == file and case in t["name"] and t["name"].endswith(which)]


@pytest.mark.parametrize("case", CASES)
def test_s2_each_part_shows_english_as_before_and_japanese_with_the_same_values(
    parts: list[dict[str, str]], case: str
) -> None:
    for which in (EN, JA):
        hits = named(parts, "parts.i18n.test.tsx", case, which)
        assert len(hits) == 1, f"{case!r} / {which[:20]!r}: expected one test, found {len(hits)}"
        assert hits[0]["status"] == "passed", hits[0]


def test_s2_the_kill_switch_banner_is_shown_in_both_languages_with_a_scripted_state(
    parts: list[dict[str, str]],
) -> None:
    for locale in ("en", "ja"):
        hits = [
            t
            for t in parts
            if t["file"] == "parts.i18n.test.tsx"
            and "KillSwitchBanner in both languages" in t["name"]
            and f"{locale}: " in t["name"]
        ]
        assert len(hits) == 2, (locale, hits)
        assert all(t["status"] == "passed" for t in hits), hits


def test_s2_english_is_unchanged_the_earlier_tests_of_the_parts_pass_without_edits_to_their_words(
    existing: list[dict[str, str]],
) -> None:
    """The tests of the parts written before the language read English words: they pass in English."""
    by_file: dict[str, list[dict[str, str]]] = {}
    for test in existing:
        by_file.setdefault(test["file"], []).append(test)
    for path in EXISTING:
        name = Path(path).name
        assert name in by_file and len(by_file[name]) >= 2, f"{name}: no test ran"
        bad = [t for t in by_file[name] if t["status"] != "passed"]
        assert bad == [], bad
    assert len(existing) >= 250, len(existing)
    for sample in (
        ("ActionPanel.test.tsx", "sends nothing before the confirmation"),
        ("KillSwitchBanner.test.tsx", "set: says it is SET"),
        ("ErrorPanel.test.tsx", ""),
        ("ScopeNote.test.tsx", "global with a project selected: says it is not filtered by Project"),
    ):
        assert any(t["file"] == sample[0] and sample[1] in t["name"] for t in existing), sample


# ----------------------------------------------------------------------------- the tests can fail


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
        "the operations bar says its reason in English whatever the language",
        "components/OperationsBar.tsx",
        'return t(reason === null ? "components.ops.reason.none" : REASON_KEYS[reason]);',
        'return translate("en", reason === null ? "components.ops.reason.none" : REASON_KEYS[reason]);',
        "OperationsBar: read-only with the commands that fix it",
        JA,
    ),
    (
        "a state name is translated",
        "components/StatusBadge.tsx",
        'missing ? t("components.status.not_recorded") : status.replaceAll("_", " ")',
        'missing ? t("components.status.not_recorded") : status === "succeeded" ? "成功" : status',
        "StatusBadge: a status and a missing one",
        JA,
    ),
    (
        "English shows Japanese",
        "components/Pager.tsx",
        '{t("components.pager.next")}',
        '{t("components.pager.next")}{"次"}',
        "Pager with an address the console would refuse",
        EN,
    ),
    (
        "a digest is cut differently",
        "components/DigestText.tsx",
        "const shown = shortDigest(digest) ?? digest;",
        'const shown = (shortDigest(digest) ?? digest).replace("sha256:a1b2", "sha256:ffff");',
        "DigestText: the full digest in the title, the copy control in the language",
        EN,
    ),
    (
        "the error panel drops the status",
        "components/ErrorPanel.tsx",
        "{statusText(error.status, t)} · {error.code}",
        "{error.code}",
        "ErrorPanel: a conflict with a hint and the console's own reasons",
        EN,
    ),
]


@pytest.mark.parametrize(("label", "rel", "old", "new", "case", "which"), BREAKS, ids=[b[0] for b in BREAKS])
def test_s2_the_checks_fail_on_a_broken_copy(
    tmp_path_factory: pytest.TempPathFactory, label: str, rel: str, old: str, new: str, case: str, which: str
) -> None:
    require_toolchain()
    copy = copy_console(tmp_path_factory.mktemp("y25-s2-break") / "console")
    edit(copy, rel, old, new)
    if "translate(" in new:
        edit(
            copy,
            rel,
            'import { useT } from "../i18n/I18nProvider";',
            'import { useT } from "../i18n/I18nProvider";\nimport { translate } from "../i18n/translate";',
        )
    report = run_vitest(copy, tmp_path_factory.mktemp("y25-s2-break-out") / "report.json", [PARTS_TEST])
    failed = named(
        [t for t in report["tests"] if t["status"] == "failed"], "parts.i18n.test.tsx", case, which
    )
    assert report["exit_code"] != 0 and failed, f"{label}: the test of {case!r} did not fail"
