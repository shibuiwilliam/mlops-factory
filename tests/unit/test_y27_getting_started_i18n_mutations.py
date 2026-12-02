"""Y27 mutation tests: a broken copy of the console must fail the checks (I03, ADR-0078 decision 2).

Moved verbatim out of `tests/unit/test_y27_getting_started_i18n.py`.
Each test copies the console (its `node_modules` linked, not copied), breaks one source in the copy and
runs the console tool (Vitest, the type check, lint or the console check) that must then fail. They are
slow, so they have their own file: a feature verify runs them when its task owns this file, and the
regression runs them all. Test names, parameters and ids are unchanged; the helpers and constants they
need are copied here (pytest's importlib mode: no shared test package). Without Node or
`console/node_modules` they FAIL with the reason (never skip), as in the source file.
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

from mlops_factory.console.webcheck import offline_env

ROOT = Path(__file__).resolve().parents[2]


CONSOLE = ROOT / "console"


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
