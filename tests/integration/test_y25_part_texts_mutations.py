"""Y25 mutation tests: a broken copy of the console must fail the checks (I03, ADR-0078 decision 2).

Moved verbatim out of `tests/integration/test_y25_part_texts.py`.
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


PARTS_TEST = "src/scope/parts.i18n.test.tsx"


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


def named(tests: list[dict[str, str]], file: str, case: str, which: str) -> list[dict[str, str]]:
    return [t for t in tests if t["file"] == file and case in t["name"] and t["name"].endswith(which)]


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
