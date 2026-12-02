"""Y19 mutation tests: a broken copy of the console must fail the checks (I03, ADR-0078 decision 2).

Moved verbatim out of `tests/unit/test_y19_getting_started.py`.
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
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from mlops_factory.console.webcheck import offline_env

ROOT = Path(__file__).resolve().parents[2]


CONSOLE = ROOT / "console"


PAGE = "GettingStarted.test.tsx"  # the names the Vitest report gives (the file, not the path)


BANNER = "FirstVisitBanner.test.tsx"


TEST_PATHS = {
    PAGE: "src/views/GettingStarted.test.tsx",
    BANNER: "src/gettingStarted/FirstVisitBanner.test.tsx",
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
        "Y19 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def run_vitest(cwd: Path, out: Path, files: list[str]) -> dict[str, Any]:
    env = offline_env(os.environ, sys.executable)
    for name in ("Y04_LIVE_FIXTURES", "Y09_LIVE_FIXTURES", "Y22_LIVE_FIXTURES", "Y19_BACKEND_FACTS"):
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


def _copy_console(dest: Path) -> Path:
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


def replace(old: str, new: str) -> Callable[[str], str]:
    def go(text: str) -> str:
        assert old in text, f"the mutation point is gone: update this test with the source ({old!r})"
        return text.replace(old, new, 1)

    return go


def nav_last(text: str) -> str:
    line = '  { path: "/getting-started", label: "Getting Started", task: null },\n'
    assert line in text
    return text.replace(line, "", 1).replace("\n];", "\n" + line.rstrip("\n") + "\n];", 1)


MUTATIONS: list[tuple[str, str, Callable[[str], str], str, str]] = [
    (
        "an-operation-the-registry-does-not-have",
        "views/GettingStarted.tsx",
        replace(
            "{OPERATION_NAMES.map((name) => (", '{[...OPERATION_NAMES, "approve_permit"].map((name) => ('
        ),
        PAGE,
        "lists exactly the operations of the registry",
    ),
    (
        "an-operation-left-out",
        "views/GettingStarted.tsx",
        replace(
            "{OPERATION_NAMES.map((name) => (",
            '{OPERATION_NAMES.filter((name) => name !== "resume").map((name) => (',
        ),
        PAGE,
        "names the operations the Operations screen really offers",
    ),
    (
        "a-permit-the-console-can-issue",
        "i18n/messages/ja/gettingStarted.ts",
        replace("このコンソールで発行も失効もできません。", "このコンソールで発行も失効もできます。"),
        PAGE,
        "says there is no login, who operations run as, and where a permit is issued instead",
    ),
    (
        "a-permit-claim-in-the-cannot-list",
        "i18n/messages/ja/gettingStarted.ts",
        replace("は、このコンソールでは行えません。{issue}", "を、このコンソールで行えます。{issue}"),
        PAGE,
        "names no login, no sign-in and nothing that reads the open operations as safe",
    ),
    (
        "a-login-is-offered",
        "i18n/messages/ja/gettingStarted.ts",
        replace(
            "ログインはありません。サインインの画面も、tokenの入力欄もありません。",
            "ログインしてください。tokenを入力します。",
        ),
        PAGE,
        "says there is no login",
    ),
    (
        "the-open-operations-called-safe",
        "i18n/messages/ja/gettingStarted.ts",
        replace(
            "ただし、操作はその主体のroleで承認policyにかけられ、roleが許さない操作はbackendが403で拒みます。",
            "ログインや権限の確認により、安全に操作できます。",
        ),
        PAGE,
        "names no login, no sign-in and nothing that reads the open operations as safe",
    ),
    (
        "a-broken-link-in-the-walkthrough",
        "gettingStarted/content.ts",
        replace('{ path: "/cases", text:', '{ path: "/case", text:'),
        PAGE,
        "every step of the walkthrough names a screen of the navigation",
    ),
    (
        "the-project-is-dropped-from-the-links",
        "gettingStarted/ScreenLink.tsx",
        replace("const target = scoped(path);", 'const target = { pathname: path, search: "" };'),
        PAGE,
        "every link of the page leads to a screen the console serves",
    ),
    (
        "the-project-is-dropped-from-the-map-links",
        "gettingStarted/ScreenMap.tsx",
        replace("to: `${target.pathname}${target.search}`,", "to: item.path,"),
        PAGE,
        "every link of the page leads to a screen the console serves",
    ),
    (
        "the-banner-link-drops-the-project",
        "gettingStarted/ScreenLink.tsx",
        replace("const target = scoped(path);", 'const target = { pathname: path, search: "" };'),
        BANNER,
        "is shown on a first visit to any page but the Getting Started page",
    ),
    (
        "the-role-sentence-is-removed",
        "i18n/messages/ja/gettingStarted.ts",
        replace("どの操作が成功するかは、操作主体のroleで決まります。", ""),
        PAGE,
        "says that the role of the resolved actor decides which operation succeeds",
    ),
    (
        "the-old-no-protection-sentence-is-back",
        "i18n/messages/ja/gettingStarted.ts",
        replace(
            "ただし、操作はその主体のroleで承認policyにかけられ、roleが許さない操作はbackendが403で拒みます。",
            "ログインや権限の確認による保護はありません。",
        ),
        PAGE,
        "says plainly that any process on this Mac can operate",
    ),
    (
        "a-role-the-policy-does-not-give",
        "gettingStarted/content.ts",
        replace('roles: ["reviewer"],', 'roles: ["reviewer", "model_operator"],'),
        PAGE,
        "gives each operation its roles",
    ),
    (
        "a-bare-factory-permit-command",
        "views/GettingStarted.tsx",
        replace(
            "{ issue: code(COMMANDS.permitIssue), revoke: code(COMMANDS.permitRevoke) },",
            '{ issue: code("factory permit"), revoke: code("factory permit") },',
        ),
        PAGE,
        "says there is no login, who operations run as, and where a permit is issued instead",
    ),
    (
        "the-subject-changed-refusal-is-not-named",
        "views/GettingStarted.tsx",
        replace('code: code("subject_changed")', 'code: code("refused")'),
        PAGE,
        "names the refusal when the registration of the operating actor changed",
    ),
    (
        "a-walkthrough-step-with-another-name",
        "i18n/messages/ja/gettingStarted.ts",
        replace(
            '"gettingStarted.walk.cases":\n    "ケースで、',
            '"gettingStarted.walk.cases":\n    "プロジェクトを選ぶ。ケースで、',
        ),
        PAGE,
        "every step of the walkthrough begins with the name its link has",
    ),
    (
        "the-focus-is-lost-when-the-banner-closes",
        "gettingStarted/FirstVisitBanner.tsx",
        replace("          onClosed();\n", ""),
        BANNER,
        "moves the focus to the view when it is closed",
    ),
    (
        "the-lookup-count-is-a-live-region",
        "gettingStarted/GlossaryLookup.tsx",
        replace(
            '<p className="hint" data-testid="glossary-count">',
            '<p className="hint" role="status" data-testid="glossary-count">',
        ),
        PAGE,
        "announces the result to a screen reader when asked",
    ),
    (
        "the-page-is-not-first-in-the-navigation",
        "nav.ts",
        nav_last,
        PAGE,
        "is the first entry of the navigation and opens from it",
    ),
    (
        "a-screen-missing-from-the-map",
        "gettingStarted/ScreenMap.tsx",
        replace("NAV.map((item, index)", "NAV.slice(1).map((item, index)"),
        PAGE,
        "draws the map in the chart frame",
    ),
    (
        "the-examples-shown-raw",
        "views/GettingStarted.tsx",
        replace("                <Num value={raw} />\n", "                {raw}\n"),
        PAGE,
        "shows the examples through the console's own formatting",
    ),
    (
        "a-case-sensitive-glossary-search",
        "gettingStarted/GlossaryLookup.tsx",
        replace("const needle = query.trim().toLowerCase();", "const needle = query.trim();"),
        PAGE,
        "is the entrance to the glossary",
    ),
    (
        "storage-errors-are-not-caught",
        "gettingStarted/firstVisit.ts",
        replace("  } catch {\n    return false;\n  }", "  } catch (error) {\n    throw error;\n  }"),
        BANNER,
        "goes on working when the browser's storage refuses everything",
    ),
    (
        "a-value-that-is-not-the-mark-is-stored",
        "gettingStarted/firstVisit.ts",
        replace(
            'export const DISMISSED_VALUE = "1";',
            'export const DISMISSED_VALUE = "closed-by-fct_0123456789abcdef";',
        ),
        BANNER,
        "closes, and what is kept is the one constant mark",
    ),
    (
        "the-banner-does-not-close",
        "gettingStarted/FirstVisitBanner.tsx",
        replace("          setClosed(true);\n", ""),
        BANNER,
        "closes, and what is kept is the one constant mark",
    ),
    (
        "the-banner-on-the-page-it-points-to",
        "gettingStarted/FirstVisitBanner.tsx",
        replace(" || location.pathname === GETTING_STARTED_PATH", ""),
        BANNER,
        "is not shown on the Getting Started page itself",
    ),
    (
        "the-closed-mark-is-ignored-on-the-next-visit",
        "gettingStarted/firstVisit.ts",
        replace("=== DISMISSED_VALUE;", "!== null;"),
        BANNER,
        "is a first visit again when the stored value is anything but the mark",
    ),
]


@pytest.mark.parametrize(
    ("rel", "mutate", "test_file", "must_fail"),
    [m[1:] for m in MUTATIONS],
    ids=[m[0] for m in MUTATIONS],
)
def test_the_vitest_checks_fail_on_a_source_broken_in_that_way(
    tmp_path: Path, rel: str, mutate: Callable[[str], str], test_file: str, must_fail: str
) -> None:
    require_toolchain()
    copy = _copy_console(tmp_path / "console")
    path = copy / "src" / rel
    path.write_text(mutate(path.read_text(encoding="utf-8")), encoding="utf-8")
    report = run_vitest(copy, tmp_path / "report.json", [TEST_PATHS[test_file]])
    failed = [t["name"] for t in report["tests"] if t["status"] == "failed"]
    assert report["exit_code"] != 0
    assert any(must_fail in n for n in failed), (must_fail, failed[:6])
