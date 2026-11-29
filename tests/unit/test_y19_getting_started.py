"""Y19 (M9, ADR-0073 decision 8): the Getting Started page of the console frontend.

`/getting-started` is the FIRST entry of the navigation. It is static text inside the app: what the
console can and cannot do, a three-minute walkthrough, a map of the screens (drawn in the chart
frame, with its table), how to read the Project and Model, the chips, the numbers and the times, how
to operate (there is no login; operations run as the actor the console resolved at its start; a
permit is issued with the CLI or on :8200, never here), and the entrance to the glossary. A banner
on the first visit points to it.

S1 (reachable, complete, no broken link): the page is the first navigation entry and a route; every
section shows with its heading and its chip; the map has a box per screen of the navigation and the
same screens in its table; every link of the page (text, picture list, table) leads to a screen
`routes.tsx` serves and keeps the Project of the address; the Y13 chip-coverage run includes the
page. S2 (what is written is what exists): the operations the page lists are the registry of
`api/operations.ts`, the panels of the Operations screen and the backend's own `OPERATIONS`; nothing
the console does not do is written as something it does (no login, no permit issue or revoke, no
acceptance evaluation, no promotion); the open operations are never called safe. S3 (no secret, no
raw data, works without storage): the page and its sources hold no secret, token, digest or foreign
address; the only use of browser storage is the closed-banner mark of `firstVisit.ts` (a constant,
in try/catch) and the banner works when storage throws.

The behaviour is asserted by running the Vitest files BY NAME; the run is repeated on COPIES of the
source broken in the ways that matter (an operation added or left out, a permit that "can" be
issued, a login, a word of safety, a broken link, a banner that throws with storage, a stored value
that is not the mark ...): the same tests must then FAIL. The static scanners are run on bad text
too, so a scan that finds nothing is not a blind one.

Without Node or `console/node_modules` these tests FAIL with that message (never skip).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from filelock import FileLock

from mlops_factory.console.actions import OPERATIONS as BACKEND_OPERATIONS
from mlops_factory.console.webcheck import offline_env

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
SRC = CONSOLE / "src"
GENERATED = SRC / "api" / "generated"
SUPPORT = {"testing.tsx", "testFixtures.ts", "setup.ts"}
PAGE_FILES = [
    "views/GettingStarted.tsx",
    "gettingStarted/content.ts",
    "gettingStarted/ScreenMap.tsx",
    "gettingStarted/ScreenLink.tsx",
    "gettingStarted/GlossaryLookup.tsx",
    "gettingStarted/FirstVisitBanner.tsx",
    "gettingStarted/firstVisit.ts",
]
Y19_FILES = [
    "src/views/GettingStarted.test.tsx",
    "src/gettingStarted/FirstVisitBanner.test.tsx",
    "src/chipCoverage.test.tsx",
]
PAGE = "GettingStarted.test.tsx"  # the names the Vitest report gives (the file, not the path)
BANNER = "FirstVisitBanner.test.tsx"
TEST_PATHS = {
    PAGE: "src/views/GettingStarted.test.tsx",
    BANNER: "src/gettingStarted/FirstVisitBanner.test.tsx",
}

# the words of a login, and of safety: none may be in what is read or in what the code does (the Y22 scan)
LOGIN_WORDS = re.compile(
    r"sign[ -]?in|sign[ -]?out|log[ -]?in|log[ -]?out|\blogin\b|\blogout\b|password|actor token"
    r"|\bsession\b|authenticated|\bcredential\b|\bLoginView\b|\bLoginForm\b|anonymous",
    re.IGNORECASE,
)
SAFE_WORDS = re.compile(
    r"\b(safe|safely|safer|secure|secured|securely|protected|trusted|guarded|authori[sz]ed)\b", re.IGNORECASE
)
SECRET_SHAPES = re.compile(
    r"fct_[A-Za-z0-9_-]{8,}|Bearer\s|sha256:[0-9a-f]{16}|https?://|(?<![:\w])//[a-z0-9-]+\.[a-z]{2,}"
    r"|[\w.+-]+@[\w-]+\.[a-z]{2,}|-----BEGIN|api[_-]?key|secret\s*[:=]",
    re.IGNORECASE,
)
STORAGE = re.compile(r"\b(?:localStorage|sessionStorage|indexedDB)\b|document\s*\.\s*cookie")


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


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*[\s\S]*?\*/", "", text)
    return re.sub(r"(?m)(?<![:\w])//[^\n]*", "", text)


def source(rel: str) -> str:
    return strip_comments((SRC / rel).read_text(encoding="utf-8"))


def app_files() -> list[Path]:
    return [
        p
        for p in sorted(SRC.rglob("*"))
        if p.suffix in {".ts", ".tsx"}
        and GENERATED not in p.parents
        and ".test." not in p.name
        and p.name not in SUPPORT
    ]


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


@pytest.fixture(scope="module")
def vitest(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, str]]:
    """The Y19 Vitest files, run once per pytest session (the console's tests use real timers: see Y04)."""
    require_toolchain()
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    cache = shared / "y19-vitest-result.json"
    with FileLock(str(shared / "y19-vitest.lock"), timeout=1500):
        if not cache.is_file():
            report = run_vitest(CONSOLE, tmp_path_factory.mktemp("y19-vitest") / "report.json", Y19_FILES)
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


# ----------------------------------------------------------------------------- what the sources declare


def nav_paths() -> list[str]:
    return re.findall(r'\{ path: "([^"]+)", label: "[^"]+", task: null \}', source("nav.ts"))


def registry_operations() -> list[str]:
    text = source("api/operations.ts")
    block = re.search(r"export const OPERATION_NAMES = \[([^\]]*)\] as const", text)
    assert block, "the operation registry moved: update this test with the source"
    return re.findall(r'"(\w+)"', block.group(1))


def guide_operations() -> list[str]:
    text = source("gettingStarted/content.ts")
    block = text[text.index("export const OPERATION_GUIDE") : text.index("export interface ScreenNote")]
    return re.findall(r"^  (\w+): \{$", block, re.MULTILINE)


def note_paths() -> list[str]:
    text = source("gettingStarted/content.ts")
    block = text[text.index("export const SCREEN_NOTES") : text.index("export interface Step")]
    return re.findall(r'^  "([^"]+)": \{ group:', block, re.MULTILINE)


def walkthrough_paths() -> list[str]:
    text = source("gettingStarted/content.ts")
    block = text[text.index("export const WALKTHROUGH") : text.index("export const NUMBER_EXAMPLES")]
    return re.findall(r'\{ path: "([^"]+)", text:', block)


def route_paths() -> list[str]:
    return re.findall(r'\{ path: "([^"]+)", View: \w+ \}', source("routes.tsx"))


# ---------------------------------------- S1: reachable, complete, no broken link


def test_s1_the_page_is_the_first_entry_of_the_navigation_and_a_route() -> None:
    paths = nav_paths()
    assert paths[0] == "/getting-started" and len(paths) == len(set(paths)) >= 16
    assert {"/quick", "/tracking", "/evaluations"} <= set(paths)
    assert '{ path: "/getting-started", label: "Getting Started", task: null }' in source("nav.ts")
    assert "/getting-started" in route_paths()
    assert re.search(r'\{ path: "/getting-started", View: GettingStarted \}', source("routes.tsx"))
    assert (SRC / "views" / "GettingStarted.tsx").is_file() and (
        SRC / "views" / "GettingStarted.test.tsx"
    ).is_file()
    # a navigation entry is a route, and the map's screens are the navigation's entries (no list of its own)
    assert set(paths) <= set(route_paths())
    assert note_paths() == paths or sorted(note_paths()) == sorted(paths)
    assert "NAV.map(" in source("gettingStarted/ScreenMap.tsx")


def test_s1_every_walkthrough_step_and_every_link_target_is_a_screen_of_the_navigation() -> None:
    known = set(nav_paths())
    steps = walkthrough_paths()
    assert len(steps) >= 5 and set(steps) <= known, set(steps) - known
    assert steps[0] == "/"
    content = source("gettingStarted/content.ts")
    assert 'export const OPERATIONS_PATH = "/operations";' in content and "/operations" in known
    # every address written in the page's sources is a screen (any other literal would be a broken link)
    for rel in PAGE_FILES:
        for literal in re.findall(r'"(/[a-z][a-z-]*)"', source(rel)):
            assert literal in set(route_paths()), f"{rel}: {literal} is not a route"
    # the page links only through `ScreenLink` (the charts' link maker: an internal path, the Project kept)
    for rel in ("views/GettingStarted.tsx", "gettingStarted/FirstVisitBanner.tsx"):
        text = source(rel)
        assert not re.search(r"<a[\s>]|\bhref\s*=", text), f"{rel}: an anchor of its own"
        assert "<ScreenLink" in text, rel
        assert not re.search(
            r"\b(?:Link|NavLink)\b[^;]*react-router|react-router[^;]*\b(?:Link|NavLink)\b", text
        ), f"{rel}: the router's Link is made only by the files tests/unit/test_y15_project_selector.py lists"
    link = source("gettingStarted/ScreenLink.tsx")
    assert "useScoped()" in link and "scoped(path)" in link and "MaybeLink" in link
    assert "scoped(item.path)" in source("gettingStarted/ScreenMap.tsx")


def test_s1_vitest_the_page_opens_from_the_navigation_and_shows_every_section(
    vitest: list[dict[str, str]],
) -> None:
    for title in (
        "is the first entry of the navigation and opens from it",
        "is a route of the console, and every entry of the navigation has a route",
        "shows every section, each with a heading and an explanation chip",
        "says what the console can and cannot do",
        "has a note for every screen of the navigation and for no other",
        "every step of the walkthrough names a screen of the navigation",
        "every step of the walkthrough begins with the name its link has",
        "opens a screen from a link of the walkthrough",
        "does not read the API for itself and sends no write",
    ):
        passed(vitest, PAGE, title)


def test_s1_vitest_the_map_is_drawn_in_the_chart_frame_with_its_table(vitest: list[dict[str, str]]) -> None:
    passed(vitest, PAGE, "draws the map in the chart frame: a box per screen of the navigation")
    frame = source("gettingStarted/ScreenMap.tsx")
    assert "<ChartFrame" in frame and 'from "../charts/ChartFrame"' in frame
    assert "<svg" not in frame, "the only <svg> of the console is ChartFrame's"
    assert 'term="concept.start_screen_map"' in frame


def test_s1_vitest_no_link_is_broken(vitest: list[dict[str, str]]) -> None:
    passed(vitest, PAGE, "every link of the page leads to a screen the console serves")


def test_s1_the_chip_coverage_run_includes_the_page(vitest: list[dict[str, str]]) -> None:
    hits = [
        t
        for t in vitest
        if t["file"] == "chipCoverage.test.tsx" and t["name"].endswith("Getting Started (/getting-started)")
    ]
    assert [t["status"] for t in hits] == ["passed"], hits


# ---------------------------------------- S2: what is written is what exists


def test_s2_the_operations_the_page_can_name_are_the_registry_and_the_backends() -> None:
    registry = registry_operations()
    assert registry == ["stop", "resume", "cancel_job", "cancel_workflow", "review_decide"]
    assert sorted(guide_operations()) == sorted(registry), (
        "OPERATION_GUIDE must name every operation, and only them"
    )
    assert sorted(BACKEND_OPERATIONS) == sorted(registry), (
        "the console's registry and the backend's OPERATIONS differ"
    )
    page = source("views/GettingStarted.tsx")
    assert "OPERATION_NAMES.map(" in page and "OPERATION_GUIDE[name]" in page
    # the page writes no operation name of its own
    for name in registry:
        assert not re.search(rf'"{name}"', page), f"{name} is written by hand in the page"
    guide = source("gettingStarted/content.ts")
    for name in registry:
        assert f'term: "operation.{name}"' in guide


def test_s2_vitest_the_operations_listed_are_the_registry_and_the_panels_of_the_operations_screen(
    vitest: list[dict[str, str]],
) -> None:
    passed(vitest, PAGE, "lists exactly the operations of the registry, once each")
    passed(
        vitest,
        PAGE,
        "names the operations the Operations screen really offers (its panels), no more and no fewer",
    )


def test_s2_vitest_nothing_the_console_does_not_do_is_written_as_something_it_does(
    vitest: list[dict[str, str]],
) -> None:
    passed(
        vitest, PAGE, "says there is no login, who operations run as, and where a permit is issued instead"
    )
    passed(vitest, PAGE, "names no login, no sign-in and nothing that reads the open operations as safe")
    passed(
        vitest,
        PAGE,
        "says plainly that any process on this Mac can operate as the resolved actor",
    )
    passed(vitest, PAGE, "reads the same on a console that resolved nobody")
    passed(vitest, PAGE, "says that the role of the resolved actor decides which operation succeeds")
    passed(vitest, PAGE, "names the refusal when the registration of the operating actor changed")


def test_s2_the_sources_of_the_page_have_no_login_word_and_no_word_that_reads_the_operations_as_safe() -> (
    None
):
    seen: list[str] = []
    for rel in PAGE_FILES:
        text = source(rel)
        for pattern in (LOGIN_WORDS, SAFE_WORDS):
            seen += [f"{rel}: {m.group(0)}" for m in pattern.finditer(text)]
        # nothing is promised that the console does not do (the claims, in the page's own Japanese)
        for claim in (
            r"permit[^。\n]{0,20}(?:発行|失効)[^。\n]{0,12}(?:できます|行えます|します)",
            r"受入評価を(?:実行|行)(?:できます|します)",
            r"ログイン(?:して|できます|します|が必要)",
            r"サインイン(?:して|できます|します)",
            r"(?:昇格|配備)(?:できます|します)",
            r"安全に|安心して|保護されて(?:います|いる)",
        ):
            seen += [f"{rel}: {m.group(0)}" for m in re.finditer(claim, text)]
    assert seen == [], "the page says something it must not:\n" + "\n".join(seen)


def test_s2_the_scanners_are_not_blind() -> None:
    bad = 'const t = "Sign in to operate"; const u = "Operations are secured";'
    bad += ' const v = "permitを発行できます";'
    assert LOGIN_WORDS.search(bad) and SAFE_WORDS.search(bad)
    assert re.search(r"permit[^。\n]{0,20}(?:発行|失効)[^。\n]{0,12}(?:できます|行えます|します)", bad)
    assert not LOGIN_WORDS.search(strip_comments("// Sign in\n/* login */ const a = 1;"))
    assert not SAFE_WORDS.search("Operations are open: anyone who can reach this port can run them.")


# ---------------------------------------- S3: no secret, no raw data, no storage needed


def test_s3_the_page_sources_hold_no_secret_no_foreign_address_and_no_raw_html() -> None:
    seen: list[str] = []
    for rel in PAGE_FILES:
        text = source(rel)
        seen += [f"{rel}: {m.group(0)}" for m in SECRET_SHAPES.finditer(text)]
        seen += [
            f"{rel}: {m.group(0)}"
            for m in re.finditer(
                r"dangerouslySetInnerHTML|innerHTML|outerHTML|eval\(|new Function|<form\b"
                r"|type=\"password\"|\bfetch\(|XMLHttpRequest",
                text,
            )
        ]
        assert not re.search(r"(?<![\w-])style\s*=", text), f"{rel}: an inline style"
    assert seen == [], "\n".join(seen)
    probe = 'const a = "fct_0123456789abcdef"; const b = "https://example.org/x"; const c = "Bearer abc";'
    assert len(SECRET_SHAPES.findall(probe)) == 3


def test_s3_browser_storage_is_used_in_one_file_for_one_constant_mark_and_always_in_try_catch() -> None:
    users = [
        p.relative_to(SRC).as_posix()
        for p in app_files()
        if STORAGE.search(strip_comments(p.read_text(encoding="utf-8")))
    ]
    assert users == ["gettingStarted/firstVisit.ts"], users
    text = source("gettingStarted/firstVisit.ts")
    assert 'export const DISMISSED_KEY = "mlops-factory.getting-started.dismissed";' in text
    assert 'export const DISMISSED_VALUE = "1";' in text
    assert not re.search(r"sessionStorage|indexedDB|document\s*\.\s*cookie", text)
    # exactly one read and one write, each inside its own try with a catch
    assert (
        len(re.findall(r"localStorage\.getItem\(", text)) == 1
        and len(re.findall(r"localStorage\.setItem\(", text)) == 1
    )
    assert len(re.findall(r"\btry \{", text)) == 2 and len(re.findall(r"\} catch \{", text)) == 2
    for call in ("getItem", "setItem"):
        before = text[: text.index(f"localStorage.{call}(")]
        assert before.rfind("try {") > before.rfind("} catch {"), f"{call} is outside a try"
    # the write names only the two constants: no value of the page, the address or the API
    assert re.search(r"setItem\(DISMISSED_KEY, DISMISSED_VALUE\)", text)
    # the banner does not touch storage itself, and the page does not at all
    assert not STORAGE.search(source("gettingStarted/FirstVisitBanner.tsx"))
    assert not STORAGE.search(source("views/GettingStarted.tsx"))
    assert not STORAGE.search(source("gettingStarted/GlossaryLookup.tsx"))


def test_s3_vitest_the_banner_works_when_storage_is_unavailable(vitest: list[dict[str, str]]) -> None:
    for title in (
        "is shown on a first visit to any page but the Getting Started page",
        "is not shown on the Getting Started page itself",
        "closes, and what is kept is the one constant mark",
        "stays closed on the next visit, on every page, once the mark is kept",
        "is a first visit again when the stored value is anything but the mark",
        "goes on working when the browser's storage refuses everything",
        "reads and writes storage only through its two functions, and neither throws when storage does",
        "survives a storage that reads but cannot write",
        "is not the bar of the operations",
        "moves the focus to the view when it is closed",
    ):
        passed(vitest, BANNER, title)


def test_s3_vitest_no_secret_no_raw_data_and_no_control_that_operates(vitest: list[dict[str, str]]) -> None:
    passed(
        vitest, PAGE, "holds no secret, no token, no digest, no address of another origin and no raw record"
    )
    passed(vitest, PAGE, "has no control that operates")
    passed(vitest, PAGE, "keeps a hostile search text as text, and sends and stores nothing of it")


def test_s3_the_glossary_entrance_and_the_numbers_and_times(vitest: list[dict[str, str]]) -> None:
    passed(vitest, PAGE, "is the entrance to the glossary")
    passed(vitest, PAGE, "lists at most a bounded number of entries and says so")
    passed(vitest, PAGE, "announces the result to a screen reader when asked")
    passed(vitest, PAGE, "shows the examples through the console's own formatting")
    passed(vitest, PAGE, "explains the Project and Model and the chips with the real words of the controls")


# ----------------------------------------------------------------------------- the checks are not vacuous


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
