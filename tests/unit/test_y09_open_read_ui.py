"""Y09-S1 / Y09-S2: the console frontend opens on every screen with no login (ADR-0072, ADR-0073
decision 9).

M9 (Y20, Y22) removed the login the Y09 tests were written around: there is no sign-in, no session
and no anonymous viewer any more. What Y09 stands for is unchanged and is checked against the new
contract: the console is open to read, and what it does with that is decided by `GET /api/me`
(`can_operate`, or a reason).

S1 (every screen at once): the Vitest tests of `console/src/openRead.test.tsx` are run here and
asserted BY NAME to have passed: every navigation entry (models, release, inference, monitoring,
ledger, pipelines, search, development, async jobs, ...) renders with no login wall, the bar that
says the operations are open, and only reads; the same for a console that resolved nobody (read-
only, with its reason); a failure to read who operations run as is that failure, not a wall. S2
(operations): the same run shows every operation panel enabled for an operating actor and disabled,
with the console's reason, for a console that resolved nobody; the confirmation step stands between
a click and a request; the CSRF header goes with the request and no token anywhere. Static checks
back it: every `ActionPanel` of the Operations screen is given the lock and the actor's name, no
other source file calls a write operation, and the browser stores nothing. The Vitest run is also
repeated on a COPY whose source is broken in the two ways that matter (a wall that waits for the
identity check; operations that stay open for a console with no actor): the same tests must then
FAIL, so the checks cannot pass vacuously.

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
GENERATED = SRC / "api" / "generated"
SUPPORT = {"testing.tsx", "testFixtures.ts", "setup.ts"}
# the screens of the console (nav.ts): all of them must be shown at once
SCREENS = (
    "Getting Started",
    "Overview",
    "Cases",
    "Models",
    "Release",
    "Inference",
    "Monitoring and review",
    "Ledger",
    "Operations",
    "Pipelines",
    "Search",
    "Development",
    "Inference jobs",
    "Quick",
    "Tracking",
    "Evaluations",
    "Data & Reports",
    "Activity",
)
WRITE_METHODS = (
    "stopKillSwitch",
    "resumeKillSwitch",
    "cancelJob",
    "cancelWorkflow",
    "decideReview",
)


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y09 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*[\s\S]*?\*/", "", text)
    return re.sub(r"(?m)(?<![:\w])//[^\n]*", "", text)


# Y19 (ADR-0073 decision 8): the ONE file allowed to touch `localStorage`. It keeps the constant "1" under
# one key (the first-visit banner was closed): no token, no value of the API, no selection. The rest of the
# storage ban stays: `sessionStorage`, `indexedDB` and cookies are forbidden there too, and every other file
# may use none of them.
STORAGE_EXCEPTION = "gettingStarted/firstVisit.ts"
_COOKIE = r"document\s*\.\s*cookie"
STORAGE_BAN = rf"\b(?:localStorage|sessionStorage|indexedDB)\b|{_COOKIE}"
STORAGE_BAN_IN_EXCEPTION = rf"\b(?:sessionStorage|indexedDB)\b|{_COOKIE}"


def app_files() -> list[Path]:
    return [
        p
        for p in sorted(SRC.rglob("*"))
        if p.suffix in {".ts", ".tsx"}
        and GENERATED not in p.parents
        and ".test." not in p.name
        and p.name not in SUPPORT
    ]


def source(rel: str) -> str:
    return strip_comments((SRC / rel).read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------- run Vitest (the Y09 files)


def run_vitest(src_dir_cwd: Path, out: Path, files: list[str]) -> dict[str, Any]:
    env = offline_env(os.environ, sys.executable)
    env.pop("Y04_LIVE_FIXTURES", None)
    run = subprocess.run(
        ["npx", "--no-install", "vitest", "run", "--reporter=json", f"--outputFile={out}", *files],
        cwd=src_dir_cwd,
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


Y09_FILES = [
    "src/openRead.test.tsx",
    "src/components/ActionPanel.test.tsx",
    "src/api/client.test.ts",
    "src/views/Operations.test.tsx",
    "src/App.test.tsx",
]


@pytest.fixture(scope="module")
def vitest(tmp_path_factory: pytest.TempPathFactory) -> list[dict[str, str]]:
    """The Y09 Vitest files, run once per pytest session (the console's tests use real timers: see Y04)."""
    require_toolchain()
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    cache = shared / "y09-vitest-result.json"
    with FileLock(str(shared / "y09-vitest.lock"), timeout=1500):
        if not cache.is_file():
            report = run_vitest(CONSOLE, tmp_path_factory.mktemp("y09-vitest") / "report.json", Y09_FILES)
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


# ----------------------------------------------------------------------------- S1


def test_s1_every_screen_renders_at_once_with_no_wall(vitest: list[dict[str, str]]) -> None:
    for title in (
        "renders with no login wall, the open-operations bar, and only reads",
        "renders for a console that resolved nobody: read-only bar with the reason, GET only",
    ):
        hits = passed(vitest, "openRead.test.tsx", title, at_least=len(SCREENS))
        names = " | ".join(t["name"] for t in hits)
        for screen in SCREENS:
            assert f"{screen} (" in names, f"no render test for the screen {screen!r}: {title}"
    nav = (SRC / "nav.ts").read_text(encoding="utf-8")
    assert set(re.findall(r'label: "([^"]+)"', nav)) == set(SCREENS), (
        "nav.ts and this test disagree on the screens"
    )


def test_s1_who_operations_run_as_decides_the_controls_and_never_a_wall(
    vitest: list[dict[str, str]],
) -> None:
    for title in (
        "shows the operating actor and the role on the overview (a null actor is handled)",
        "shows no actor and no role, and says disabled, when nobody was resolved",
        "makes no write call, shows no sign-in form and no token field until an operation is confirmed",
        "a 401 on the way in is no login wall: the screen is shown and nobody is asked for a token",
        "a failure to read who operations run as is the failure, not a wall and not 'open'",
    ):
        passed(vitest, "openRead.test.tsx", title)
    passed(vitest, "App.test.tsx", "the console opens with no login and no session", at_least=3)


def test_s1_the_layout_is_not_conditional_on_the_identity_check() -> None:
    app = source("App.tsx")
    assert not (SRC / "views" / "LoginView.tsx").exists(), "the login view is back"
    assert "LoginView" not in app and "authenticated" not in app
    # nothing in the way: no early return waits for, or refuses on, the answer of `/api/me`
    assert not re.search(r"if\s*\(\s*me\.(isPending|isError|isLoading)", app)
    assert not re.search(r"return\s+<p role=\"status\">", app)
    # the bar is rendered once, for every page, before the routes
    assert len(re.findall(r"<OperationsBar\b", app)) == 1
    assert app.index("<OperationsBar") < app.index("<Routes>")
    assert "<OperationsBar me={me} />" in app


def test_s1_the_generated_client_knows_the_identity_answer() -> None:
    doc = json.loads((CONSOLE / "openapi.json").read_text(encoding="utf-8"))
    me = doc["components"]["schemas"]["MeResponse"]
    assert "authenticated" not in me["properties"] and "authenticated" not in me["required"]
    for field in ("can_operate", "actor_id", "role", "read_only", "reason", "remedies", "auto_selected"):
        assert field in me["properties"], field
    types = (GENERATED / "schema.d.ts").read_text(encoding="utf-8")
    block = types[types.index("MeResponse: {") :]
    block = block[: block.index("};")]
    assert "can_operate: boolean;" in block and "authenticated" not in block
    # the client guard accepts exactly the two shapes: an operating actor with a role and no reason, or a
    # read-only console with no actor and a reason; a contradiction is refused
    client = source("api/client.ts")
    assert 'typeof value.can_operate !== "boolean"' in client
    assert "if (value.can_operate) {" in client and "REASONS.includes(value.reason)" in client
    assert "!value.read_only" in client and "value.reason === null" in client
    assert "value.actor_id === null" in client and "value.role === null" in client
    for gone in ("login(", "logout(", "expires_in_s", "LoginRequest", "/api/session"):
        assert gone not in client, gone


# ----------------------------------------------------------------------------- S2


def test_s2_every_operation_follows_what_the_console_says_it_can_do(vitest: list[dict[str, str]]) -> None:
    for title in (
        "with an operating actor every operation panel is enabled and states who it runs as",
        "with nobody resolved every panel is shown, disabled, with the reason; clicking sends nothing",
        "locked fields cannot be filled in and the confirmation cannot be reached",
        "an operation works end to end with no login: CSRF header, confirmation, no token",
        "when the actor goes away during a confirmation, the panel is locked again and nothing is sent",
        "a locked panel that becomes enabled again starts from the edit step, not from the old confirmation",
        "every disabled control of a locked panel is tied to the reason (aria-describedby)",
    ):
        passed(vitest, "openRead.test.tsx", title)
    passed(
        vitest,
        "ActionPanel.test.tsx",
        "ActionPanel: locked (the console resolved no operating actor",
        at_least=3,
    )
    # the operation flows of Y06 (stop, cancel, review; CSRF; the confirmation) still pass, without a token
    for title in (
        "Operations: stop",
        "Operations: nobody could be resolved (read-only)",
        "Operations: cancel",
        "Operations: review queue",
    ):
        passed(vitest, "Operations.test.tsx", title)


def test_s2_nothing_is_kept_in_the_browser_and_no_token_is_sent(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "openRead.test.tsx", "keeps nothing of the operations in the browser's storage or cookies")
    passed(vitest, "client.test.ts", "sends nothing but the documented fields in a write body: no credential")
    for path in app_files():
        text = strip_comments(path.read_text(encoding="utf-8"))
        excepted = path.relative_to(SRC).as_posix() == STORAGE_EXCEPTION
        ban = STORAGE_BAN_IN_EXCEPTION if excepted else STORAGE_BAN
        assert not re.search(ban, text), path
        assert not re.search(r"\?[^\"'`]*token=|[?&]token\b", text), f"{path}: a token in a URL"
        assert 'type="password"' not in text, f"{path}: a password field"


def test_s2_the_operations_screen_gives_the_lock_and_the_actor_to_every_action_panel() -> None:
    operations = source("views/Operations.tsx")
    panels = re.findall(r"<ActionPanel\b", operations)
    locks = re.findall(r"lockedReason=\{lockedReason\}", operations)
    names = re.findall(r"runsAs=\{runsAs\}", operations)
    assert len(panels) == 5 and len(locks) == len(panels) == len(names), (len(panels), len(locks), len(names))
    # the lock is set exactly when the console cannot operate (or has not said yet): never from a session
    assert "profile.can_operate" in operations and "profile === undefined" in operations
    assert not re.search(r"authenticated|anonymous", operations)
    panel = source("components/ActionPanel.tsx")
    # every way forward checks the lock: typing, the confirmation and the send
    assert panel.count("if (locked) return;") >= 2
    assert (
        "if (locked || !ready || requestId === null || acting.isPending || inFlight.current) return;" in panel
    )
    assert "disabled={locked}" in panel and "const canConfirm = !locked &&" in panel
    # the one send is behind the confirmation: `submit` is reached only from the confirm button
    assert panel.count("acting.mutate(") == 1
    assert re.search(r"function submit\(\)[\s\S]*?acting\.mutate\(", panel)
    assert panel.count("onClick={submit}") == 1


def test_s2_only_the_operations_screen_calls_a_write_operation() -> None:
    callers = {
        p.relative_to(SRC).as_posix()
        for p in app_files()
        if any(re.search(rf"\.{m}\(", strip_comments(p.read_text(encoding="utf-8"))) for m in WRITE_METHODS)
    }
    assert callers == {"views/Operations.tsx"}, callers
    # ... and there, only inside the callbacks an ActionPanel runs after its confirmation (`execute`)
    operations = source("views/Operations.tsx")
    for method in WRITE_METHODS:
        for hit in re.finditer(rf"api\.{method}\(", operations):
            head = operations[: hit.start()]
            assert head.rfind("execute=") > head.rfind("<ActionPanel"), (
                f"{method} is called outside an ActionPanel callback"
            )
    # the typed client reaches POST only through `operate` (the CSRF header; one retry after csrf_invalid)
    client = source("api/client.ts")
    assert len(re.findall(r'send\("post"', client)) == 2  # the send and its one retry, both inside `operate`
    assert 'send("delete"' not in client
    operate = client[client.index("async function operate") : client.index("async function loadCsrf")]
    assert len(re.findall(r'send\("post"', operate)) == 2


# ----------------------------------------------------------------------------- the checks are not vacuous


def _copy_console(dest: Path) -> Path:
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


# a wall that waits for the identity check (the old pre-M9 shape, without a login but still a wall)
WALL = (
    "  const who = me.data;\n",
    '  if (me.data === undefined) return <p role="status">Checking…</p>;\n  const who = me.data;\n',
)
# operations that stay open for a console with no actor
STAY_OPEN = (
    "        : <DisabledReason me={profile} />;",
    "        : undefined;",
)


@pytest.mark.parametrize(
    ("rel", "old_new", "must_fail"),
    [
        (
            "App.tsx",
            WALL,
            "a failure to read who operations run as is the failure, not a wall and not 'open'",
        ),
        (
            "views/Operations.tsx",
            STAY_OPEN,
            "with nobody resolved every panel is shown, disabled, with the reason",
        ),
    ],
    ids=["a-wall-that-waits-for-the-identity-check", "operations-open-without-an-actor"],
)
def test_the_vitest_checks_fail_on_a_source_broken_in_that_way(
    tmp_path: Path, rel: str, old_new: tuple[str, str], must_fail: str
) -> None:
    require_toolchain()
    copy = _copy_console(tmp_path / "console")
    path = copy / "src" / rel
    text = path.read_text(encoding="utf-8")
    old, new = old_new
    assert old in text, f"the mutation point is gone from {rel}: update this test with the source"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    report = run_vitest(copy, tmp_path / "report.json", ["src/openRead.test.tsx"])
    failed = [t["name"] for t in report["tests"] if t["status"] == "failed"]
    assert report["exit_code"] != 0
    assert any(must_fail in name for name in failed), (must_fail, failed[:6])


def test_follow_ups_are_checked_by_running_tests(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "App.test.tsx", "a failed refresh after an answer keeps what was known")
    passed(vitest, "App.test.tsx", "follows the registry: when the console later refuses (subject_changed)")
    passed(vitest, "client.test.ts", "(it would show controls the console refuses)", at_least=8)
    passed(
        vitest, "client.test.ts", "fetches the value again after csrf_invalid and sends the write once more"
    )
    passed(vitest, "client.test.ts", "retries a csrf_invalid once, not forever: the second refusal is shown")
