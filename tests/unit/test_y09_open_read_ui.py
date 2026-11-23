"""Y09-S1 / Y09-S2: the console frontend opens without a login (ADR-0072); an operation needs a sign-in.

S1 (every screen without a token): the Vitest tests of `console/src/openRead.test.tsx` are run here and
asserted BY NAME to have passed: every navigation entry (models, release, inference, monitoring, ledger,
pipelines, search, development, async jobs, ...) renders for the anonymous viewer (`GET /api/me`:
authenticated false, role null) with a read-only notice and no login wall and sends only GET; a console
answering 401 (started with `--require-login`) and a failing session check keep their own, explicit views.
S2 (operations, token): the same run shows every operation panel locked with the reason while anonymous, the
sign-in as a panel the person opens, the token sent once and kept nowhere, and the same operation working as
before after sign-in. Static checks back it: every `ActionPanel` of the Operations screen is given the lock,
no other source file calls a write operation, and the browser never stores the token. The Vitest run is also
repeated on a COPY whose source is broken in the two ways that matter (a login wall for the anonymous
viewer; operations that stay open for them): the same tests must then FAIL, so the checks cannot pass
vacuously.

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
# the screens of the console (nav.ts): all of them must be shown without a token
SCREENS = (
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
)
WRITE_METHODS = (
    "stopKillSwitch",
    "resumeKillSwitch",
    "cancelJob",
    "cancelWorkflow",
    "previewPermit",
    "issuePermit",
    "revokePermit",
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
    "src/session.test.tsx",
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


def test_s1_every_screen_renders_for_the_anonymous_viewer_without_a_wall(
    vitest: list[dict[str, str]],
) -> None:
    hits = passed(
        vitest,
        "openRead.test.tsx",
        "renders for the anonymous viewer: no login wall, read-only notice, GET only",
        at_least=len(SCREENS),
    )
    names = " | ".join(t["name"] for t in hits)
    for screen in SCREENS:
        assert f"{screen} (" in names, f"no anonymous-render test for the screen {screen!r}"
    nav = (SRC / "nav.ts").read_text(encoding="utf-8")
    assert set(re.findall(r'label: "([^"]+)"', nav)) == set(SCREENS), (
        "nav.ts and this test disagree on the screens"
    )


def test_s1_the_session_check_decides_between_the_wall_and_the_layout_as_specified(
    vitest: list[dict[str, str]],
) -> None:
    for title in (
        "shows the viewer as anonymous and read-only on the overview (a null role is handled)",
        "makes no write call and offers no sign-in form until Sign in is pressed",
        "a console started with --require-login (reads answer 401) still asks for the sign-in",
        "a failure of the session check is the failure, not a wall and not 'anonymous'",
    ):
        passed(vitest, "openRead.test.tsx", title)
    # the existing flows of a console that answers 401 are kept (and say so in their names)
    passed(vitest, "App.test.tsx", "login flow (--require-login", at_least=1)
    passed(vitest, "session.test.tsx", "one actor's answers are never shown to the next", at_least=1)


def test_s1_the_login_view_is_reached_only_by_a_401_of_the_session_check() -> None:
    app = source("App.tsx")
    wall = list(re.finditer(r"<LoginView\b", app))
    assert len(wall) == 1, "the full-page login is rendered in exactly one place"
    gate = app.index('me.error.kind === "unauthenticated"')
    layout = app.index("<Layout me={me.data} />")
    # order: the 401 branch (error), then the layout for every answer the check gave, signed in or anonymous
    assert gate < wall[0].start() < layout
    assert "if (me.isError) {" in app[:gate]
    # nothing but the 401 decides it: the layout is not conditional on `authenticated`
    assert not re.search(r"\bauthenticated\b\s*\?", app[layout - 200 : layout + 60])
    assert not re.search(r"me\.data\.authenticated|me\.data\?\.authenticated", app)


def test_s1_the_generated_client_knows_the_anonymous_viewer() -> None:
    doc = json.loads((CONSOLE / "openapi.json").read_text(encoding="utf-8"))
    me = doc["components"]["schemas"]["MeResponse"]
    assert "authenticated" in me["required"]
    assert me["properties"]["authenticated"]["type"] == "boolean"
    role = me["properties"]["role"]
    assert {"type": "null"} in role["anyOf"], "role must be nullable (the anonymous viewer has none)"
    types = (GENERATED / "schema.d.ts").read_text(encoding="utf-8")
    block = types[types.index("MeResponse: {") :]
    block = block[: block.index("};")]
    assert "authenticated: boolean;" in block
    assert re.search(r"role: components\[\"schemas\"\]\[\"Role\"\] \| null;", block), block
    # the client guard accepts exactly the two shapes: an anonymous viewer has no role and is read-only
    client = source("api/client.ts")
    assert 'value.role === null || typeof value.role === "string"' in client
    assert 'typeof value.authenticated === "boolean"' in client
    assert "value.role === null && value.read_only" in client
    # a login that answers "anonymous" is not a sign-in
    assert "!payload.authenticated" in client


# ----------------------------------------------------------------------------- S2


def test_s2_every_operation_is_locked_for_the_anonymous_viewer_and_open_after_sign_in(
    vitest: list[dict[str, str]],
) -> None:
    for title in (
        "every operation panel is shown, disabled, with the reason; clicking sends nothing",
        "locked fields cannot be filled in and the confirmation cannot be reached",
        "after signing in the same panels are enabled and an operation works as before",
        "when the session ends while a confirmation is open, the panel is locked again and nothing is sent",
        "an agent is signed in and read-only: no anonymous notice, its own note, no operation (unchanged)",
    ):
        passed(vitest, "openRead.test.tsx", title)
    passed(vitest, "ActionPanel.test.tsx", "ActionPanel: locked (no session, ADR-0072)", at_least=2)
    # the operation flows of Y06 (stop, cancel, permit, review; CSRF; token again) still pass unchanged
    for title in (
        "Operations: stop",
        "Operations: cancel",
        "Operations: permits",
        "Operations: review queue",
    ):
        passed(vitest, "Operations.test.tsx", title)


def test_s2_the_token_is_sent_once_and_kept_nowhere(vitest: list[dict[str, str]]) -> None:
    passed(
        vitest,
        "openRead.test.tsx",
        "the token is kept nowhere: no storage, no cookie, no URL, no page text, no query cache",
    )
    passed(
        vitest, "openRead.test.tsx", "the token goes out once, is cleared, and the layout becomes the actor's"
    )
    passed(
        vitest,
        "openRead.test.tsx",
        "a wrong token is shown as a fixed sentence and the status, never the console's reasons",
    )
    passed(
        vitest, "openRead.test.tsx", "the token is not in the mutation cache after a refused sign-in either"
    )
    passed(vitest, "openRead.test.tsx", "says a fixed thing for it, not the console's words", at_least=3)
    # statically: the token lives only in the sign-in form's and the confirmation's password fields
    for path in app_files():
        text = strip_comments(path.read_text(encoding="utf-8"))
        assert not re.search(r"\b(?:localStorage|sessionStorage|indexedDB)\b|document\s*\.\s*cookie", text), (
            path
        )
        assert not re.search(r"\?[^\"'`]*token=|[?&]token\b", text), f"{path}: a token in a URL"
    login = source("views/LoginView.tsx")
    assert 'type="password"' in login and 'setToken("")' in login
    assert "dropReadQueries(queryClient)" in login  # nothing read before is shown for the new session
    # the token reaches the call through a ref, never as a mutation variable (the mutation cache keeps those)
    assert "login.mutate();" in login and "tokenRef.current = value;" in login
    assert not re.search(r"login\.mutate\(\s*\w", login) and not re.search(r"mutationFn:\s*\(\s*\w", login)
    # a failed sign-in shows fixed text and the status, not what the server sent
    assert "ErrorNotice" not in login and "error.reasons" not in login and "error.code" not in login


def test_s2_the_operations_screen_gives_the_lock_to_every_action_panel() -> None:
    operations = source("views/Operations.tsx")
    panels = re.findall(r"<ActionPanel\b", operations)
    locks = re.findall(r"lockedReason=\{lockedReason\}", operations)
    assert len(panels) >= 7 and len(locks) == len(panels), (len(panels), len(locks))
    # the lock is set exactly when nobody is signed in; an agent still gets no panel at all
    assert re.search(r"const anonymous = profile\?\.authenticated === false;", operations)
    assert re.search(r"const lockedReason = anonymous \?", operations)
    assert "profile?.read_only === true && !anonymous" in operations
    assert "(anonymous || !profile.read_only)" in operations
    panel = source("components/ActionPanel.tsx")
    # every way forward checks the lock: typing, reading a packet, the confirmation and the send
    assert panel.count("if (locked) return;") >= 3
    assert 'if (locked || requestId === null || token === "" || acting.isPending) return;' in panel
    assert "disabled={locked}" in panel and "locked || !valid || preparing.isPending" in panel
    assert "const canConfirm = !locked &&" in panel


def test_s2_only_the_operations_screen_calls_a_write_operation() -> None:
    callers = {
        p.relative_to(SRC).as_posix()
        for p in app_files()
        if any(re.search(rf"\.{m}\(", strip_comments(p.read_text(encoding="utf-8"))) for m in WRITE_METHODS)
    }
    assert callers == {"views/Operations.tsx"}, callers
    # ... and there, only inside the callbacks an ActionPanel runs after its confirmation (`execute`, `run`)
    operations = source("views/Operations.tsx")
    for method in WRITE_METHODS:
        for hit in re.finditer(rf"api\.{method}\(", operations):
            head = operations[: hit.start()]
            last = max(head.rfind("execute="), head.rfind("run:"))
            assert last > head.rfind("<ActionPanel"), f"{method} is called outside an ActionPanel callback"
    # the typed client reaches POST/DELETE only through `operate`, `login` and `logout`
    client = source("api/client.ts")
    assert len(re.findall(r'send\("post"', client)) == 2  # operate (CSRF) and the login
    assert len(re.findall(r'send\("delete"', client)) == 1  # logout


def test_s2_the_sign_in_is_a_panel_the_person_opens_not_a_page() -> None:
    app = source("App.tsx")
    assert 'role="dialog"' in app and 'aria-label="Sign in"' in app
    assert "anonymous && signingIn" in app
    assert 'data-testid="anonymous-notice"' in app
    assert "Read-only" in app and "without signing in" in app
    # the form is shared with the wall of a console that needs a login for reads
    assert "export function LoginForm" in source("views/LoginView.tsx")


# ----------------------------------------------------------------------------- the checks are not vacuous


def _copy_console(dest: Path) -> Path:
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


WALL = (
    "  return <Layout me={me.data} />;",
    "  return me.data.authenticated ? <Layout me={me.data} /> : <LoginView />;",
)
STAY_OPEN = (
    "const lockedReason = anonymous ?",
    "const lockedReason = false ?",
)


@pytest.mark.parametrize(
    ("rel", "old_new", "must_fail"),
    [
        ("App.tsx", WALL, "renders for the anonymous viewer"),
        ("views/Operations.tsx", STAY_OPEN, "every operation panel is shown, disabled, with the reason"),
    ],
    ids=["a-login-wall-for-the-anonymous-viewer", "operations-open-without-a-session"],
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
    for title in (
        "a panel locked in its confirmation step comes back as a fresh edit step after the next sign-in",
        "a failed refresh of the session state keeps the layout and the half-typed panel",
        "the first check failing (nothing known yet) is still the full-page failure",
        "opening the sign-in panel moves focus to the token field; closing it returns focus to Sign in",
        "every disabled control of a locked panel is tied to the reason (aria-describedby)",
    ):
        passed(vitest, "openRead.test.tsx", title)
    passed(vitest, "client.test.ts", "is refused when the console answers with the anonymous viewer")
    passed(vitest, "client.test.ts", "is not reused after sign out: the next write asks for a new one")
    passed(vitest, "client.test.ts", "is not reused after a sign-in as another session")
