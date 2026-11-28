"""Y22 (M9, ADR-0073 decision 9): the frontend of the console without a login.

S1 (no login anywhere): there is no sign-in screen, button, panel, token field, session state or
stored credential in the frontend. Checked three ways: the sources (no `LoginView`, no
`LoginRequest`, no password field, no storage or cookie API, no login word in any non-comment source
or in the stylesheet), the generated client (no login route, no `authenticated`), and the Vitest
tests asserted BY NAME to have passed. S2 (operations): when `GET /api/me` says the console can
operate, stop, resume, cancel a job, cancel a workflow and the review decision are enabled; the bar
that says so is on every page and cannot be closed; no operation is sent without the confirmation
step; when nobody was resolved the controls are disabled with the console's reason and remedies. The
Vitest run is repeated on COPIES of the source broken in the ways that matter (a token field, a send
without the confirmation, a closable bar): the same tests must then FAIL. S3 (permit): the permit
controls and client calls are gone, the permit list is still read, the screen says where a permit is
issued and revoked (the CLI, :8200), and no word in the UI reads the open operations as safe.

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

# the words of a login: none of them may be in what the person reads or in what the code does
LOGIN_WORDS = re.compile(
    r"sign[ -]?in|sign[ -]?out|log[ -]?in|log[ -]?out|\blogin\b|\blogout\b|password|actor token"
    r"|\bsession\b|authenticated|\bcredential\b|\bLoginView\b|\bLoginForm\b|\bLoginRequest\b|anonymous",
    re.IGNORECASE,
)
# words that would let the open operations be read as safe, protected or approved by someone
SAFE_WORDS = re.compile(
    r"\b(safe|safely|safer|secure|secured|securely|protected|trusted|guarded|authori[sz]ed)\b", re.IGNORECASE
)
OPERATIONS_BAR = "Operations are open: they run as"
Y22_FILES = [
    "src/App.test.tsx",
    "src/openRead.test.tsx",
    "src/components/ActionPanel.test.tsx",
    "src/components/ErrorPanel.test.tsx",
    "src/views/Operations.test.tsx",
    "src/components/ViewBoundary.test.tsx",
    "src/api/client.test.ts",
    "src/api/clientOperations.test.ts",
]


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y22 tests need the frontend toolchain, not a skip: "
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


def en_catalog(area: str) -> str:
    """The English catalog file of an area (ADR-0074): the console's words moved there from the sources."""
    return (SRC / "i18n" / "messages" / "en" / f"{area}.ts").read_text(encoding="utf-8")


def run_vitest(cwd: Path, out: Path, files: list[str]) -> dict[str, Any]:
    env = offline_env(os.environ, sys.executable)
    env.pop("Y04_LIVE_FIXTURES", None)
    env.pop("Y22_LIVE_FIXTURES", None)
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
    """The Y22 Vitest files, run once per pytest session (the console's tests use real timers: see Y04)."""
    require_toolchain()
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    cache = shared / "y22-vitest-result.json"
    with FileLock(str(shared / "y22-vitest.lock"), timeout=1500):
        if not cache.is_file():
            report = run_vitest(CONSOLE, tmp_path_factory.mktemp("y22-vitest") / "report.json", Y22_FILES)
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


# ----------------------------------------------------------------------------- S1: no login anywhere


def test_s1_no_login_file_component_or_word_is_left_in_the_frontend() -> None:
    assert not (SRC / "views" / "LoginView.tsx").exists()
    assert not (SRC / "session.test.tsx").exists()
    assert not (CONSOLE / "e2e" / "require-login.spec.ts").exists()
    seen: list[str] = []
    for path in app_files():
        text = strip_comments(path.read_text(encoding="utf-8"))
        for hit in LOGIN_WORDS.finditer(text):
            line = text.count("\n", 0, hit.start()) + 1
            seen.append(f"{path.relative_to(SRC)}:{line}: {hit.group(0)}")
    assert seen == [], "a login word is in a source that is not a comment:\n" + "\n".join(seen)
    css = strip_comments((SRC / "styles.css").read_text(encoding="utf-8"))
    assert not re.search(r"\.login\b|sign-in|signin", css), "the stylesheet still styles a login"
    index = (CONSOLE / "index.html").read_text(encoding="utf-8")
    assert not LOGIN_WORDS.search(index)


def test_s1_the_client_has_no_login_route_no_credential_and_no_authenticated_flag() -> None:
    client = source("api/client.ts")
    for gone in ("login", "logout", "LoginRequest", "/api/session", "expires_in_s", "authenticated"):
        assert gone not in client, gone
    assert re.search(r'type Method = "get" \| "post";', client), "a DELETE route is back"
    types = (GENERATED / "schema.d.ts").read_text(encoding="utf-8")
    assert "LoginRequest" not in types and '"/api/session"' not in types
    doc = json.loads((CONSOLE / "openapi.json").read_text(encoding="utf-8"))
    assert "/api/session" not in doc["paths"] and "LoginRequest" not in doc["components"]["schemas"]
    # no body of any operation can carry a credential
    operations = source("api/operations.ts")
    assert "token" not in operations.lower().replace("token-shaped", "")
    errors = source("api/errors.ts")
    assert "unauthenticated" not in errors
    assert "unauthenticated" not in source("queryClient.ts") and "dropReadQueries" not in source(
        "queryClient.ts"
    )


def test_s1_nothing_is_kept_in_the_browser_and_there_is_no_password_field() -> None:
    for path in app_files():
        text = strip_comments(path.read_text(encoding="utf-8"))
        rel = path.relative_to(SRC)
        ban = STORAGE_BAN_IN_EXCEPTION if rel.as_posix() == STORAGE_EXCEPTION else STORAGE_BAN
        assert not re.search(ban, text), rel
        assert 'type="password"' not in text and 'type: "password"' not in text, rel
        assert not re.search(r"autoComplete=\"(?:current|new)-password\"", text), rel
        assert not re.search(r"\?[^\"'`]*token=|[?&]token\b", text), f"{rel}: a token in a URL"
    # the only form of the old console was the login's: there is no `<form>` left
    assert not [
        p for p in app_files() if re.search(r"<form\b", strip_comments(p.read_text(encoding="utf-8")))
    ]


def test_s1_vitest_shows_no_login_and_no_stored_token(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "App.test.tsx", "shows the first screen at once: no sign-in view, no token field")
    passed(vitest, "openRead.test.tsx", "keeps nothing of the operations in the browser's storage or cookies")
    passed(vitest, "client.test.ts", "offers no sign-in, no sign-out and no permit operation")
    passed(vitest, "client.test.ts", "sends nothing to a session route, ever")
    passed(vitest, "clientOperations.test.ts", "keeps nothing in the browser's storage")
    passed(vitest, "ErrorPanel.test.tsx", "never offers a sign-in: there is no login")
    passed(
        vitest,
        "ActionPanel.test.tsx",
        "shows the impact, who it runs as and the audit note; there is no token field",
    )


# ----------------------------------------------------------------------------- S2: the operations


def test_s2_the_controls_are_enabled_when_the_console_can_operate(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "Operations.test.tsx", "enables every operation when the console can operate")
    passed(vitest, "Operations.test.tsx", "is a screen of the console with a panel for every operation")
    for title in (
        "Operations: stop",
        "Operations: resume",
        "Operations: cancel",
        "Operations: review queue",
    ):
        passed(vitest, "Operations.test.tsx", title)
    for title in (
        "confirms, posts once with the CSRF header and no token",
        "posts to the resume route with the reason",
        "cancels a job by id",
        "names a workflow that Temporal cannot be asked about",
        "holds an item with a hold reason",
    ):
        passed(vitest, "Operations.test.tsx", title)


def test_s2_the_warning_bar_is_on_every_page_and_cannot_be_closed(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "App.test.tsx", "says, on every page, who operations run as")
    passed(vitest, "App.test.tsx", "is on the page", at_least=12)  # one per navigation entry
    passed(vitest, "App.test.tsx", "cannot be dismissed: it has no button and no control of any kind")
    passed(vitest, "App.test.tsx", "says when the console chose the actor itself and how to pin it with --as")
    bar = source("components/OperationsBar.tsx")
    assert '"components.ops.open"' in bar
    assert OPERATIONS_BAR in en_catalog(
        "components"
    ) and "Anyone who can reach this port can operate." in en_catalog("components")
    assert "auto_selected" in bar and "--as" in bar
    assert not re.search(r"<button\b[^>]*>\s*(?:Dismiss|Close|OK|Got it)", bar, re.IGNORECASE)
    assert "onClose" not in bar and "dismiss" not in bar.lower() and "useState" not in bar
    app = source("App.tsx")
    assert len(re.findall(r"<OperationsBar\b", app)) == 1 and app.index("<OperationsBar") < app.index(
        "<Routes>"
    )


def test_s2_nothing_is_sent_without_the_confirmation_step(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "ActionPanel.test.tsx", "has no way to act before the confirmation step")
    passed(
        vitest, "ActionPanel.test.tsx", "sends nothing before the confirmation, and an invalid field cannot"
    )
    passed(vitest, "Operations.test.tsx", "is not sent without the confirmation")
    passed(vitest, "Operations.test.tsx", "states what will happen and who it runs as before it is sent")
    passed(vitest, "Operations.test.tsx", "a double press sends one call while it is in flight")
    passed(
        vitest,
        "Operations.test.tsx",
        "a wrong CSRF value is fetched again once and the same request is sent again",
    )
    panel = source("components/ActionPanel.tsx")
    # one send, in `submit`, reached only from the confirm button of the confirmation step
    assert panel.count("acting.mutate(") == 1 and panel.count("onClick={submit}") == 1
    assert re.search(r"function submit\(\)[\s\S]*?acting\.mutate\(", panel)
    assert (
        'shownPhase === "edit"' in panel
        and '"components.action.review"' in panel
        and "Review and confirm" in en_catalog("components")
    )
    # every operation of the Operations screen goes through an ActionPanel, so through that step
    operations = source("views/Operations.tsx")
    assert len(re.findall(r"<ActionPanel\b", operations)) == 5
    for method in ("stopKillSwitch", "resumeKillSwitch", "cancelJob", "cancelWorkflow", "decideReview"):
        for hit in re.finditer(rf"api\.{method}\(", operations):
            head = operations[: hit.start()]
            assert head.rfind("execute=") > head.rfind("<ActionPanel"), method
    # a reason is asked for by the operations whose request has one
    assert operations.count("REASON") >= 5


def test_s2_the_outcome_of_the_last_operation_outlives_its_panel(vitest: list[dict[str, str]]) -> None:
    group = "Operations: the outcome of the last operation outlives its panel"
    passed(vitest, "Operations.test.tsx", group, at_least=6)
    passed(
        vitest, "Operations.test.tsx", "a successful Stop leaves its result on screen after the screen offers"
    )
    passed(vitest, "Operations.test.tsx", "a Stop that timed out but was applied shows the failure")
    passed(
        vitest,
        "Operations.test.tsx",
        "stays until the person dismisses it, and the next operation replaces it",
    )
    operations = source("views/Operations.tsx")
    assert operations.count("onOutcome={setLast}") == 5 and "<LastOperation" in operations
    panel = source("components/ActionPanel.tsx")
    # told before the read that can replace the panel, on success and on failure
    assert panel.count("onOutcome?.(") == 2
    assert panel.index("onOutcome?.({ title, result });") < panel.index("invalidateQueries")
    last = source("components/LastOperation.tsx")
    assert (
        "data-may-have-applied" in last
        and '"components.last.dismiss"' in last
        and "Dismiss" in en_catalog("components")
    )


def test_s2_the_confirm_button_is_armed_a_moment_after_the_step_opens(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "ActionPanel.test.tsx", "a click right after the step opens does not send")
    passed(vitest, "ActionPanel.test.tsx", "going Back and opening the step again disarms it again")
    passed(vitest, "ActionPanel.test.tsx", "keyboard focus moves into the confirmation when it opens")
    panel = source("components/ActionPanel.tsx")
    delay = re.search(r"CONFIRM_DELAY_MS\s*=\s*(\d[\d_]*)", panel)
    assert delay is not None and int(delay.group(1).replace("_", "")) >= 500
    # not only a swallowed click: the button is disabled and says so; and `submit` refuses on its own
    assert (
        "disabled={acting.isPending || !ready}" in panel
        and '"components.action.confirm_wait"' in panel
        and "Confirm (ready in a moment)" in en_catalog("components")
    )
    assert "if (locked || !ready ||" in panel
    assert "confirmStep.current?.focus()" in panel and "reviewButton.current?.focus()" in panel


def test_s2_the_bar_is_sticky_with_the_kill_switch_banner_and_stronger_than_a_notice() -> None:
    css = strip_comments((SRC / "styles.css").read_text(encoding="utf-8"))

    def rule(selector: str) -> dict[str, str]:
        found = re.search(r"(?m)^" + re.escape(selector) + r"\s*\{([^}]*)\}", css)
        assert found is not None, selector
        return {
            k.strip(): v.strip() for k, v in (d.split(":", 1) for d in found.group(1).split(";") if ":" in d)
        }

    sticky = rule(".sticky-status")
    assert sticky["position"] == "sticky" and sticky["top"] == "0" and int(sticky["z-index"]) >= 10
    bar = rule(".operations-bar")
    assert bar["background-color"] == "var(--bg-alert)" and bar["color"] == "var(--text)"
    assert "3px" in bar["border-bottom"] and bar["margin"] == "0"
    assert "display" not in bar and "visibility" not in bar and "position" not in bar  # it is in the flow
    assert rule(".operations-bar strong")["font-weight"] == "800"
    app = source("App.tsx")
    box = app[app.index('<div className="sticky-status">') :]
    box = box[: box.index("</div>")]
    assert "<OperationsBar me={me} />" in box and "<KillSwitchBanner />" in box
    assert "position" not in strip_comments(
        (SRC / "components" / "KillSwitchBanner.tsx").read_text(encoding="utf-8")
    )


def test_s2_a_view_that_throws_leaves_the_bar_in_place(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "ViewBoundary.test.tsx", "says only the view failed, keeps what is around it", at_least=1)
    passed(vitest, "ViewBoundary.test.tsx", "is cleared by moving to another view")
    app = source("App.tsx")
    assert app.index("<OperationsBar") < app.index("<ViewBoundary") < app.index("<Routes>")
    assert "<ViewBoundary key={location.pathname}>" in app and "</ViewBoundary>" in app
    # the boundary is around the routes only: the bar is not inside it
    inside = app[app.index("<ViewBoundary") : app.index("</ViewBoundary>")]
    assert "OperationsBar" not in inside and "KillSwitchBanner" not in inside


def test_s2_the_controls_are_disabled_with_the_reason_and_remedies_when_nobody_was_resolved(
    vitest: list[dict[str, str]],
) -> None:
    passed(vitest, "Operations.test.tsx", "shows every control disabled with the console's reason")
    passed(vitest, "Operations.test.tsx", "says why for", at_least=4)
    passed(vitest, "Operations.test.tsx", "is locked while who operations run as is not yet known")
    passed(vitest, "App.test.tsx", "when nobody was resolved it says read-only, the reason and the commands")
    passed(vitest, "App.test.tsx", "says the reason", at_least=5)
    bar = source("components/OperationsBar.tsx")
    for code in (
        "no_actor_registered",
        "no_human_actor",
        "several_human_actors",
        "subject_changed",
        "registry_unavailable",
    ):
        assert code in bar, f"the reason {code} has no words"
    assert "remedies" in bar.lower()


def test_s2_the_closed_set_of_reasons_is_the_backends() -> None:
    types = (GENERATED / "schema.d.ts").read_text(encoding="utf-8")
    block = types[types.index("MeResponse: {") :]
    declared = set(re.findall(r'"([a-z_]+)"', block[: block.index("};")].split("reason:")[1].split(";")[0]))
    bar = source("components/OperationsBar.tsx")
    client = source("api/client.ts")
    assert declared and all(code in bar and code in client for code in declared), declared


# ----------------------------------------------------------------------------- S3: the permit


def test_s3_there_is_no_permit_control_and_the_screen_says_where_a_permit_is_issued(
    vitest: list[dict[str, str]],
) -> None:
    passed(
        vitest, "Operations.test.tsx", "has no control to issue, preview or revoke a permit, and says where"
    )
    passed(vitest, "Operations.test.tsx", "still lists the permits")
    passed(vitest, "clientOperations.test.ts", "has no route for a permit")
    operations = source("views/Operations.tsx")
    assert "usePermits" in operations and "PagedRowsPanel" in operations  # the read stays
    words = operations + en_catalog(
        "views/Operations"
    )  # the sentence moved to the English catalog (ADR-0074)
    assert "factory permit" in words and ":8200" in words and "view-only" in words
    for gone in (
        "Issue a permit",
        "Revoke a permit",
        "Issue the permit",
        "Revoke the permit",
        "Read the review packet",
    ):
        assert gone not in operations, gone
    for rel in ("api/client.ts", "api/operations.ts"):
        text = source(rel)
        assert not re.search(
            r"previewPermit|issuePermit|revokePermit|PermitPreview|permit_(issue|revoke|preview)", text
        ), rel
        assert "operations/permits" not in text, rel
    panel = source("components/ActionPanel.tsx")
    assert (
        "prepare" not in panel.lower() and "Prepare" not in panel
    )  # the permit's read-before-confirm step went too


def test_s3_no_word_of_the_ui_reads_the_open_operations_as_safe(vitest: list[dict[str, str]]) -> None:
    passed(vitest, "App.test.tsx", "never calls the open operations safe or secured")
    passed(
        vitest,
        "Operations.test.tsx",
        "says in the screen's own words that operations are open, never that they",
    )
    seen: list[str] = []
    for path in app_files():
        text = strip_comments(path.read_text(encoding="utf-8"))
        for hit in SAFE_WORDS.finditer(text):
            seen.append(f"{path.relative_to(SRC)}:{text.count(chr(10), 0, hit.start()) + 1}: {hit.group(0)}")
    assert seen == [], "a word that could read the open operations as safe:\n" + "\n".join(seen)
    # what the console's own words say instead
    for area, needle in (
        ("components", "Anyone who can reach this port can operate."),
        ("views/Operations", "Operations are open: anyone who can reach this port can run them."),
        ("views/Overview", "anyone who can reach this port can operate"),
    ):
        assert needle in en_catalog(area), (area, needle)


# ----------------------------------------------------------------------------- the checks are not vacuous


def _copy_console(dest: Path) -> Path:
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


TOKEN_FIELD = (
    '<p className="hint" data-runs-as="true">',
    '<input type="password" aria-label="Your actor token" /><p className="hint" data-runs-as="true">',
)
SEND_WITHOUT_CONFIRMATION = (
    "onClick={goConfirm}",
    "onClick={() => { acting.mutate({ v: values, rid: newRequestId(tag) }); }}",
)
CLOSABLE_BAR = (
    "        {refresh}\n      </>,\n    );\n  }\n  return status(",
    '        {refresh}\n        <button type="button">Dismiss</button>\n'
    "      </>,\n    );\n  }\n  return status(",
)
ARMED_AT_ONCE = (
    '    setReady(false);\n    setPhase("confirm");',
    '    setReady(true);\n    setPhase("confirm");',
)
OUTCOME_NOT_KEPT = (
    "      onOutcome?.({ title, result });\n",
    "",
)
PERMIT_BUTTON = (
    '        <PagedRowsPanel\n          id="ops-permit-list"',
    '        <button type="button">Issue a permit</button>\n'
    '        <PagedRowsPanel\n          id="ops-permit-list"',
)


@pytest.mark.parametrize(
    ("rel", "old_new", "test_file", "must_fail"),
    [
        (
            "components/ActionPanel.tsx",
            TOKEN_FIELD,
            "src/components/ActionPanel.test.tsx",
            "there is no token field",
        ),
        (
            "components/ActionPanel.tsx",
            SEND_WITHOUT_CONFIRMATION,
            "src/components/ActionPanel.test.tsx",
            "sends nothing before the confirmation",
        ),
        (
            "components/OperationsBar.tsx",
            CLOSABLE_BAR,
            "src/App.test.tsx",
            "cannot be dismissed",
        ),
        (
            "components/ActionPanel.tsx",
            ARMED_AT_ONCE,
            "src/components/ActionPanel.test.tsx",
            "a click right after the step opens does not send",
        ),
        (
            "components/ActionPanel.tsx",
            OUTCOME_NOT_KEPT,
            "src/views/Operations.test.tsx",
            "a successful Stop leaves its result on screen",
        ),
        (
            "views/Operations.tsx",
            PERMIT_BUTTON,
            "src/views/Operations.test.tsx",
            "has no control to issue, preview or revoke a permit",
        ),
    ],
    ids=[
        "a-token-field",
        "a-send-without-the-confirmation",
        "a-closable-bar",
        "a-confirm-button-armed-at-once",
        "an-outcome-that-is-not-kept",
        "a-permit-control",
    ],
)
def test_the_vitest_checks_fail_on_a_source_broken_in_that_way(
    tmp_path: Path, rel: str, old_new: tuple[str, str], test_file: str, must_fail: str
) -> None:
    require_toolchain()
    copy = _copy_console(tmp_path / "console")
    path = copy / "src" / rel
    text = path.read_text(encoding="utf-8")
    old, new = old_new
    assert old in text, f"the mutation point is gone from {rel}: update this test with the source"
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    report = run_vitest(copy, tmp_path / "report.json", [test_file])
    failed = [t["name"] for t in report["tests"] if t["status"] == "failed"]
    assert report["exit_code"] != 0
    assert any(must_fail in name for name in failed), (must_fail, failed[:6])


def test_the_static_checks_fail_on_a_source_with_a_login_word(tmp_path: Path) -> None:
    """The scan of the sources is not vacuous: the same regex finds a login word in a string."""
    probe = 'const label = "Sign in to operate"; const other = "Operations are secured";'
    assert LOGIN_WORDS.search(strip_comments(probe)) and SAFE_WORDS.search(strip_comments(probe))
    assert not LOGIN_WORDS.search(strip_comments("// Sign in\n/* login */ const a = 1;"))
    assert not LOGIN_WORDS.search(strip_comments(source("components/OperationsBar.tsx")))
    assert tmp_path.exists()
