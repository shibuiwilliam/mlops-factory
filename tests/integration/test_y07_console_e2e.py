"""Y07-S1: the console's main flow in a REAL browser (Playwright, chromium) against a real console process.

The stack is the one `factory console-e2e` builds (`console.e2echeck`): a fixture project (the G03 anomaly
template copied, with a released candidate, permits one of them revoked, prediction records, jobs, a budget,
a pipeline workflow, a parameter search, canary strings and hostile strings where raw data could live), the
frontend built fresh from `console/`, and `factory console serve` as a separate process on a free loopback
port serving that bundle. Chromium drives the specs of `console/e2e/`:

* `flow`: the console opens with no sign-in (ADR-0073: there is none) and says in a bar that its operations
  are open and who they run as; a body field or an Authorization header carrying a token is no way in (the
  closed request model answers 422 and nothing changes); overview, models, release, pipelines (a cache hit is
  not a training), stop and resume of the kill switch, each after a confirmation step, with a hostile reason
  that must stay text;
* `agent`: a console that resolved nobody (started with no `--as`: read-only) is offered no operation and
  the server refuses its writes; a token is not a credential on either console.

Every screen of both consoles is the subject of Y10 (`test_y10_console_open_read.py`) and of Y23
(`test_y23_console_m9_e2e.py` for what M9 added).

What a real browser adds over the jsdom tests of the views (Y04, Y05): the cookie flags as the browser keeps
them, the response headers it receives, the CSP it enforces, real `fetch` and navigation, focus and layout
of
a built bundle. What this does NOT show: other engines (Firefox, WebKit), another operating system, or any
inference or Temporal process (there is none here).

The tests need Node, `console/node_modules` with `@playwright/test` and the chromium Playwright pins in its
browser cache (a human fetched it once, with the network). Without them they FAIL with the reason
(never skip).
`Y07_CONSOLE_DIR` points them at another copy of `console/` (a pre-release check of a patched lockfile); it
is
honoured only for the repository's `console/` or a directory under a temp root, and the directory
used is printed
and recorded (`console_dir_from_env`).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import socket
import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from mlops_factory.approval.audit import AuditTrail
from mlops_factory.console import actions as act
from mlops_factory.console import e2echeck as e2e
from mlops_factory.control.db import connect

ROOT = Path(__file__).resolve().parents[2]
CONSOLE, CONSOLE_NOTE = e2e.console_dir_from_env(os.environ)
print(CONSOLE_NOTE, file=sys.stderr)  # (shown with `-s`, and in the captured output of a failure)
# Under `--dist loadgroup` this mark keeps the module on one worker. Under the default distribution (`-n
# 4`) its tests are spread over workers and each worker builds its OWN stack (about 17 s of setup
# measured on the Mac, with the browser runs of the module-scoped fixture), so a test must not rely on
# traffic made by another test.
pytestmark = pytest.mark.xdist_group("y07-e2e")


def toolchain_or_fail() -> e2e.Toolchain:
    result = e2e.check_toolchain(CONSOLE, dict(os.environ))
    assert isinstance(result, e2e.Toolchain), (
        f"Y07 needs the browser toolchain, not a skip: reason={result.reason}: {result.text()}"
    )
    return result


@dataclass
class Flow:
    project: e2e.FixtureProject
    console: e2e.ConsoleProcess
    read_only: e2e.ConsoleProcess  # the same project, started with no `--as`: it resolves nobody
    run: e2e.PlaywrightRun
    toolchain: e2e.Toolchain


@pytest.fixture(scope="module")
def flow(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Flow]:
    from mlops_factory.testing.kits.approval import shared_template

    tool = toolchain_or_fail()
    work = tmp_path_factory.mktemp("y07-e2e")
    project: e2e.FixtureProject | None = None
    console: e2e.ConsoleProcess | None = None
    read_only: e2e.ConsoleProcess | None = None
    try:
        stack = e2e.prepare_stack(
            CONSOLE, work, base_env=dict(os.environ), template=shared_template(tmp_path_factory)
        )
        assert not isinstance(stack, e2e.Refusal), stack.text()
        project, console = stack
        read_only = e2e.start_console(project, work, operate_as=None, name="console-read-only")
        run = e2e.run_playwright(
            CONSOLE,
            base_url=console.base_url,
            tokens=project.tokens,
            out_dir=work / "playwright",
            specs=("flow.spec.ts", "agent.spec.ts"),
            timeout_s=300,
            secrets=project.secrets(),
            read_only_base_url=read_only.base_url,
        )
        yield Flow(project, console, read_only, run, tool)
    finally:
        if read_only is not None:
            read_only.stop()
        if console is not None:
            console.stop()
        if project is not None:
            project.close()


# ----------------------------------------------------------------------------- S1: the flow


def test_the_main_flow_passes_in_a_real_chromium(flow: Flow, record_property: Any) -> None:
    record_property("console_dir", str(CONSOLE))
    run = flow.run
    assert run.problems(("flow.spec.ts", "agent.spec.ts")) == [], run.output[-3000:]
    titles = {r.title for r in run.results}
    assert any(
        t.startswith("overview, models, release, pipelines, stop and resume with a confirmation each")
        for t in titles
    ), titles
    assert any(t.startswith("a request that carries a secret in its body is no way in") for t in titles)
    assert any(t.startswith("a console that resolved nobody reads everything") for t in titles)
    assert any(t.startswith("a token is not a credential here") for t in titles)
    # the engine is the real chromium of Playwright's browser cache, not a DOM emulation
    assert {r.project for r in run.results} == {"chromium"}
    assert flow.toolchain.chromium == e2e._browser_revisions(CONSOLE)["chromium"]
    assert (
        flow.toolchain.browsers / f"chromium-{flow.toolchain.chromium}" / "INSTALLATION_COMPLETE"
    ).is_file()
    assert "Running" in run.output and "passed" in run.output


def test_stop_and_resume_reached_the_ledger_and_the_audit_chain_still_verifies(flow: Flow) -> None:
    assert flow.run.problems(("flow.spec.ts",)) == []
    paths = flow.project.paths
    conn = connect(paths.control_db)
    try:
        trail = AuditTrail(conn)
        assert trail.verify() == []
        rows = [r for r in trail.entries(kind=act.AUDIT_KIND) if r.outcome in ("allow", "done", "recorded")]
        kinds = [(r.actor_id, r.detail.get("operation")) for r in rows]
        # a reader and a refused request are never an actor: no row names anyone but the console's subject
        assert all(e.actor_id in ("operator", None) for e in trail.entries(kind=act.AUDIT_KIND))
    finally:
        conn.close()
    assert ("operator", "stop") in kinds and ("operator", "resume") in kinds, kinds
    for row in rows:
        assert row.actor_role == "model_operator"
        assert row.detail["via"] == "console_open", "the row does not say how the write came"
    db = sqlite3.connect(paths.control_db)
    try:
        flag = db.execute("SELECT value, set_by FROM flags WHERE name = 'stop'").fetchone()
        reasons = [r[0] for r in db.execute("SELECT reason FROM flags")]
    finally:
        db.close()
    assert flag is not None and flag[0] == "0", "the flow ends with the kill switch cleared"
    assert flag[1] == "operator"
    # the hostile reason the person typed was accepted as plain text and is data in the ledger, nothing more
    assert all(isinstance(r, str) for r in reasons if r is not None)


def test_the_console_process_output_holds_no_token_and_no_canary(flow: Flow) -> None:
    assert flow.run.problems(("flow.spec.ts",)) == []
    log = flow.console.raw_output()
    assert "console listening on http://127.0.0.1:" in log
    texts = {"console.log": log, "console-read-only.log": flow.read_only.raw_output()}
    assert e2e.scan_texts(texts, flow.project.secrets()) == []
    assert "Traceback" not in log and "Traceback" not in texts["console-read-only.log"]
    # every request of the run came from the browser to the loopback console and nothing else was served
    assert re.findall(r"HTTP/1\.1\" 5\d\d", log) == []


def test_the_playwright_report_is_the_evidence_not_the_exit_code_alone(flow: Flow) -> None:
    report = json.loads((flow.run.out_dir / "report.json").read_text(encoding="utf-8"))
    stats = report["stats"]
    assert stats["unexpected"] == 0 and stats["flaky"] == 0 and stats["skipped"] == 0
    assert stats["expected"] == len(flow.run.results) >= 3
    assert report["config"]["projects"][0]["name"] == "chromium"


# ----------------------------------------------------------------------------- the check refuses, never
# skips


def test_a_failing_spec_is_reported_as_a_failure(flow: Flow, tmp_path: Path) -> None:
    """The specs run against a console that is not there: the run must come back failed, not as a pass."""
    nowhere = f"http://{e2e.LOOPBACK}:{e2e.free_port()}"
    run = e2e.run_playwright(
        CONSOLE,
        base_url=nowhere,
        tokens={},
        out_dir=tmp_path / "bad",
        specs=("agent.spec.ts",),
        timeout_s=200,
        read_only_base_url=nowhere,
    )
    assert run.returncode != 0
    problems = run.problems(("agent.spec.ts",))
    assert problems and any("unexpected" in p for p in problems), problems


def result(status: str, file: str = "flow.spec.ts") -> e2e.SpecResult:
    return e2e.SpecResult(file, "t", status, "chromium")


def test_a_skipped_flaky_missing_or_empty_run_is_never_a_pass() -> None:
    ok = e2e.PlaywrightRun(0, [result("expected")], "", Path("."))
    assert ok.problems(("flow.spec.ts",)) == []
    for status in ("skipped", "flaky", "unexpected"):
        run = e2e.PlaywrightRun(0, [result(status)], "", Path("."))
        assert run.problems(("flow.spec.ts",)), status
    assert e2e.PlaywrightRun(0, [], "", Path(".")).problems(("flow.spec.ts",))
    assert e2e.PlaywrightRun(0, [result("expected")], "", Path(".")).problems(
        ("flow.spec.ts", "agent.spec.ts")
    )
    assert e2e.PlaywrightRun(1, [result("expected")], "", Path(".")).problems(("flow.spec.ts",))
    assert e2e.PlaywrightRun(None, [result("expected")], "", Path("."), timed_out=True).problems(())


def run_cli(args: list[str], env: dict[str, str]) -> Any:
    import typer

    app = typer.Typer()
    app.command()(e2e.console_e2e)
    return CliRunner().invoke(app, args, env=env)


def test_a_missing_browser_is_a_nonzero_exit_with_the_remedy(tmp_path: Path) -> None:
    toolchain_or_fail()
    empty = tmp_path / "no-browsers"
    empty.mkdir()
    res = run_cli(["--console-dir", str(CONSOLE)], {"PLAYWRIGHT_BROWSERS_PATH": str(empty)})
    assert res.exit_code == e2e.EXIT_CODES["browser_missing"] == 17
    assert "reason=browser_missing" in res.output
    assert "npx playwright install chromium" in res.output
    assert "nothing was run in a real browser" in res.output  # it says what it did not do
    assert "PASS" not in res.output
    assert not any(empty.iterdir()), "the check downloaded something"


def test_an_installed_but_incomplete_browser_directory_is_refused(tmp_path: Path) -> None:
    toolchain_or_fail()
    revisions = e2e._browser_revisions(CONSOLE)
    cache = tmp_path / "cache"
    (cache / f"chromium-{revisions['chromium']}").mkdir(parents=True)  # no INSTALLATION_COMPLETE
    (cache / f"chromium_headless_shell-{revisions['chromium-headless-shell']}").mkdir()
    refusal = e2e.check_toolchain(CONSOLE, {**os.environ, "PLAYWRIGHT_BROWSERS_PATH": str(cache)})
    assert isinstance(refusal, e2e.Refusal) and refusal.reason == "browser_missing"


def fake_console(dest: Path, *, dev: dict[str, str]) -> Path:
    """A console directory whose node_modules matches its lock exactly and has nothing in it."""
    (dest / "node_modules" / ".bin").mkdir(parents=True)
    package = {"name": "x", "version": "0", "engines": {}, "devDependencies": dev}
    (dest / "package.json").write_text(json.dumps(package), encoding="utf-8")
    (dest / "package-lock.json").write_text(
        json.dumps({"lockfileVersion": 3, "packages": {"": {"devDependencies": dev}}}), encoding="utf-8"
    )
    (dest / "node_modules" / ".package-lock.json").write_text(json.dumps({"packages": {}}), encoding="utf-8")
    return dest


def test_missing_dependencies_and_a_missing_playwright_package_are_refused_with_reasons(
    tmp_path: Path,
) -> None:
    toolchain_or_fail()  # (node and npm are real here; only the console directory is made up)
    nothing = tmp_path / "nothing"
    nothing.mkdir()
    assert e2e.check_toolchain(nothing, dict(os.environ)).reason == "no_console_dir"  # type: ignore[union-attr]
    (nothing / "package.json").write_text("{}", encoding="utf-8")
    refusal = e2e.check_toolchain(nothing, dict(os.environ))
    assert isinstance(refusal, e2e.Refusal) and refusal.reason == "console_deps_missing"
    assert refusal.exit_code == 13 and "make console-setup" in refusal.text()
    bare = fake_console(tmp_path / "bare", dev={})
    refusal = e2e.check_toolchain(bare, dict(os.environ))
    assert isinstance(refusal, e2e.Refusal) and refusal.reason == "playwright_missing"
    assert refusal.exit_code == e2e.EXIT_CODES["playwright_missing"] == 16
    res = run_cli(["--console-dir", str(bare)], {})
    assert res.exit_code == 16 and "reason=playwright_missing" in res.output


# ------------------------------------------------------------------------- the files the check runs


def test_every_spec_file_is_run_by_the_check_and_vitest_never_collects_them() -> None:
    on_disk = {p.name for p in (CONSOLE / "e2e").glob("*.spec.ts")}
    assert on_disk == set(e2e.SPECS), "a spec that is not in e2echeck.SPECS would never run"
    config = (CONSOLE / "vite.config.ts").read_text(encoding="utf-8")
    assert re.search(r"exclude:\s*\[[^\]]*\"e2e/\*\*\"", config), "Vitest would collect the Playwright specs"
    pw = (CONSOLE / "e2e" / "playwright.config.ts").read_text(encoding="utf-8")
    assert 'browserName: "chromium"' in pw
    for forbidden in ("jsdom", "firefox", "webkit", "channel:"):
        assert forbidden not in pw
    for setting in ('trace: "off"', 'video: "off"', 'screenshot: "off"', "retries: 0", "forbidOnly: true"):
        assert setting in pw, setting  # a typed token is never recorded, a failure is never retried away


def test_playwright_is_pinned_exactly_and_the_lock_agrees() -> None:
    package = json.loads((CONSOLE / "package.json").read_text(encoding="utf-8"))
    declared = package["devDependencies"]["@playwright/test"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", declared), f"{declared!r} is not an exact version"
    lock = json.loads((CONSOLE / "package-lock.json").read_text(encoding="utf-8"))["packages"]
    for name in ("@playwright/test", "playwright", "playwright-core"):
        entry = lock[f"node_modules/{name}"]
        assert entry["version"] == declared, name
        assert str(entry["resolved"]).startswith("https://registry.npmjs.org/"), name
        assert str(entry["integrity"]).startswith("sha512-"), name
    assert lock[""]["devDependencies"]["@playwright/test"] == declared
    assert (CONSOLE / ".npmrc").read_text(encoding="utf-8").count("ignore-scripts=true") == 1
    assert shutil.which("node") is not None


# ---------------------------------------------------------------------- what the browser saw on the wire


def test_what_the_browser_saw_on_the_wire_and_in_its_console_holds_no_secret(flow: Flow) -> None:
    """Every answer of the console the flow's browser received (status, headers, cookies, body) and
    every console
    message, scanned as the DOM is: canaries, tokens, shapes of a leak, in any of their encoded forms."""
    both = ("flow.spec.ts", "agent.spec.ts")
    assert flow.run.problems(both) == []
    records = e2e.read_network(flow.run.out_dir)
    assert {k.removeprefix("net/").removesuffix(".json") for k in records} == {
        "flow-token-field",
        "flow-main",
        "agent-read-only",
        "agent-token",
    }
    assert e2e.network_problems(flow.run.out_dir, minimum_files=4, labels=e2e.net_labels(both)) == []
    parsed = {k: json.loads(v) for k, v in records.items()}
    paths = {r["url"].split("?")[0] for rec in parsed.values() for r in rec["responses"]}
    assert {"/api/me", "/api/overview", "/api/candidates", "/api/releases", "/api/pipelines"} <= paths
    assert "/api/operations/kill-switch/stop" in paths and "/api/operations/kill-switch/resume" in paths
    # there is no session route: nothing the browser asked or was answered is one
    assert not [p for p in paths if "session" in p or "login" in p or "logout" in p], paths

    def profiles(label: str) -> list[dict[str, Any]]:
        return [
            json.loads(r["body"])
            for r in parsed[f"net/{label}.json"]["responses"]
            if r["url"] == "/api/me" and r["status"] == 200
        ]

    # the operating console tells the browser who its operations run as, every time it is asked
    operating = profiles("flow-main")
    assert operating and all(m["can_operate"] is True and m["actor_id"] == "operator" for m in operating)
    assert all("token" not in m and "authenticated" not in m for m in operating)
    # the console that resolved nobody says why and offers nothing
    read_only = profiles("agent-read-only")
    assert read_only and all(
        m["can_operate"] is False and m["reason"] == "several_human_actors" for m in read_only
    )
    assert all(m["actor_id"] is None and m["role"] is None for m in read_only)
    for rec in parsed.values():
        for r in rec["responses"]:
            if "x-e2e-unread" in r["headers"]:  # (the page closed while its headers were being read)
                continue
            assert "access-control-allow-origin" not in r["headers"], r["url"]
            assert "default-src 'self'" in r["headers"].get("content-security-policy", ""), r["url"]
            # the one cookie of the console is the CSRF value (no session cookie exists)
            cookies = [c for c in r["headers"].get("set-cookie", "").split("\n") if c]
            assert all(c.startswith("fct_csrf_") for c in cookies), (r["url"], cookies)
    assert e2e.scan_texts(records, flow.project.secrets()) == []


# ----------------------------------------------------------------------------- nothing outlives its parent


def alive(pattern: str) -> list[str]:
    """Processes whose command line contains `pattern` (a unique port or marker)."""
    done = subprocess.run(["pgrep", "-f", "--", pattern], capture_output=True, text=True, check=False)
    return done.stdout.split()


def wait_gone(pattern: str, seconds: float = 12.0) -> list[str]:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not alive(pattern):
            return []
        time.sleep(0.2)
    return alive(pattern)


LAUNCHER = """
import os, sys, time
from pathlib import Path
from mlops_factory.console import e2echeck as e
mode, root, port, log, marker = sys.argv[1:6]
with e.terminated_as_interrupt():
    if mode == "console":
        with e.ConsoleProcess(Path(root), int(port), Path(log)):
            print("READY", flush=True)
            time.sleep(300)
    else:
        import threading
        threading.Timer(1.5, lambda: print("READY", flush=True)).start()
        e.run_in_group(e.guarded_argv(["sleep", marker]), cwd=None, env=os.environ, timeout_s=300)
"""


def launch(flow: Flow, mode: str, tmp: Path) -> tuple[subprocess.Popen[str], str]:
    """A parent process that starts a console (or a guarded `sleep`) and then waits; (parent,
    unique pattern)."""
    port = e2e.free_port()
    marker = f"{300 + (port % 1000) / 1000:.3f}"  # a unique sleep duration, so `pgrep` finds only ours
    parent = subprocess.Popen(
        [sys.executable, "-c", LAUNCHER, mode, str(flow.project.root), str(port), str(tmp / "p.log"), marker],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    assert parent.stdout is not None
    line = parent.stdout.readline()
    assert line.strip() == "READY", line
    return parent, (f"serve --port {port}" if mode == "console" else f"sleep {marker}")


@pytest.mark.parametrize("mode", ["console", "guarded-group"])
@pytest.mark.parametrize("how", ["SIGKILL", "SIGTERM"])
def test_a_child_does_not_outlive_its_parent(flow: Flow, tmp_path: Path, mode: str, how: str) -> None:
    """The parent is killed (SIGKILL: no handler can run; SIGTERM: the handler turns it into an
    interrupt so the
    `finally` blocks run): the console, or the guarded node-like group, is gone, and nothing was
    left behind."""
    parent, pattern = launch(flow, mode, tmp_path)
    try:
        assert alive(pattern), "the child never started"
        parent.send_signal(getattr(signal, how))
        code = parent.wait(timeout=20)
        if how == "SIGTERM":
            assert code != -signal.SIGTERM, "SIGTERM ended the parent without the interrupt handler"
        left = wait_gone(pattern)
        assert left == [], f"{mode}/{how}: processes left behind: {left}"
    finally:
        if parent.poll() is None:
            parent.kill()
            parent.wait()
        for pid in alive(pattern):
            os.kill(int(pid), signal.SIGKILL)


def test_stopping_the_console_is_quick_and_leaves_nothing(flow: Flow, tmp_path: Path) -> None:
    console = e2e.ConsoleProcess(flow.project.root, e2e.free_port(), tmp_path / "c.log")
    console.start()
    pid = console.proc.pid if console.proc is not None else -1
    started = time.monotonic()
    console.stop()
    took = time.monotonic() - started
    assert took < 4.0, f"stop took {took:.1f}s (the group leader was not reaped)"
    assert alive(f"serve --port {console.port}") == []
    assert pid > 0


class Squatter(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        body = b'{"service": "not-the-console"}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: Any) -> None:
        pass


def test_an_answer_from_another_process_on_the_port_is_never_taken_for_the_console(
    flow: Flow, tmp_path: Path
) -> None:
    server = HTTPServer((e2e.LOOPBACK, 0), Squatter)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = int(server.server_address[1])
        assert (
            e2e.http_get(f"http://{e2e.LOOPBACK}:{port}/api/health")[0] == 200
        )  # it answers like a console would
        console = e2e.ConsoleProcess(flow.project.root, port, tmp_path / "s.log")
        with pytest.raises(e2e.PortTaken):
            console.start(timeout_s=30)
        assert console.proc is None and alive(f"serve --port {port}") == []
    finally:
        server.shutdown()
        server.server_close()


def test_a_busy_port_is_retried_with_another_and_never_kept(
    flow: Flow, tmp_path: Path, monkeypatch: Any
) -> None:
    """`prepare_stack` asks for another port when the one it chose was taken between the choice and
    the bind."""
    taken = socket.socket()
    taken.bind((e2e.LOOPBACK, 0))
    taken.listen(1)
    busy = int(taken.getsockname()[1])
    ports = iter([busy, e2e.free_port()])
    seen: list[int] = []

    def next_port() -> int:
        seen.append(next(ports))
        return seen[-1]

    monkeypatch.setattr(e2e, "free_port", next_port)
    monkeypatch.setattr(e2e, "build_dist", lambda *a, **k: [])
    (tmp_path / "dist").mkdir()
    monkeypatch.setattr(e2e, "build_fixture_project", lambda *a, **k: flow.project)
    monkeypatch.setattr(e2e.shutil, "copytree", lambda *a, **k: None)
    try:
        result = e2e.prepare_stack(CONSOLE, tmp_path, base_env=dict(os.environ))
        assert not isinstance(result, e2e.Refusal), result.text()
        _project, console = result
        try:
            assert seen[0] == busy and console.port == seen[1] != busy
            assert e2e.http_get(f"{console.base_url}/api/health")[0] == 200
        finally:
            console.stop()
    finally:
        taken.close()


# ------------------------------------------------------------------- redaction and the console directory


def test_failure_output_is_redacted_with_every_secret_of_the_project(flow: Flow, tmp_path: Path) -> None:
    secrets = flow.project.secrets()
    token = flow.project.tokens["human"]
    text = f"boom {token} and {e2e.CANARIES['sms']} and {e2e.FLOAT_CANARY} at {flow.project.root}/x"
    cleaned = e2e.redact(text, secrets)
    assert (
        token not in cleaned and e2e.CANARIES["sms"] not in cleaned and str(flow.project.root) not in cleaned
    )
    assert "[redacted:token:human]" in cleaned and "boom" in cleaned
    # an encoded form is redacted too
    import base64

    encoded = base64.b64encode(token.encode()).decode()
    assert encoded not in e2e.redact(f"x {encoded} y", secrets)
    # the console's log, as read for a message, is redacted; the raw log (for the scan itself) is not
    console = e2e.ConsoleProcess(flow.project.root, 1, tmp_path / "x.log", secrets=secrets)
    console.log.write_text(f"line {token}\\n", encoding="utf-8")
    assert token not in console.output() and token in console.raw_output()
    # and a run's output is redacted before anyone can print it
    run = e2e.PlaywrightRun(1, [], "x", tmp_path)
    assert run.problems(("flow.spec.ts",))  # (its own messages hold no secret: names only)
    assert all(token not in p for p in run.problems(("flow.spec.ts",)))


def test_the_console_dir_override_is_honoured_only_for_the_repo_or_a_temp_dir(tmp_path: Path) -> None:
    repo = e2e.REPO_CONSOLE
    assert e2e.console_dir_from_env({})[0] == repo
    assert e2e.console_dir_from_env({"Y07_CONSOLE_DIR": str(repo)})[0] == repo
    inside_temp = e2e.console_dir_from_env({"Y07_CONSOLE_DIR": str(tmp_path)})
    assert inside_temp[0] == tmp_path.resolve() and "override Y07_CONSOLE_DIR" in inside_temp[1]
    home = Path.home() / "somewhere-else" / "console"
    outside, note = e2e.console_dir_from_env({"Y07_CONSOLE_DIR": str(home)})
    assert outside == repo and "ignored" in note and str(home) in note
    assert e2e.console_dir_from_env({"Y07_CONSOLE_DIR": "/"})[0] == repo
    assert str(CONSOLE) in CONSOLE_NOTE
