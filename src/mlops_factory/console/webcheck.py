"""`factory console-check`: type check, lint, unit tests, build and API drift of the frontend (Y03, ADR-0071).

Runs, in `console/`, with no network: `npm run typecheck`, `lint`, `test`, `build`, `check:api`, then
`static.validate_dist` on the built bundle. Every step must run and pass for a pass; a step that did
not run is reported as `not_run` and the check fails, so a skip is never read as a success.

| reason code | exit | when |
|---|---|---|
| (none) | 0 | all six steps ran and passed |
| `check_failed` | 1 | a step failed (the later ones are `not_run`) |
| `no_console_dir` | 3 | `console/package.json` is not there |
| `node_missing` | 10 | no `node` on PATH (remedy: a human installs Node ^22.13 or ^24) |
| `node_unsupported` | 11 | node is outside the supported range (the doctor's rule, package.json `engines`) |
| `npm_missing` | 12 | no `npm` on PATH |
| `console_deps_missing` | 13 | `console/node_modules` absent or incomplete (remedy: `make console-setup`) |
| `console_deps_stale` | 14 | `node_modules` differs from `package-lock.json` (version, integrity, missing) |
| `npm_unsupported` | 15 | npm is older than `engines.npm` or its version cannot be read |

Each step runs in its own session (process group). On a timeout, or when the check is interrupted, the
whole group is stopped (SIGTERM, then SIGKILL) and reaped, so no node, vitest, tsc or vite child outlives it.

The check never installs anything and never contacts a registry: npm runs with `offline`, `audit`,
`fund` and `update-notifier` switched off, and the API drift check asks the local Python backend for
its OpenAPI document (`CONSOLE_OPENAPI_CMD`), not `uv`.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated

import typer

from mlops_factory.doctor import _node_problem, _node_version
from mlops_factory.paths import ProjectRootError, find_project_root

from .static import validate_dist

NPM_STEPS: tuple[str, ...] = ("typecheck", "lint", "test", "build", "check:api")
DIST_STEP = "dist"
ALL_STEPS: tuple[str, ...] = (*NPM_STEPS, DIST_STEP)
EXIT_CODES: dict[str, int] = {
    "check_failed": 1,
    "no_console_dir": 3,
    "node_missing": 10,
    "node_unsupported": 11,
    "npm_missing": 12,
    "console_deps_missing": 13,
    "console_deps_stale": 14,
    "npm_unsupported": 15,
}
REMEDY: dict[str, str] = {
    "node_missing": "a human installs Node (^22.13 or ^24); setup does not install it",
    "node_unsupported": "a human installs a supported Node (^22.13 or ^24)",
    "npm_missing": "npm comes with Node; a human reinstalls Node",
    "console_deps_missing": "run `make console-setup` (needs the network once)",
    "console_deps_stale": "run `make console-setup` (needs the network once)",
    "npm_unsupported": "a human installs a newer npm (it comes with Node)",
    "no_console_dir": "run inside the project; console/package.json is the frontend",
}
OPENAPI_CODE = (
    "import sys; from mlops_factory.console.app import dump_openapi, openapi_document; "
    "sys.stdout.write(dump_openapi(openapi_document()))"
)
TAIL_LINES = 40
TAIL_CHARS = 3000


@dataclass(frozen=True)
class StepResult:
    name: str
    status: str  # passed | failed | not_run
    seconds: float = 0.0
    exit_code: int | None = None
    tail: str = ""


@dataclass
class CheckReport:
    console_dir: Path
    reason: str | None = None
    message: str = ""
    node: str | None = None
    npm: str | None = None
    steps: list[StepResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True only when every step ran and passed (never when a step is missing or skipped)."""
        done = {s.name: s.status for s in self.steps}
        return self.reason is None and all(done.get(name) == "passed" for name in ALL_STEPS)

    @property
    def exit_code(self) -> int:
        if self.ok:
            return 0
        return EXIT_CODES.get(self.reason or "check_failed", EXIT_CODES["check_failed"])


def _tail(text: str) -> str:
    lines = text.strip().splitlines()[-TAIL_LINES:]
    return "\n".join(lines)[-TAIL_CHARS:]


def offline_env(base: Mapping[str, str], python: str) -> dict[str, str]:
    """The environment of every npm call: no registry access, no audit, no update check."""
    env = dict(base)
    env.update(
        {
            "npm_config_offline": "true",
            "npm_config_audit": "false",
            "npm_config_fund": "false",
            "npm_config_update_notifier": "false",
            "npm_config_ignore_scripts": "true",
            "NO_UPDATE_NOTIFIER": "1",
            "CI": "1",
            "CONSOLE_OPENAPI_CMD": json.dumps([python, "-c", OPENAPI_CODE]),
        }
    )
    for proxy in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
        env.pop(proxy, None)
    return env


@dataclass(frozen=True)
class GroupRun:
    returncode: int | None
    output: str
    timed_out: bool


def _group_alive(pgid: int) -> bool:
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def terminate_group(pgid: int, leader: subprocess.Popen[str] | None = None, *, grace_s: float = 3.0) -> None:
    """Stop every process of a process group: SIGTERM, wait up to `grace_s`, then SIGKILL."""
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        except PermissionError:
            return
        deadline = time.monotonic() + (grace_s if sig == signal.SIGTERM else 5.0)
        while time.monotonic() < deadline:
            if leader is not None:
                leader.poll()  # reaps the leader, which would otherwise keep the group alive as a zombie
            if not _group_alive(pgid):
                return
            time.sleep(0.05)


def run_in_group(argv: list[str], *, cwd: Path | None, env: Mapping[str, str], timeout_s: float) -> GroupRun:
    """Run `argv` as the leader of its own session and group. A timeout, an interrupt or any error stops
    the whole group and reaps the leader; the group is also stopped after a normal exit, so a child that
    the step left running does not survive it."""
    proc = subprocess.Popen(
        argv,
        cwd=cwd,
        env=dict(env),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    pgid = proc.pid  # the leader of a new session is the leader of a group of the same number
    timed_out = False
    try:
        try:
            output, _ = proc.communicate(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            terminate_group(pgid, proc)
            try:
                output, _ = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                output = ""
        return GroupRun(None if timed_out else proc.returncode, output or "", timed_out)
    except BaseException:  # KeyboardInterrupt included: nothing is left running
        terminate_group(pgid, proc)
        raise
    finally:
        if _group_alive(pgid):
            terminate_group(pgid, proc)
        proc.wait()


def _version_of(argv: list[str], env: Mapping[str, str]) -> str | None:
    try:
        run = run_in_group(argv, cwd=None, env=env, timeout_s=20)
    except OSError:
        return None
    out = run.output.strip()
    return out if run.returncode == 0 and out else None


def _lower_bound(spec: object, key: str) -> tuple[int, int] | None:
    """(major, minor) of the `>=A[.B]` lower bound in `engines.<key>`, if it has one."""
    if not isinstance(spec, dict):
        return None
    match = re.search(r">=\s*(\d+)(?:\.(\d+))?", str(spec.get(key, "")))
    return (int(match.group(1)), int(match.group(2) or 0)) if match else None


def _engines(package_json: Path) -> dict[str, object]:
    try:
        data = json.loads(package_json.read_text(encoding="utf-8"))
        engines = data["engines"]
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    out: dict[str, object] = engines if isinstance(engines, dict) else {}
    return out


def lock_differences(console_dir: Path) -> list[str]:
    """Why `node_modules` is not what `package-lock.json` describes (empty: it is). Compares every package's
    version and integrity with npm's own record of the installation (`node_modules/.package-lock.json`);
    a package that is absent is allowed only when the lock marks it optional or platform-specific."""
    try:
        wanted = json.loads((console_dir / "package-lock.json").read_text(encoding="utf-8"))["packages"]
        package = json.loads((console_dir / "package.json").read_text(encoding="utf-8"))
        have = json.loads((console_dir / "node_modules" / ".package-lock.json").read_text(encoding="utf-8"))[
            "packages"
        ]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return [f"cannot read the lock files ({type(exc).__name__})"]
    problems: list[str] = []
    root = wanted.get("", {})
    for kind in ("dependencies", "devDependencies"):
        if root.get(kind, {}) != package.get(kind, {}):
            problems.append(f"package.json and package-lock.json disagree on {kind}")
    for key, entry in wanted.items():
        if key == "" or entry.get("link"):
            continue
        got = have.get(key)
        if got is None:
            if not (entry.get("optional") or entry.get("os") or entry.get("cpu")):
                problems.append(f"{key} is not installed")
        elif got.get("version") != entry.get("version"):
            problems.append(f"{key}: installed {got.get('version')}, lock {entry.get('version')}")
        elif got.get("integrity") != entry.get("integrity"):
            problems.append(f"{key}: installed integrity differs from the lock")
    problems.extend(
        f"{key} is installed but not in the lock"
        for key, got in have.items()
        if key not in wanted and not got.get("link")
    )
    return problems


def _refuse(report: CheckReport, reason: str, message: str) -> CheckReport:
    report.reason = reason
    report.message = f"{message}; {REMEDY[reason]}" if reason in REMEDY else message
    return report


def run_console_check(
    console_dir: Path,
    *,
    env: Mapping[str, str] | None = None,
    timeout_s: float = 600.0,
    python: str | None = None,
) -> CheckReport:
    """Run the six steps in `console_dir`; the report says which ran, which passed and why it stopped."""
    report = CheckReport(console_dir=console_dir)
    base = dict(os.environ if env is None else env)
    if not (console_dir / "package.json").is_file():
        return _refuse(report, "no_console_dir", f"{console_dir} has no package.json")
    path = base.get("PATH", "")
    node = shutil.which("node", path=path)
    if node is None:
        return _refuse(report, "node_missing", "node is not on PATH")
    run_env = offline_env(base, python or sys.executable)
    engines = _engines(console_dir / "package.json")
    report.node = _version_of([node, "--version"], run_env)
    parsed = _node_version(report.node)
    problem = _node_problem(parsed)
    minimum = _lower_bound(engines, "node")
    if problem is None and minimum is not None and parsed is not None and parsed < minimum:
        problem = "too_old_for_package"
    if problem is not None:
        shown = report.node or "an unreadable version"
        return _refuse(report, "node_unsupported", f"node {shown} is not supported ({problem})")
    npm = shutil.which("npm", path=path)
    if npm is None:
        return _refuse(report, "npm_missing", "npm is not on PATH")
    report.npm = _version_of([npm, "--version"], run_env)
    npm_parsed = _node_version(report.npm)  # "10.9.2" parses like a node version: (major, minor)
    npm_minimum = _lower_bound(engines, "npm")
    if npm_parsed is None or (npm_minimum is not None and npm_parsed < npm_minimum):
        shown = report.npm or "an unreadable version"
        return _refuse(report, "npm_unsupported", f"npm {shown} is not supported by package.json engines")
    modules = console_dir / "node_modules"
    if not (modules / ".bin").is_dir() or not (modules / ".package-lock.json").is_file():
        return _refuse(report, "console_deps_missing", "console/node_modules is absent or incomplete")
    stale = lock_differences(console_dir)
    if stale:
        shown = "; ".join(stale[:3]) + (f"; and {len(stale) - 3} more" if len(stale) > 3 else "")
        return _refuse(
            report, "console_deps_stale", f"node_modules does not match package-lock.json: {shown}"
        )

    failed = False
    for name in ALL_STEPS:
        if failed:
            report.steps.append(StepResult(name, "not_run"))
            continue
        started = time.monotonic()
        if name == DIST_STEP:
            problems = validate_dist(console_dir / "dist")
            result = StepResult(
                name,
                "failed" if problems else "passed",
                time.monotonic() - started,
                1 if problems else 0,
                "\n".join(problems[:TAIL_LINES]),
            )
        else:
            try:
                run = run_in_group([npm, "run", name], cwd=console_dir, env=run_env, timeout_s=timeout_s)
                if run.timed_out:
                    result = StepResult(
                        name,
                        "failed",
                        time.monotonic() - started,
                        None,
                        f"timed out after {timeout_s:.0f}s; its process group was stopped\n"
                        + _tail(run.output),
                    )
                else:
                    result = StepResult(
                        name,
                        "passed" if run.returncode == 0 else "failed",
                        time.monotonic() - started,
                        run.returncode,
                        "" if run.returncode == 0 else _tail(run.output),
                    )
            except OSError as exc:
                result = StepResult(
                    name, "failed", time.monotonic() - started, None, f"cannot run npm ({type(exc).__name__})"
                )
        report.steps.append(result)
        failed = result.status != "passed"
    if failed:
        step = next(s for s in report.steps if s.status == "failed")
        report.reason = "check_failed"
        report.message = f"step {step.name} failed"
    return report


def console_check(
    console_dir: Annotated[
        Path | None,
        typer.Option("--console-dir", help="the frontend directory (default: <project root>/console)"),
    ] = None,
    timeout: Annotated[float, typer.Option(help="seconds allowed for each step")] = 600.0,
) -> None:
    """Type check, lint, test, build and API drift check of the console frontend. No network."""
    if console_dir is None:
        try:
            console_dir = find_project_root() / "console"
        except ProjectRootError as exc:
            typer.echo(f"console-check: reason=no_console_dir: {exc}", err=True)
            raise typer.Exit(EXIT_CODES["no_console_dir"]) from exc
    report = run_console_check(console_dir, timeout_s=timeout)
    if report.node or report.npm:
        typer.echo(f"node {report.node or '?'} · npm {report.npm or '?'}")
    for step in report.steps:
        mark = {"passed": "ok  ", "failed": "FAIL", "not_run": "----"}[step.status]
        typer.echo(
            f"[{mark}] {step.name:<10} {step.seconds:6.1f}s"
            if step.status != "not_run"
            else f"[{mark}] {step.name:<10} not run"
        )
        if step.status == "failed" and step.tail:
            typer.echo("      " + step.tail.replace("\n", "\n      "), err=True)
    if report.ok:
        typer.echo("console-check: PASS")
        raise typer.Exit(0)
    typer.echo(f"console-check: FAIL reason={report.reason}: {report.message}", err=True)
    raise typer.Exit(report.exit_code)
