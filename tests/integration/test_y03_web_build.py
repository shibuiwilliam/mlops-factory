"""Y03-S1 and Y03-S3: `console-check` and the built bundle served by the console backend.

S1: `run_console_check` runs the type check, lint, unit tests, build and API drift check (plus a scan of the
built bundle) with no registry reachable, and passes only when every step ran and passed. Without
`node_modules` (or Node, or a supported Node) it fails with a reason code and runs nothing; a failing step
fails the check and the later steps are `not_run`: nothing is reported as passed that did not run.
S3: the built `dist/` names no external origin and has no inline script or style; served by the Y01 app it
carries the CSP and the other security headers on every file, the SPA does not shadow `/api` (default deny),
and the login and CSRF contract the frontend relies on holds.

These tests need Node, npm and `console/node_modules` (`make console-setup`); without them they FAIL with
that message (never skip). npm runs on copies of `console/` in a temp dir with an unreachable registry; the
repository's `console/` and `console/dist` are not touched. Temporary project roots and a throwaway actor
registry only.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from urllib.parse import urlparse

import pytest
import typer
from starlette.testclient import TestClient
from typer.testing import CliRunner

from mlops_factory import doctor
from mlops_factory.approval.tokens import register_actor
from mlops_factory.console.app import create_app
from mlops_factory.console.security import CSP
from mlops_factory.console.static import validate_dist
from mlops_factory.console.webcheck import (
    ALL_STEPS,
    EXIT_CODES,
    NPM_STEPS,
    CheckReport,
    StepResult,
    console_check,
    lock_differences,
    run_console_check,
    run_in_group,
)
from mlops_factory.contracts.base import Role
from mlops_factory.control.db import connect, migrate
from mlops_factory.paths import FactoryPaths

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
BASE = "http://127.0.0.1:8300"
# hosts that may appear as inert text in the React bundles (XML namespaces, error and docs links, the base
# of `new URL(path, "http://localhost")`); none of them is requested by the page
INERT_HOSTS = {"www.w3.org", "react.dev", "reactrouter.com", "localhost"}


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y03 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


def sources_copy(dest: Path, *, with_modules: bool) -> Path:
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    if with_modules:
        (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


def no_registry_env() -> dict[str, str]:
    """The process environment with a registry and proxies that cannot be reached: any network use fails."""
    env = dict(os.environ)
    env["npm_config_registry"] = "http://127.0.0.1:9/"
    env["HTTP_PROXY"] = env["HTTPS_PROXY"] = "http://127.0.0.1:9"
    return env


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, CheckReport]]:
    """One full `console-check` on a copy of the console, with no reachable registry."""
    require_toolchain()
    copy = sources_copy(tmp_path_factory.mktemp("y03") / "console", with_modules=True)
    lock_before = (copy / "package-lock.json").read_bytes()
    report = run_console_check(copy, env=no_registry_env(), timeout_s=300)
    assert (copy / "package-lock.json").read_bytes() == lock_before, (
        "console-check must not touch the lockfile"
    )
    yield copy, report


# ----------------------------------------------------------------------------- S1


def test_console_check_runs_every_step_offline_and_passes(built: tuple[Path, CheckReport]) -> None:
    copy, report = built
    detail = "\n".join(f"{s.name}: {s.status}\n{s.tail}" for s in report.steps)
    assert report.ok, f"reason={report.reason} {report.message}\n{detail}"
    assert report.exit_code == 0 and report.reason is None
    assert [s.name for s in report.steps] == list(ALL_STEPS)
    assert (*NPM_STEPS, "dist") == ALL_STEPS
    assert NPM_STEPS == ("typecheck", "lint", "test", "build", "check:api")
    assert all(s.status == "passed" and s.exit_code == 0 for s in report.steps), detail
    assert (report.node or "").startswith("v") and re.fullmatch(r"\d+\.\d+\.\d+", report.npm or "")
    assert (copy / "dist" / "index.html").is_file(), "the build step must have produced the bundle"


def test_console_check_command_prints_pass_and_exits_zero(built: tuple[Path, CheckReport]) -> None:
    copy, _ = built  # already built; the command runs every step again, here against the same copy
    result = CliRunner().invoke(_cli(), ["console-check", "--console-dir", str(copy)])
    assert result.exit_code == 0, result.output
    assert "console-check: PASS" in result.output
    for name in ALL_STEPS:
        assert f"] {name}" in result.output


def _cli() -> typer.Typer:
    app = typer.Typer()
    app.command("console-check")(console_check)
    app.command("other")(lambda: None)  # keeps `console-check` a named subcommand
    return app


def test_missing_node_modules_fails_with_a_reason_and_runs_nothing(tmp_path: Path) -> None:
    require_toolchain()
    copy = sources_copy(tmp_path / "console", with_modules=False)
    report = run_console_check(copy, env=no_registry_env())
    assert not report.ok
    assert report.reason == "console_deps_missing"
    assert report.exit_code == EXIT_CODES["console_deps_missing"] == 13
    assert report.steps == [], "no step may be reported when none ran"
    assert "make console-setup" in report.message
    assert not (copy / "dist").exists(), "nothing was built"
    result = CliRunner().invoke(_cli(), ["console-check", "--console-dir", str(copy)])
    assert result.exit_code == 13
    assert "reason=console_deps_missing" in result.output
    assert "PASS" not in result.output


def test_incomplete_node_modules_is_also_missing(tmp_path: Path) -> None:
    require_toolchain()
    copy = sources_copy(tmp_path / "console", with_modules=False)
    (copy / "node_modules").mkdir()  # an empty directory is not an installation
    report = run_console_check(copy, env=no_registry_env())
    assert report.reason == "console_deps_missing" and report.steps == []


def fake_node(directory: Path, version: str) -> None:
    script = directory / "node"
    script.write_text(f"#!/bin/sh\necho {version}\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IXUSR)


def test_no_node_on_path_is_node_missing(tmp_path: Path) -> None:
    copy = sources_copy(tmp_path / "console", with_modules=False)
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    report = run_console_check(copy, env={"PATH": str(empty)})
    assert report.reason == "node_missing" and report.exit_code == 10
    assert report.steps == [] and not report.ok
    assert "installs Node" in report.message


@pytest.mark.parametrize("version", ["v20.19.0", "v22.5.0", "v23.4.0", "v25.0.0", "nonsense"])
def test_an_unsupported_node_is_refused(tmp_path: Path, version: str) -> None:
    copy = sources_copy(tmp_path / "console", with_modules=False)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_node(bin_dir, version)
    report = run_console_check(copy, env={"PATH": str(bin_dir)})
    assert report.reason == "node_unsupported" and report.exit_code == 11
    assert report.steps == [] and not report.ok


def test_node_below_the_doctors_floor_is_refused_as_too_old(tmp_path: Path) -> None:
    copy = sources_copy(tmp_path / "console", with_modules=False)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_node(bin_dir, "v22.12.0")  # below the doctor's floor (22.13) and below package.json engines
    report = run_console_check(copy, env={"PATH": str(bin_dir)})
    assert report.reason == "node_unsupported" and "too_old" in report.message
    assert "too_old_for_package" not in report.message, "the doctor's rule answers first"


def test_node_below_the_package_engines_is_refused_even_when_the_doctor_accepts_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = sources_copy(tmp_path / "console", with_modules=False)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_node(bin_dir, "v22.12.0")
    # a doctor whose floor is lower than package.json's `engines.node` (>=22.13): it accepts this node
    monkeypatch.setattr(doctor, "NODE_MIN", (22, 12))
    assert doctor._node_problem(doctor._node_version("v22.12.0")) is None
    report = run_console_check(copy, env={"PATH": str(bin_dir)})
    assert report.reason == "node_unsupported" and report.exit_code == 11
    assert "too_old_for_package" in report.message
    assert report.steps == []
    # a node at the engines floor passes this check (it then stops at the missing npm, not at node)
    fake_node(bin_dir, "v22.13.0")
    assert run_console_check(copy, env={"PATH": str(bin_dir)}).reason == "npm_missing"


def test_no_npm_is_npm_missing(tmp_path: Path) -> None:
    copy = sources_copy(tmp_path / "console", with_modules=False)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_node(bin_dir, "v22.20.0")
    report = run_console_check(copy, env={"PATH": str(bin_dir)})
    assert report.reason == "npm_missing" and report.exit_code == 12 and report.steps == []


def test_no_console_directory_is_refused(tmp_path: Path) -> None:
    report = run_console_check(tmp_path / "nowhere")
    assert report.reason == "no_console_dir" and report.exit_code == 3 and not report.ok


def test_a_failing_step_fails_the_check_and_the_later_steps_are_not_run(tmp_path: Path) -> None:
    require_toolchain()
    copy = sources_copy(tmp_path / "console", with_modules=True)
    (copy / "src" / "broken.ts").write_text("export const n: number = 'not a number';\n", encoding="utf-8")
    report = run_console_check(copy, env=no_registry_env(), timeout_s=300)
    assert not report.ok and report.reason == "check_failed" and report.exit_code == 1
    status = {s.name: s.status for s in report.steps}
    assert status == {
        "typecheck": "failed",
        "lint": "not_run",
        "test": "not_run",
        "build": "not_run",
        "check:api": "not_run",
        "dist": "not_run",
    }
    failed = report.steps[0]
    assert failed.exit_code not in (0, None) and "broken.ts" in failed.tail
    assert not (copy / "dist").exists(), "a failed check must not leave a bundle that looks built"


def test_a_report_with_a_missing_or_skipped_step_is_never_ok(tmp_path: Path) -> None:
    ran = [StepResult(n, "passed", 0.1, 0) for n in ALL_STEPS]
    assert CheckReport(tmp_path, steps=list(ran)).ok
    assert not CheckReport(tmp_path, steps=ran[:-1]).ok, "a step that did not run is not a pass"
    assert not CheckReport(tmp_path, steps=[*ran[:2], StepResult("test", "not_run"), *ran[3:]]).ok
    assert not CheckReport(tmp_path, steps=list(ran), reason="check_failed").ok
    assert not CheckReport(tmp_path).ok


def test_the_check_does_not_use_the_network_or_audit(built: tuple[Path, CheckReport]) -> None:
    # the module-scoped run above had an unreachable registry and passed; the environment it gives npm:
    from mlops_factory.console.webcheck import offline_env

    env = offline_env({"HTTPS_PROXY": "http://proxy.example:1", "PATH": "/bin"}, sys.executable)
    assert env["npm_config_offline"] == "true"
    assert env["npm_config_audit"] == "false"
    assert env["npm_config_fund"] == "false"
    assert env["npm_config_update_notifier"] == "false"
    assert env["npm_config_ignore_scripts"] == "true"
    assert "HTTPS_PROXY" not in env


# ----------------------------------------------------------------------------- S3: the bundle


def dist_of(built: tuple[Path, CheckReport]) -> Path:
    copy, report = built
    assert report.ok, "the build did not pass; see test_console_check_runs_every_step_offline_and_passes"
    return copy / "dist"


def test_built_bundle_names_no_external_origin_and_nothing_inline(built: tuple[Path, CheckReport]) -> None:
    dist = dist_of(built)
    assert validate_dist(dist) == []
    # independent of `validate_dist`: look at the files directly
    html = (dist / "index.html").read_text(encoding="utf-8")
    assert not re.search(r"<style\b", html, re.IGNORECASE)
    assert not re.search(r"\sstyle\s*=", html, re.IGNORECASE)
    assert not re.search(r"\son[a-z]+\s*=", html, re.IGNORECASE)
    scripts = re.findall(r"<script\b[^>]*>", html, re.IGNORECASE)
    assert scripts and all(" src=" in tag for tag in scripts), "an inline script would be blocked by the CSP"
    urls = re.findall(r"""(?:src|href)\s*=\s*["']([^"']+)["']""", html)
    assert urls
    assert all(u.startswith("/") and not u.startswith("//") for u in urls), urls
    hosts: set[str] = set()
    for path in dist.rglob("*"):
        if path.suffix in (".js", ".css", ".html", ".svg"):
            text = path.read_text(encoding="utf-8")
            hosts |= {
                urlparse(m).hostname or "" for m in re.findall(r"(?:https?|wss?)://[^\s\"'`)<>\\]+", text)
            }
            if path.suffix == ".css":
                assert "@import" not in text and "url(data:" not in text and "url(http" not in text
    assert hosts <= INERT_HOSTS, (
        f"the bundle names hosts other than inert text: {sorted(hosts - INERT_HOSTS)}"
    )
    for name in dist.rglob("*"):
        assert name.suffix not in (".woff", ".woff2", ".ttf", ".otf", ".eot"), "no font files"


def project(tmp_path: Path) -> tuple[Path, str]:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    paths = FactoryPaths(root)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    return root, register_actor(paths, "alice", Role.reviewer)


@pytest.fixture
def served(built: tuple[Path, CheckReport], tmp_path: Path) -> Iterator[tuple[TestClient, Path, str]]:
    dist = dist_of(built)
    root, token = project(tmp_path)
    app = create_app(root, static_dir=dist, default_routes=False)
    with TestClient(app, base_url=BASE, raise_server_exceptions=False) as client:
        yield client, dist, token


def assert_security_headers(h: Mapping[str, str]) -> None:
    assert h["content-security-policy"] == CSP
    assert "default-src 'self'" in h["content-security-policy"]
    assert "frame-ancestors 'none'" in h["content-security-policy"]
    assert h["x-content-type-options"] == "nosniff"
    assert h["x-frame-options"] == "DENY"
    assert h["referrer-policy"] == "no-referrer"
    assert not [k for k in h if k.lower().startswith("access-control-")]


def test_html_is_served_with_the_csp_and_without_a_cookie(served: tuple[TestClient, Path, str]) -> None:
    client, dist, _ = served
    for path in ("/", "/index.html"):
        response = client.get(path)
        assert response.status_code == 200, path
        assert response.headers["content-type"].startswith("text/html")
        assert_security_headers(response.headers)
        assert "set-cookie" not in response.headers
        assert response.content == (dist / "index.html").read_bytes()


def test_every_referenced_asset_is_served_same_origin_with_the_headers(
    served: tuple[TestClient, Path, str],
) -> None:
    client, dist, _ = served
    html = (dist / "index.html").read_text(encoding="utf-8")
    refs = re.findall(r"""(?:src|href)\s*=\s*["'](/[^"']+)["']""", html)
    assert any(r.endswith(".js") for r in refs) and any(r.endswith(".css") for r in refs)
    for ref in refs:
        response = client.get(ref)
        assert response.status_code == 200, ref
        assert response.content == (dist / ref.lstrip("/")).read_bytes()
        assert_security_headers(response.headers)
        if ref.endswith(".js"):
            assert "javascript" in response.headers["content-type"]
        if ref.endswith(".css"):
            assert response.headers["content-type"].startswith("text/css")


SPA_API_PROBES = (
    "/api/me",
    "/api/health/",
    "/api/nothing",
    "/api",
    "/api/",
    "/api/assets/x.js",
    "/api/index.html",
)


def test_the_spa_does_not_shadow_api_and_unknown_paths_are_not_the_index(
    served: tuple[TestClient, Path, str],
) -> None:
    client, dist, _ = served
    index = (dist / "index.html").read_bytes()
    # /api is the API, never the static index: the documented open read (/api/me, ADR-0072) answers as the
    # anonymous viewer, every other path is a JSON 404 and no path under /api serves a static file
    for path in SPA_API_PROBES:
        response = client.get(path)
        if path == "/api/me":
            assert response.status_code == 200, path
            assert response.json()["authenticated"] is False and response.json()["role"] is None
        elif path == "/api/health/":
            assert response.status_code in (307, 404, 401)
        else:
            assert response.status_code == 404, path
            assert response.json()["error"] == "not_found", path
        assert response.content != index
        assert_security_headers(response.headers)
        assert response.headers["cache-control"] == "no-store"
    # a session is still needed for what belongs to a session
    assert client.get("/api/csrf").status_code == 401


def test_the_spa_does_not_shadow_api_when_a_login_is_required(
    built: tuple[Path, CheckReport], tmp_path: Path
) -> None:
    """`--require-login` keeps the default deny of ADR-0071: every /api path is a 401 without a session."""
    dist = dist_of(built)
    root, _ = project(tmp_path)
    app = create_app(root, static_dir=dist, default_routes=False, require_login=True)
    index = (dist / "index.html").read_bytes()
    with TestClient(app, base_url=BASE, raise_server_exceptions=False) as client:
        for path in SPA_API_PROBES:
            response = client.get(path)
            if path == "/api/health/":
                assert response.status_code in (307, 404, 401)
            else:
                assert response.status_code == 401, path
                assert response.json()["error"] == "not_authenticated", path
            assert response.content != index
            assert_security_headers(response.headers)
            assert response.headers["cache-control"] == "no-store"
        assert client.get("/").status_code == 200  # the login view is part of the static files


def test_the_spa_serves_static_files_and_404s_in_the_open_default(
    served: tuple[TestClient, Path, str],
) -> None:
    client, dist, _ = served
    index = (dist / "index.html").read_bytes()
    # routes live in the URL hash, so the server needs no fallback: an unknown path is a 404 error body
    for path in ("/models", "/nothing.js", "/assets/missing.js"):
        response = client.get(path)
        assert response.status_code == 404, path
        assert response.content != index
        assert response.json()["error"] == "not_found"
        assert_security_headers(response.headers)
    # a public static GET never reaches outside the bundle
    for path in (
        "/%2e%2e/%2e%2e/pyproject.toml",
        "/..%2f..%2fpyproject.toml",
        "/assets/..%2f..%2f..%2fpyproject.toml",
    ):
        response = client.get(path)
        assert response.status_code in (400, 404), path
        assert b"mlops-factory" not in response.content


def test_unsafe_requests_and_foreign_hosts_are_refused_for_static_paths_too(
    served: tuple[TestClient, Path, str],
) -> None:
    client, _, _ = served
    assert client.post("/").status_code == 403  # no Origin
    assert client.post("/", headers={"Origin": BASE}).status_code == 401  # own Origin, no session
    assert client.post("/", headers={"Origin": "http://evil.example"}).status_code == 403
    assert client.get("/", headers={"Host": "evil.example"}).status_code == 403  # DNS rebinding
    assert client.get("/", headers={"Host": "127.0.0.1:9999"}).status_code == 403  # not the bound port
    # the guard's refusals carry the same headers
    assert_security_headers(client.get("/", headers={"Host": "evil.example"}).headers)


def test_the_login_and_csrf_contract_the_frontend_uses(served: tuple[TestClient, Path, str]) -> None:
    client, _, token = served
    own = {"Origin": BASE}
    assert client.get("/api/health").json()["status"] == "ok"
    refused = client.post("/api/session", json={"token": "wrong"}, headers=own)
    assert refused.status_code == 401 and refused.json()["error"] == "invalid_credentials"
    ok = client.post("/api/session", json={"token": token}, headers=own)
    assert ok.status_code == 200
    assert set(ok.json()) == {"actor_id", "role", "read_only", "expires_in_s", "authenticated"}
    assert ok.json()["authenticated"] is True
    cookie = ok.headers["set-cookie"]
    assert cookie.startswith("fct_console_8300="), "the cookie name the frontend README documents"
    assert "httponly" in cookie.lower() and "samesite=strict" in cookie.lower()
    assert token not in cookie and token not in ok.text
    with TestClient(client.app, base_url=BASE, raise_server_exceptions=False) as viewer:
        assert viewer.get("/api/me").json()["authenticated"] is False  # no cookie: the open, read-only viewer
    me = client.get("/api/me")
    assert me.status_code == 200 and me.json()["actor_id"] == "alice" and me.json()["authenticated"] is True
    csrf = client.get("/api/csrf").json()
    assert csrf["header"] == "X-CSRF-Token" and len(csrf["csrf"]) == 43
    # an unsafe call without the header is refused with the code the frontend shows
    no_header = client.delete("/api/session", headers=own)
    assert no_header.status_code == 403 and no_header.json()["error"] == "csrf_invalid"
    out = client.delete("/api/session", headers={**own, csrf["header"]: csrf["csrf"]})
    assert out.status_code == 200
    # signed out: not a 401 but the open, read-only viewer (ADR-0072); the CSRF value belongs to a session
    after = client.get("/api/me")
    assert after.status_code == 200 and after.json()["authenticated"] is False
    assert after.json()["role"] is None and after.json()["read_only"] is True
    assert client.get("/api/csrf").status_code == 401
    # the static files stay public after sign out
    assert client.get("/").status_code == 200


# ----------------------------------------------------------------------------- the bundle scan itself


GOOD_HTML = (
    '<!doctype html><html><head><script type="module" src="/a.js"></script></head><body></body></html>'
)


def write_dist(directory: Path, files: dict[str, str]) -> Path:
    directory.mkdir(parents=True)
    for name, text in files.items():
        (directory / name).write_text(text, encoding="utf-8")
    return directory


@pytest.mark.parametrize(
    ("files", "expected"),
    [
        ({"index.html": "<script>alert(1)</script>"}, "inline <script>"),
        ({"index.html": '<script src="https://cdn.example/x.js"></script>'}, "not a path of this origin"),
        ({"index.html": '<script src="//cdn.example/x.js"></script>'}, "not a path of this origin"),
        ({"index.html": GOOD_HTML + "<style>a{}</style>", "a.js": ""}, "inline <style>"),
        ({"index.html": GOOD_HTML + '<div style="color:red"></div>', "a.js": ""}, "style= attribute"),
        ({"index.html": GOOD_HTML + '<div onclick="x()"></div>', "a.js": ""}, "event handler"),
        ({"index.html": GOOD_HTML + '<iframe src="/a.js"></iframe>', "a.js": ""}, "<iframe>"),
        ({"index.html": GOOD_HTML + '<link rel="preconnect" href="/x">', "a.js": ""}, "contacts an origin"),
        ({"index.html": GOOD_HTML}, "is not in the bundle"),
        ({"index.html": GOOD_HTML, "a.js": 'fetch("https://api.example.com/v1")'}, "external URL"),
        ({"index.html": GOOD_HTML, "a.js": 'new Worker("wss://x.example/ws")'}, "external URL"),
        ({"index.html": GOOD_HTML, "a.js": "eval('1')"}, "eval("),
        ({"index.html": GOOD_HTML, "a.js": "new Function('return 1')"}, "new Function("),
        ({"index.html": GOOD_HTML, "a.js": "", "s.css": "@import 'x.css';"}, "@import"),
        (
            {"index.html": GOOD_HTML, "a.js": "", "s.css": "a{background:url(data:image/png;base64,AA)}"},
            "absolute or inline",
        ),
        (
            {"index.html": GOOD_HTML, "a.js": "", "s.css": "a{background:url(https://x.example/i.png)}"},
            "absolute or inline",
        ),
        (
            {"index.html": GOOD_HTML, "a.js": "", "i.svg": "<svg><script>1</script></svg>"},
            "<script> in an SVG",
        ),
    ],
)
def test_validate_dist_rejects_what_the_csp_would_block(
    tmp_path: Path, files: dict[str, str], expected: str
) -> None:
    problems = validate_dist(write_dist(tmp_path / "dist", files))
    assert any(expected in p for p in problems), problems


def test_validate_dist_accepts_a_clean_bundle_and_reports_missing_ones(tmp_path: Path) -> None:
    clean = write_dist(
        tmp_path / "dist",
        {"index.html": GOOD_HTML, "a.js": 'const ns = "http://www.w3.org/2000/svg"; fetch("/api/me");'},
    )
    assert validate_dist(clean) == []
    assert validate_dist(tmp_path / "absent") != []
    empty = tmp_path / "empty"
    empty.mkdir()
    assert validate_dist(empty) == ["index.html is missing"]


# ----------------------------------------------------------------------------- the scan: crafted bundles


def js_dist(directory: Path, js: str, **extra: str) -> Path:
    return write_dist(directory, {"index.html": GOOD_HTML, "a.js": js, **extra})


CRAFTED: list[tuple[str, dict[str, str], str]] = [
    # protocol-relative hosts: a domain, a multi-label domain, an IP, localhost, in js, css and html
    ("js import //", {"a.js": 'import("//cdn.evil.io/x.js")'}, "protocol-relative"),
    ("js fetch //ip", {"a.js": 'fetch("//1.2.3.4/x")'}, "protocol-relative"),
    ("js //localhost", {"a.js": 'fetch("//localhost/x")'}, "protocol-relative"),
    ("js backslashes", {"a.js": 'fetch("\\\\cdn.evil.io/x")'}, "protocol-relative"),
    ("css url(//)", {"a.js": "", "s.css": "a{background:url(//cdn.evil.io/a.png)}"}, "protocol-relative"),
    (
        "css bare //",
        {"a.js": "", "s.css": "@font-face{src:url( //f.example.com/f.woff )}"},
        "protocol-relative",
    ),
    ("html img //", {"index.html": GOOD_HTML + '<img src="//cdn.evil.io/a.png">'}, "not a path"),
    ("html src backslash", {"index.html": GOOD_HTML + '<img src="\\\\cdn.evil.io/a.png">'}, "not a path"),
    ("html tab in scheme", {"index.html": GOOD_HTML + '<img src="ht\ttps://e.io/a.png">'}, "not a path"),
    ("html text //", {"index.html": GOOD_HTML + "<!-- //cdn.evil.io/x -->"}, "protocol-relative"),
    # inert allowlist bypasses: the entry must match scheme, exact host and a path with a boundary
    ("localhost suffix", {"a.js": 'x("http://localhost.evil.io")'}, "external URL"),
    ("localhost port", {"a.js": 'x("http://localhost:1234/x")'}, "external URL"),
    ("localhost path", {"a.js": 'x("http://localhost/steal")'}, "external URL"),
    ("w3 prefix glue", {"a.js": 'x("http://www.w3.org/1999/xlinkevil")'}, "external URL"),
    ("w3 host suffix", {"a.js": 'x("http://www.w3.org.evil.io/2000/svg")'}, "external URL"),
    ("w3 wrong scheme", {"a.js": 'x("https://www.w3.org/2000/svg")'}, "external URL"),
    ("react host suffix", {"a.js": 'x("https://react.dev.evil.io/errors/")'}, "external URL"),
    ("react userinfo", {"a.js": 'x("https://user@react.dev/errors/")'}, "external URL"),
    ("react other path", {"a.js": 'x("https://react.dev/other")'}, "external URL"),
    ("react query", {"a.js": 'x("https://react.dev/errors/?x=1")'}, "external URL"),
    ("router other path", {"a.js": 'x("https://reactrouter.com/steal")'}, "external URL"),
    ("singlefetch host", {"a.js": 'x("server://singlefetch.evil.io/")'}, "external URL"),
    # schemes in any case, data and blob loads, workers, sockets, service workers
    ("HTTPS upper", {"a.js": 'fetch("HTTPS://evil.example/x")'}, "external URL"),
    ("mixed case", {"a.js": 'fetch("hTtP://evil.example/x")'}, "external URL"),
    ("ws", {"a.js": 'x("WSS://evil.example/s")'}, "external URL"),
    ("import data", {"a.js": 'import("data:text/javascript,alert(1)")'}, "data or blob URL"),
    ("import DATA upper", {"a.js": 'import("DATA:text/javascript;base64,AA")'}, "data or blob URL"),
    ("worker blob url", {"a.js": 'new Worker("blob:https://e.io/1")'}, "external URL"),
    ("blob only", {"a.js": 'x = "blob:abc-123"'}, "data or blob URL"),
    ("blob worker", {"a.js": 'new Worker(URL.createObjectURL(new Blob(["x"])))'}, "createObjectURL"),
    ("shared worker", {"a.js": 'new SharedWorker("/w.js")'}, "SharedWorker"),
    ("websocket", {"a.js": 'new WebSocket("/s")'}, "WebSocket"),
    ("beacon", {"a.js": 'navigator.sendBeacon("/b")'}, "sendBeacon"),
    ("wasm in js", {"a.js": "WebAssembly.instantiate(x)"}, "WebAssembly"),
    ("new URL external base", {"a.js": 'new URL("x", "https://evil.example")'}, "external URL"),
    ("new URL // base", {"a.js": 'new URL("x", "//evil.example")'}, "protocol-relative"),
    ("service worker register", {"a.js": 'navigator.serviceWorker.register("/s.js")'}, "serviceWorker"),
    ("service worker file", {"sw.js": "self.skipWaiting()"}, "service worker"),
    ("service worker file 2", {"service-worker.js": "1"}, "service worker"),
    ("importScripts", {"a.js": 'importScripts("/x.js")'}, "importScripts"),
    # file types the console does not ship
    ("webmanifest", {"m.webmanifest": "{}"}, "not allowed in the bundle"),
    ("manifest json", {"manifest.json": "{}"}, "not allowed in the bundle"),
    ("wasm file", {"m.wasm": "asm"}, "not allowed in the bundle"),
    ("source map", {"a.js.map": "{}"}, "not allowed in the bundle"),
    ("font file", {"f.woff2": "x"}, "not allowed in the bundle"),
    ("manifest link", {"index.html": GOOD_HTML + '<link rel="manifest" href="/a.js">'}, "manifest"),
    ("http-equiv", {"index.html": GOOD_HTML + '<meta http-equiv="Set-Cookie" content="x">'}, "http-equiv"),
    # svg
    ("svg onload", {"i.svg": '<svg onload="x()"></svg>'}, "event handler"),
    ("svg style import", {"i.svg": "<svg><style>@import url(x.css);</style></svg>"}, "@import"),
    ("svg style url", {"i.svg": "<svg><style>a{fill:url(https://e.io/a)}</style></svg>"}, "external URL"),
    ("svg foreignObject", {"i.svg": "<svg><foreignObject/></svg>"}, "foreignObject"),
    ("svg external href", {"i.svg": '<svg><use href="//e.io/a.svg#x"/></svg>'}, "references"),
    ("svg xmlns evil", {"i.svg": '<svg xmlns="http://www.w3.org/2000/svg.evil.io"/>'}, "external URL"),
]


@pytest.mark.parametrize(("label", "files", "expected"), CRAFTED, ids=[c[0] for c in CRAFTED])
def test_crafted_bundles_each_fail_validation(
    tmp_path: Path, label: str, files: dict[str, str], expected: str
) -> None:
    base = {"index.html": GOOD_HTML, "a.js": ""}
    problems = validate_dist(write_dist(tmp_path / "dist", {**base, **files}))
    assert any(expected in p for p in problems), f"{label}: {problems}"


def test_the_inert_entries_alone_are_accepted_and_the_real_bundle_passes(
    tmp_path: Path, built: tuple[Path, CheckReport]
) -> None:
    inert = (
        'const a = "http://www.w3.org/2000/svg", b = "http://www.w3.org/1999/xlink";'
        'const c = "https://react.dev/errors/418", d = "http://localhost", e = "server://singlefetch/";'
        'const f = "https://reactrouter.com/en/main/routers/picking-a-router.";'
        'const g = "http://www.w3.org/XML/1998/namespace", h = `data:`, i = `javascript:`, j = {data: 1};'
    )
    assert validate_dist(js_dist(tmp_path / "dist", inert)) == []
    # the real, built bundle: nothing flagged (this is the negative control of the cases above)
    assert validate_dist(dist_of(built)) == []


# ----------------------------------------------------------------------------- process groups


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def wait_gone(pids: list[int], seconds: float = 8.0) -> list[int]:
    deadline = time.monotonic() + seconds
    left = [p for p in pids if alive(p)]
    while left and time.monotonic() < deadline:
        time.sleep(0.1)
        left = [p for p in left if alive(p)]
    return left


HANG = """\
import { spawn } from "node:child_process";
import { writeFileSync } from "node:fs";
const sleeper = spawn("sleep", ["300"], { stdio: "ignore" });
const nested = spawn(process.execPath, ["-e", "setInterval(() => {}, 1000)"], { stdio: "ignore" });
writeFileSync("pids.json", JSON.stringify([process.pid, sleeper.pid, nested.pid]));
setInterval(() => {}, 1000);
"""


def test_a_hanging_step_is_stopped_with_every_descendant(tmp_path: Path) -> None:
    require_toolchain()
    copy = sources_copy(tmp_path / "console", with_modules=True)
    package = json.loads((copy / "package.json").read_text(encoding="utf-8"))
    package["scripts"]["typecheck"] = "node hang.mjs"
    (copy / "package.json").write_text(json.dumps(package, indent=2), encoding="utf-8")
    (copy / "hang.mjs").write_text(HANG, encoding="utf-8")
    pids: list[int] = []
    try:
        started = time.monotonic()
        report = run_console_check(copy, env=no_registry_env(), timeout_s=3)
        elapsed = time.monotonic() - started
        pids = json.loads((copy / "pids.json").read_text(encoding="utf-8"))
        assert len(pids) == 3 and all(isinstance(p, int) for p in pids)
        assert not report.ok and report.reason == "check_failed" and report.exit_code == 1
        first = report.steps[0]
        assert first.name == "typecheck" and first.status == "failed" and first.exit_code is None
        assert "timed out after 3s" in first.tail
        assert [s.status for s in report.steps[1:]] == ["not_run"] * 5
        assert elapsed < 30, "the timeout must stop the step, not wait for the children"
        left = wait_gone(pids)
        assert left == [], f"descendants of the step are still running: {left}"
    finally:
        for pid in pids:
            if alive(pid):
                os.kill(pid, 9)


def test_an_interrupt_stops_the_whole_group_and_is_not_swallowed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pidfile = tmp_path / "child.pid"

    def interrupted(self: subprocess.Popen[str], *args: object, **kwargs: object) -> tuple[str, str]:
        for _ in range(100):
            if pidfile.exists() and pidfile.read_text(encoding="utf-8").strip():
                break
            time.sleep(0.05)
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess.Popen, "communicate", interrupted)
    argv = ["sh", "-c", f"sleep 300 & echo $! > {pidfile}; wait"]
    with pytest.raises(KeyboardInterrupt):
        run_in_group(argv, cwd=None, env=os.environ, timeout_s=60)
    child = int(pidfile.read_text(encoding="utf-8").strip())
    try:
        assert wait_gone([child]) == [], "the child of the interrupted step is still running"
    finally:
        if alive(child):
            os.kill(child, 9)


def test_a_step_that_leaves_a_child_behind_does_not_leak_it(tmp_path: Path) -> None:
    pidfile = tmp_path / "bg.pid"
    argv = ["sh", "-c", f"sleep 300 >/dev/null 2>&1 & echo $! > {pidfile}; echo done"]
    run = run_in_group(argv, cwd=None, env=os.environ, timeout_s=60)
    assert run.returncode == 0 and "done" in run.output and not run.timed_out
    child = int(pidfile.read_text(encoding="utf-8").strip())
    try:
        assert wait_gone([child]) == [], "a background child survived the step"
    finally:
        if alive(child):
            os.kill(child, 9)


# ----------------------------------------------------------------------------- node_modules against the lock


def hidden_lock() -> dict[str, dict[str, dict[str, object]]]:
    require_toolchain()
    data = json.loads((CONSOLE / "node_modules" / ".package-lock.json").read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data  # type: ignore[no-any-return]


def fake_install(copy: Path, hidden: dict[str, dict[str, dict[str, object]]]) -> None:
    modules = copy / "node_modules"
    (modules / ".bin").mkdir(parents=True)
    (modules / ".package-lock.json").write_text(json.dumps(hidden), encoding="utf-8")


def test_the_real_installation_matches_the_lock() -> None:
    require_toolchain()
    assert lock_differences(CONSOLE) == []


def bump_version(packages: dict[str, dict[str, object]]) -> None:
    packages["node_modules/react"]["version"] = "19.0.0"


def drop_package(packages: dict[str, dict[str, object]]) -> None:
    del packages["node_modules/react-dom"]


def change_integrity(packages: dict[str, dict[str, object]]) -> None:
    packages["node_modules/vite"]["integrity"] = "sha512-AAAA"


def add_extra(packages: dict[str, dict[str, object]]) -> None:
    packages["node_modules/left-pad"] = {"version": "1.3.0"}


@pytest.mark.parametrize(
    ("mutate", "expected"),
    [
        (bump_version, "node_modules/react: installed 19.0.0"),
        (drop_package, "node_modules/react-dom is not installed"),
        (change_integrity, "node_modules/vite: installed integrity differs"),
        (add_extra, "node_modules/left-pad is installed but not in the lock"),
    ],
)
def test_stale_node_modules_is_refused_before_any_step(tmp_path: Path, mutate: object, expected: str) -> None:
    copy = sources_copy(tmp_path / "console", with_modules=False)
    hidden = json.loads(json.dumps(hidden_lock()))
    assert callable(mutate)
    mutate(hidden["packages"])
    fake_install(copy, hidden)
    report = run_console_check(copy, env=no_registry_env())
    assert report.reason == "console_deps_stale" and report.exit_code == 14 and not report.ok
    assert report.steps == [], "no step may run on a stale installation"
    assert expected in report.message and "make console-setup" in report.message


def test_an_optional_platform_package_may_be_absent(tmp_path: Path) -> None:
    copy = sources_copy(tmp_path / "console", with_modules=False)
    hidden = json.loads(json.dumps(hidden_lock()))
    optional = [k for k, v in hidden["packages"].items() if v.get("optional") or v.get("os") or v.get("cpu")]
    assert optional, "the lock has platform-specific optional packages (rolldown bindings, fsevents)"
    for key in optional:
        del hidden["packages"][key]
    fake_install(copy, hidden)
    assert lock_differences(copy) == []


def test_package_json_that_disagrees_with_the_lock_is_stale(tmp_path: Path) -> None:
    copy = sources_copy(tmp_path / "console", with_modules=False)
    fake_install(copy, hidden_lock())
    package = json.loads((copy / "package.json").read_text(encoding="utf-8"))
    package["dependencies"]["react"] = "19.0.0"
    (copy / "package.json").write_text(json.dumps(package), encoding="utf-8")
    report = run_console_check(copy, env=no_registry_env())
    assert report.reason == "console_deps_stale" and "disagree on dependencies" in report.message


@pytest.mark.parametrize("version", ["9.9.0", "nonsense"])
def test_an_unsupported_npm_is_refused(tmp_path: Path, version: str) -> None:
    require_toolchain()
    copy = sources_copy(tmp_path / "console", with_modules=True)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_node(bin_dir, "v22.20.0")
    npm = bin_dir / "npm"
    npm.write_text(f"#!/bin/sh\necho {version}\n", encoding="utf-8")
    npm.chmod(npm.stat().st_mode | stat.S_IXUSR)
    report = run_console_check(copy, env={"PATH": str(bin_dir)})
    assert report.reason == "npm_unsupported" and report.exit_code == 15
    assert report.steps == [] and not report.ok


# ----------------------------------------------------------------------------- caching of what is served


def test_html_and_unhashed_files_are_no_store_and_hashed_assets_stay_cacheable(
    served: tuple[TestClient, Path, str],
) -> None:
    client, dist, _ = served
    for path in ("/", "/index.html", "/favicon.svg"):
        response = client.get(path)
        assert response.status_code == 200, path
        assert response.headers["cache-control"] == "no-store", path
        assert_security_headers(response.headers)
    html = (dist / "index.html").read_text(encoding="utf-8")
    refs = re.findall(r"""(?:src|href)\s*=\s*["'](/assets/[^"']+)["']""", html)
    assert refs
    for ref in refs:
        response = client.get(ref)
        assert response.status_code == 200
        assert response.headers.get("cache-control") != "no-store", "content-hashed files may be cached"
        assert response.headers.get("etag"), "and revalidated by ETag"
        assert_security_headers(response.headers)
        revalidated = client.get(ref, headers={"If-None-Match": response.headers["etag"]})
        assert revalidated.status_code == 304
    # errors and the API are never cached, with or without the static mount
    assert client.get("/assets/missing.js").headers["cache-control"] == "no-store"
    assert client.get("/nothing").headers["cache-control"] == "no-store"
    assert client.get("/api/me").headers["cache-control"] == "no-store"
