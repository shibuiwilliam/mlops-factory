"""Y03-S2 and the supply-chain half of Y03-S3: the frontend scaffold, its pins and its typed client.

S2: the generated client (`console/src/api/generated/schema.d.ts`) and the OpenAPI snapshot it came from
equal what the backend produces now; a changed API schema makes the drift check fail, and, once the client is
regenerated from it, the type check fail (the screens use fields the schema no longer has).
S3 (supply chain): every dependency is pinned to an exact version, `package-lock.json` holds an integrity
hash for every package, no install script can run (`.npmrc`), the engines range follows the doctor's rule,
the unit tests exclude the real-browser specs, and `console/AUDIT.md` records an audit with its facts.

These tests need Node, npm and `console/node_modules` (`make console-setup`). Without them they FAIL with
that message: they never skip, so a missing toolchain is not read as a pass. They run npm offline, on copies
of `console/` in a temp dir; the repository's `console/` is never modified.

I04 (ADR-0078 decision 2): the lint fragments are linted together in one copy, once per pytest session,
and each fragment's test reads only its own file's errors; the Vitest exclusion is checked with one
filtered run instead of the whole suite twice (`tests/unit/test_i04_lint_batching.py` checks both).
"""

from __future__ import annotations

import copy
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pytest
from filelock import FileLock

from mlops_factory.console.app import dump_openapi, openapi_document
from mlops_factory.console.webcheck import offline_env
from mlops_factory.doctor import NODE_MIN, NODE_SUPPORTED_MAJORS

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
EXACT = re.compile(r"^\d+\.\d+\.\d+$")
LIFECYCLE = ("preinstall", "install", "postinstall", "prepare", "prepublish", "prepack", "postpack")
# packages whose own install script exists in the lock; `ignore-scripts=true` means it never runs
# (fsevents is an optional macOS file-watching addon; vite falls back without it)
INSTALL_SCRIPT_ALLOWLIST = {"node_modules/fsevents"}


def require_toolchain() -> None:
    """Fail (never skip) with an explicit message when Node, npm or the installed packages are absent."""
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


@pytest.fixture
def toolchain() -> None:
    require_toolchain()


def package() -> dict[str, Any]:
    data = json.loads((CONSOLE / "package.json").read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def lock() -> dict[str, Any]:
    data = json.loads((CONSOLE / "package-lock.json").read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def make_copy(dest: Path) -> Path:
    """A copy of the console sources (no node_modules, no dist) that uses the installed packages."""
    shutil.copytree(CONSOLE, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


@pytest.fixture
def console_copy(tmp_path: Path, toolchain: None) -> Iterator[Path]:
    yield make_copy(tmp_path / "console")


def npm(cwd: Path, *args: str, extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = offline_env(os.environ, sys.executable)
    env.update(extra_env or {})
    return subprocess.run(
        ["npm", *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=240, check=False
    )


def node(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["node", *args],
        cwd=cwd,
        env=offline_env(os.environ, sys.executable),
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )


# ----------------------------------------------------------------------------- the toolchain is there


def test_toolchain_is_present_or_the_test_fails_loudly(toolchain: None) -> None:
    out = subprocess.run(["node", "--version"], capture_output=True, text=True, check=True).stdout.strip()
    assert out.startswith("v")


# ----------------------------------------------------------------------------- pins and lockfile


def test_every_dependency_is_pinned_to_an_exact_version() -> None:
    pkg = package()
    deps = {**pkg["dependencies"], **pkg["devDependencies"]}
    assert deps, "package.json declares no dependency"
    loose = {n: v for n, v in deps.items() if not EXACT.fullmatch(v)}
    assert not loose, f"dependencies must be exact versions (no ^ ~ * ranges): {loose}"
    assert "optionalDependencies" not in pkg and "peerDependencies" not in pkg
    for name in (
        "react",
        "react-dom",
        "react-router",
        "@tanstack/react-query",
        "vite",
        "vitest",
        "typescript",
        "eslint",
        "typescript-eslint",
        "openapi-typescript",
        "jsdom",
        "@testing-library/react",
    ):
        assert name in deps, f"{name} is part of the console stack (ADR-0071)"


def test_lockfile_matches_package_json_and_hashes_every_package() -> None:
    pkg, lk = package(), lock()
    assert lk["lockfileVersion"] == 3
    root = lk["packages"][""]
    assert root["dependencies"] == pkg["dependencies"]
    assert root["devDependencies"] == pkg["devDependencies"]
    entries = {k: v for k, v in lk["packages"].items() if k}
    assert len(entries) > 100
    missing = sorted(k for k, v in entries.items() if not v.get("link") and "integrity" not in v)
    assert not missing, f"lock entries without an integrity hash: {missing[:5]}"
    bad = [k for k, v in entries.items() if "integrity" in v and not v["integrity"].startswith("sha512-")]
    assert not bad, f"integrity must be sha512: {bad[:5]}"
    foreign = sorted(
        k
        for k, v in entries.items()
        if "resolved" in v and not v["resolved"].startswith("https://registry.npmjs.org/")
    )
    assert not foreign, f"packages resolved outside the npm registry (git, http, file): {foreign[:5]}"
    for name, version in {**pkg["dependencies"], **pkg["devDependencies"]}.items():
        assert entries[f"node_modules/{name}"]["version"] == version, f"{name}: lock and package.json differ"


def test_no_install_script_can_run() -> None:
    pkg = package()
    own = [s for s in LIFECYCLE if s in pkg.get("scripts", {})]
    assert not own, f"the console's package.json must not define lifecycle scripts: {own}"
    npmrc = {
        line.split("=", 1)[0].strip(): line.split("=", 1)[1].strip()
        for line in (CONSOLE / ".npmrc").read_text(encoding="utf-8").splitlines()
        if "=" in line and not line.lstrip().startswith("#")
    }
    assert npmrc.get("registry") == "https://registry.npmjs.org/", "the registry is pinned, not inherited"
    assert npmrc.get("ignore-scripts") == "true"
    assert npmrc.get("save-exact") == "true"
    assert npmrc.get("engine-strict") == "true"
    with_scripts = {k for k, v in lock()["packages"].items() if v.get("hasInstallScript")}
    assert with_scripts <= INSTALL_SCRIPT_ALLOWLIST, (
        f"a new dependency has an install script (it would not run, but review it): "
        f"{sorted(with_scripts - INSTALL_SCRIPT_ALLOWLIST)}"
    )


def test_engines_follow_the_doctor_rule() -> None:
    engines = package()["engines"]["node"]
    match = re.fullmatch(r">=(\d+)\.(\d+)\.\d+ <(\d+)", engines)
    assert match, f"engines.node must be '>=A.B.C <N': {engines!r}"
    major, minor, upper = (int(g) for g in match.groups())
    assert (major, minor) >= NODE_MIN, "engines must not allow a node the doctor refuses"
    assert major == min(NODE_SUPPORTED_MAJORS)
    assert upper == max(NODE_SUPPORTED_MAJORS) + 1
    nvm = (CONSOLE / ".nvmrc").read_text(encoding="utf-8").strip().lstrip("v")
    assert int(nvm.split(".")[0]) in NODE_SUPPORTED_MAJORS


def test_scripts_exist_and_unit_tests_exclude_the_real_browser_specs() -> None:
    scripts = package()["scripts"]
    for name in ("typecheck", "lint", "test", "build", "gen:api", "check:api", "audit"):
        assert name in scripts, f"missing npm script {name}"
    assert scripts["test"] == "vitest run"
    # the application, then the real-browser specs in e2e/ (their own tsconfig; Y07)
    assert scripts["typecheck"] == "tsc --noEmit && tsc --noEmit -p e2e"


def test_vitest_does_not_pick_up_playwright_specs(console_copy: Path, tmp_path: Path) -> None:
    # a spec in e2e/ that would fail if it ran: the unit-test run must not touch it (since Y07 e2e/ exists
    # already, with the real Playwright specs; they must not run in Vitest either, so the directory is kept).
    # I04: one `npm run test` (the `vitest run` script) with two file filters, `src/failing.test.ts` and
    # `e2e/`, instead of the whole suite twice. A filter selects only among the files the config includes and
    # does not exclude, so every spec in e2e/ that the config let through would run here and be reported; and
    # the unit test that fails must make the run fail (the exclusion does not hide failures). The whole suite
    # passing is the console check's step (`test`), not this test's.
    e2e = console_copy / "e2e"
    assert (e2e / "playwright.config.ts").is_file(), "the copy lacks the Playwright specs"
    (e2e / "smoke.spec.ts").write_text(
        'import { test } from "vitest";\n'
        'test("browser only", () => { throw new Error("e2e ran in vitest"); });\n',
        encoding="utf-8",
    )
    (console_copy / "src" / "failing.test.ts").write_text(
        'import { expect, it } from "vitest";\nit("fails", () => { expect(1).toBe(2); });\n',
        encoding="utf-8",
    )
    specs = sorted(p.name for p in e2e.glob("*.spec.ts"))
    assert "smoke.spec.ts" in specs and len(specs) > 1, (
        f"the e2e filter must have real specs to match: {specs}"
    )
    out = tmp_path / "vitest-report.json"
    run = npm(
        console_copy,
        "run",
        "test",
        "--",
        "--reporter=json",
        f"--outputFile={out}",
        "src/failing.test.ts",
        "e2e/",
    )
    assert out.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-800:]}"
    text = out.read_text(encoding="utf-8")
    root = console_copy.resolve()
    ran = {
        Path(r["name"]).resolve().relative_to(root).as_posix(): r["status"]
        for r in json.loads(text)["testResults"]
    }
    assert ran == {"src/failing.test.ts": "failed"}, (
        f"vitest ran other files than the failing unit test: {ran}"
    )
    assert run.returncode != 0, "a failing unit test must fail the run"
    assert "e2e ran in vitest" not in run.stdout + run.stderr + text


# ----------------------------------------------------------------------------- S2: the typed client and drift


def backend_openapi() -> str:
    return dump_openapi(openapi_document())


def test_openapi_snapshot_equals_the_backend_document() -> None:
    committed = (CONSOLE / "openapi.json").read_text(encoding="utf-8")
    assert committed == backend_openapi(), (
        "console/openapi.json differs from the backend: run `npm run gen:api` in console/ and commit it"
    )


def test_generated_client_is_in_sync_with_a_fresh_openapi(console_copy: Path, tmp_path: Path) -> None:
    fresh = tmp_path / "fresh-openapi.json"
    fresh.write_text(backend_openapi(), encoding="utf-8")
    run = node(console_copy, "scripts/api.mjs", "check", "--openapi", str(fresh))
    assert run.returncode == 0, run.stderr
    assert "matches" in run.stdout
    # the same through the npm script, asking the Python backend itself (what `console-check` does)
    assert npm(console_copy, "run", "check:api").returncode == 0


def schema_with_renamed_field(doc_text: str) -> str:
    doc = json.loads(doc_text)
    changed = copy.deepcopy(doc)
    props = changed["components"]["schemas"]["MeResponse"]["properties"]
    props["actor_ident"] = props.pop("actor_id")
    required = changed["components"]["schemas"]["MeResponse"]["required"]
    required[required.index("actor_id")] = "actor_ident"
    assert changed != doc
    return json.dumps(changed, indent=2, sort_keys=True) + "\n"


def test_changing_the_api_schema_fails_the_drift_check(console_copy: Path, tmp_path: Path) -> None:
    changed = tmp_path / "changed-openapi.json"
    changed.write_text(schema_with_renamed_field(backend_openapi()), encoding="utf-8")
    run = node(console_copy, "scripts/api.mjs", "check", "--openapi", str(changed))
    assert run.returncode == 1
    assert "drift" in run.stderr
    assert "openapi.json differs" in run.stderr
    assert "schema.d.ts differs" in run.stderr
    # the repository's own files were not touched by the check
    assert (CONSOLE / "openapi.json").read_text(encoding="utf-8") == backend_openapi()


def test_changing_the_api_schema_fails_the_type_check_after_regeneration(
    console_copy: Path, tmp_path: Path
) -> None:
    assert npm(console_copy, "run", "typecheck").returncode == 0, "the copy must type check before the change"
    changed = tmp_path / "changed-openapi.json"
    changed.write_text(schema_with_renamed_field(backend_openapi()), encoding="utf-8")
    regen = node(console_copy, "scripts/api.mjs", "gen", "--openapi", str(changed))
    assert regen.returncode == 0, regen.stderr
    assert "actor_ident" in (console_copy / "src/api/generated/schema.d.ts").read_text(encoding="utf-8")
    run = npm(console_copy, "run", "typecheck")
    assert run.returncode != 0
    assert "actor_id" in run.stdout + run.stderr, "the error must point at the screen that uses the old field"


def test_a_hand_edited_generated_file_fails_the_drift_check(console_copy: Path, tmp_path: Path) -> None:
    target = console_copy / "src/api/generated/schema.d.ts"
    target.write_text(
        target.read_text(encoding="utf-8") + "\nexport type Edited = string;\n", encoding="utf-8"
    )
    fresh = tmp_path / "fresh-openapi.json"
    fresh.write_text(backend_openapi(), encoding="utf-8")
    run = node(console_copy, "scripts/api.mjs", "check", "--openapi", str(fresh))
    assert run.returncode == 1
    assert "schema.d.ts differs" in run.stderr
    assert "openapi.json differs" not in run.stderr


def test_the_client_uses_only_routes_the_schema_has(console_copy: Path) -> None:
    # a call to a path the OpenAPI document does not have is a type error, not a runtime surprise
    (console_copy / "src" / "bad_path.ts").write_text(
        'import type { paths } from "./api/generated/schema";\n'
        'export const p: keyof paths = "/api/not-a-route";\n',
        encoding="utf-8",
    )
    run = npm(console_copy, "run", "typecheck")
    assert run.returncode != 0
    assert "bad_path.ts" in run.stdout + run.stderr


# ----------------------------------------------------------------------------- CSP-compatible source (lint)


# I04 (ADR-0078 decision 2): every fragment goes into its own file of ONE copy (`src/lint_bad_NN.tsx`, NN =
# its index here) next to a clean control (`src/lint_clean.tsx`), and `npm run lint` (eslint over the whole
# copy) runs once per pytest session with the JSON formatter. Each parametrised test then reads the errors of
# ITS file only: a fragment that lints clean fails its own test, and a rule message on another file does not
# count. The parametrisation (and so every node id) is the one before I04.
LINT_SNIPPETS: list[tuple[str, str]] = [
    ("export const A = () => <div style={{ color: 'red' }} />;", "style"),
    ("export const B = () => <div dangerouslySetInnerHTML={{ __html: 'x' }} />;", "raw HTML"),
    ("export const t = (): string | null => window.localStorage.getItem('token');", "never stored"),
    ("export const t = (): string => document.cookie;", "document.cookie"),
    ("export const t = (): void => { document['cookie'] = 'a=b'; };", "document.cookie"),
    ("export const t = (): unknown => indexedDB;", "never stored"),
    ("export const t = (): unknown => globalThis.indexedDB;", "never stored"),
    ("export const t = (): unknown => globalThis.sessionStorage;", "never stored"),
    ("export const t = (): unknown => window['localStorage'];", "computed access"),
    ("export const t = (): unknown => window[`sessionStorage`];", "computed access"),
    ("export const { localStorage: store } = window;", "never stored"),
    ("export const t = (): string => window.name;", "window.name"),
    ("export const t = (): void => { window['name'] = 'x'; };", "window.name"),
]
# the must-pass control: typed, exported, touching no forbidden API (a rule that flags it is over-broad)
LINT_CLEAN = "src/lint_clean.tsx"
LINT_CLEAN_SOURCE = "export const clean = (n: number): number => n + 1;\n"
LINT_WAIT_S = 270.0  # below the 300 s pytest-timeout: a waiter's lock gives up with its own message first


def lint_fragment_file(index: int) -> str:
    """The copy-relative path of fragment `index` of `LINT_SNIPPETS`."""
    return f"src/lint_bad_{index:02d}.tsx"


def lint_messages(results: list[dict[str, Any]], root: Path) -> dict[str, list[dict[str, Any]]]:
    """eslint's JSON results as {copy-relative path: [{severity, rule, message}]}, for every linted file."""
    base = root.resolve()
    return {
        Path(r["filePath"]).resolve().relative_to(base).as_posix(): [
            {"severity": m.get("severity"), "rule": m.get("ruleId"), "message": m.get("message", "")}
            for m in r["messages"]
        ]
        for r in results
    }


def assert_lint_batch_sane(report: dict[str, Any]) -> None:
    """The batch run linted the whole copy (not only the fragments), failed, and accepted the clean
    control."""
    files = report["files"]
    assert report["exit_code"] not in (0, None), f"lint exited {report['exit_code']} on the fragments"
    assert LINT_CLEAN in files, "the clean control was not linted"
    assert files[LINT_CLEAN] == [], (
        f"lint flags the clean control (a rule is over-broad): {files[LINT_CLEAN]}"
    )
    assert "src/App.tsx" in files and len(files) > len(LINT_SNIPPETS) + 1, "lint did not cover the whole copy"


def assert_lint_rejects(report: dict[str, Any], rel: str, rule: str) -> None:
    """`rel` has at least one error, and one of ITS errors names `rule` (another file's messages never
    count)."""
    assert report["exit_code"] not in (0, None), "lint must reject this source"
    assert rel in report["files"], f"lint did not report on {rel}"
    errors = [m["message"] for m in report["files"][rel] if m["severity"] == 2]
    assert errors, f"lint must reject {rel}"
    assert any(rule in message for message in errors), f"{rel}: no error names {rule!r}: {errors}"


def run_lint_batch(work: Path) -> dict[str, Any]:
    """Write every fragment and the clean control into one copy and lint it once (JSON report)."""
    copy = make_copy(work / "console")
    for index, (snippet, _rule) in enumerate(LINT_SNIPPETS):
        (copy / "src" / Path(lint_fragment_file(index)).name).write_text(snippet + "\n", encoding="utf-8")
    (copy / "src" / Path(LINT_CLEAN).name).write_text(LINT_CLEAN_SOURCE, encoding="utf-8")
    out = work / "eslint.json"
    run = npm(copy, "run", "lint", "--", "--format", "json", "--output-file", str(out))
    assert out.is_file(), f"eslint wrote no report (exit {run.returncode}): {run.stderr[-1500:]}"
    results = json.loads(out.read_text(encoding="utf-8"))
    return {"exit_code": run.returncode, "files": lint_messages(results, copy)}


@pytest.fixture(scope="module")
def lint_batch(tmp_path_factory: pytest.TempPathFactory, pytestconfig: pytest.Config) -> dict[str, Any]:
    """The batch lint report, made once per pytest session (every xdist worker shares it, as Y09's Vitest
    run does)."""
    require_toolchain()
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if hasattr(pytestconfig, "workerinput") else base
    cache = shared / "y03-lint-batch.json"
    with FileLock(str(shared / "y03-lint-batch.lock"), timeout=LINT_WAIT_S):
        if not cache.is_file():
            report = run_lint_batch(tmp_path_factory.mktemp("y03-lint"))
            # atomic: a writer killed mid-write leaves no half JSON for the other workers
            partial = cache.with_name(cache.name + ".tmp")
            partial.write_text(json.dumps(report), encoding="utf-8")
            os.replace(partial, cache)
    loaded = json.loads(cache.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    assert_lint_batch_sane(loaded)
    return loaded


@pytest.mark.parametrize(("snippet", "rule"), LINT_SNIPPETS)
def test_lint_forbids_what_the_csp_and_the_token_rule_forbid(
    lint_batch: dict[str, Any], snippet: str, rule: str
) -> None:
    assert_lint_rejects(lint_batch, lint_fragment_file(LINT_SNIPPETS.index((snippet, rule))), rule)


# ----------------------------------------------------------------------------- the audit record


def audit_rows() -> dict[str, str]:
    text = (CONSOLE / "AUDIT.md").read_text(encoding="utf-8")
    rows: dict[str, str] = {}
    for line in text.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if line.startswith("|") and len(cells) == 2 and cells[0] not in ("field", "---"):
            rows[cells[0]] = cells[1]
    return rows


def test_audit_record_has_its_facts() -> None:
    rows = audit_rows()
    for field in ("command", "date (UTC)", "node", "npm", "lockfile", "npm exit status", "result"):
        assert field in rows, f"AUDIT.md lacks {field}"
    assert "npm audit" in rows["command"]
    recorded = date.fromisoformat(rows["date (UTC)"])
    assert recorded <= datetime.now(UTC).date()
    assert re.fullmatch(r"v\d+\.\d+\.\d+", rows["node"])
    assert re.fullmatch(r"\d+\.\d+\.\d+", rows["npm"])
    assert rows["result"] in ("measured", "not_measured")
    if rows["result"] == "measured":
        levels = ("info", "low", "moderate", "high", "critical")
        counts = {lv: int(rows[f"vulnerabilities {lv}"]) for lv in levels}
        assert int(rows["vulnerabilities total"]) == sum(counts.values())
        assert rows["npm exit status"] == str(int(sum(counts.values()) > 0))
    else:
        assert "vulnerabilities" in rows and "not_measured" in rows["vulnerabilities"]


def test_audit_record_lists_the_versions_that_the_lockfile_installs() -> None:
    text = (CONSOLE / "AUDIT.md").read_text(encoding="utf-8")
    pkg, entries = package(), lock()["packages"]
    deps = {**pkg["dependencies"], **pkg["devDependencies"]}
    for name, version in deps.items():
        installed = entries[f"node_modules/{name}"]["version"]
        assert f"| {name} | {version} | {installed} |" in text, f"AUDIT.md is stale for {name}"
    assert f"{len(entries) - 1} packages" in text, "AUDIT.md's package count differs from the lockfile"


# ----------------------------------------------------------------------------- audit without a registry


def test_audit_without_a_registry_records_not_measured_and_fails(console_copy: Path) -> None:
    repo_audit = (CONSOLE / "AUDIT.md").read_bytes()
    # the copy starts with the repository's measured record; the run must replace it with the truth
    assert b"| result | measured |" in (console_copy / "AUDIT.md").read_bytes()
    run = npm(
        console_copy,
        "run",
        "audit",
        extra_env={"npm_config_registry": "http://127.0.0.1:9/", "npm_config_fetch_retries": "0"},
    )
    assert run.returncode != 0, "an audit that could not run must not exit 0"
    written = (console_copy / "AUDIT.md").read_text(encoding="utf-8")
    assert "| result | not_measured |" in written
    assert "| result | measured |" not in written
    assert "vulnerabilities total" not in written, "no count may be written when none was measured"
    assert "not_measured" in written and "| npm exit status |" in written
    assert (CONSOLE / "AUDIT.md").read_bytes() == repo_audit, "the repository's record was touched"
