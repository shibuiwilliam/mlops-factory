"""H09: the foundation of M7 (ADR-0067, ADR-0071).

S1 the new locations are classified and the product -> development import boundary applies to them;
S2 the snapshot excludes the console's installed packages and build output, and the Temporal database,
with a recorded reason and count, and keeps the console source; S3 doctor reports temporal, node, npm and
libomp and only warns (with the remedy) when one is missing. (S4, the command panels, is in
test_cli_panels.py.)
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from mlops_factory import doctor
from mlops_factory.profiles import GIB, get_profile
from mlops_factory.snapshot import exclusion_reason, take_snapshot
from mlops_factory.testing import materials

ROOT = Path(__file__).resolve().parents[2]
MAP = materials.load(ROOT)
NEW_PACKAGES = ("orchestration", "tuning", "tabular", "backends", "console")


# ----------------------------------------------------------------------------- S1: classification, boundary


@pytest.mark.parametrize("package", NEW_PACKAGES)
def test_new_python_package_is_importable_shared_product_code(package: str) -> None:
    init = ROOT / "src" / "mlops_factory" / package / "__init__.py"
    assert init.is_file()
    assert MAP.category_of(f"src/mlops_factory/{package}/__init__.py") == "shared"
    assert MAP.category_of(f"src/mlops_factory/{package}/anything_later.py") == "shared"
    module = importlib.import_module(f"mlops_factory.{package}")
    assert module.__doc__ and module.__doc__.strip(), "the package states what it is for"


@pytest.mark.parametrize(
    "rel",
    [
        "console/README.md",
        "console/package.json",
        "console/package-lock.json",
        "console/src/App.tsx",
        "console/e2e/overview.spec.ts",
        "console/vite.config.ts",
    ],
)
def test_files_added_under_console_are_classified_shared(rel: str) -> None:
    assert MAP.category_of(rel) == "shared"


def test_console_directory_is_documented_and_its_files_are_shared_product_files() -> None:
    readme = ROOT / "console" / "README.md"
    assert readme.is_file() and "0071" in readme.read_text(encoding="utf-8")
    assert MAP.category_of("console/README.md") == "shared"


def _architecture_module() -> Any:
    spec = importlib.util.spec_from_file_location(
        "_h09_architecture", ROOT / "tests/unit/test_architecture_boundaries.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    return module


def test_the_boundary_check_treats_the_new_packages_as_product_modules() -> None:
    arch = _architecture_module()
    product = {arch._module_name(p) for p in arch._product_files()}
    for package in NEW_PACKAGES:
        assert f"mlops_factory.{package}" in product, f"{package} is not scanned as a product module"
        assert not arch._is_dev(f"mlops_factory.{package}")
    assert arch._is_dev("mlops_factory.loops.dev") and arch._is_dev("mlops_factory.harness.hooks")
    # No module of a new package may import a development module, except by a listed allowance (the same
    # `ALLOWED` list, with its reasons and its "must be used" check, as test_architecture_boundaries.py).
    # Y07 added one: `factory console-e2e` builds its fixture project with the test kits. Nothing else in the
    # new packages is allowed to, so an allowance for any other module of them fails here.
    edges = [e for e in arch._edges() if e[0].split(".")[1] in NEW_PACKAGES]
    assert not [e for e in edges if not arch._allowed(e[0], e[2])]
    assert {e[0] for e in edges} <= {"mlops_factory.console.e2echeck"}
    assert {(a, b) for a, b, _ in arch.ALLOWED if a.split(".")[1] in NEW_PACKAGES} <= {
        ("mlops_factory.console.e2echeck", "mlops_factory.testing")
    }


def test_a_new_product_module_importing_a_development_module_is_reported(tmp_path: Path) -> None:
    arch = _architecture_module()
    pkg = tmp_path / "src" / "mlops_factory" / "orchestration"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text('"""x"""\n')
    (pkg / "later.py").write_text("import mlops_factory.loops.dev\n")
    (tmp_path / "src" / "mlops_factory" / "__init__.py").write_text("")
    arch.SRC = tmp_path / "src"
    arch.PACKAGE = arch.SRC / "mlops_factory"
    edges = arch._edges()
    assert ("mlops_factory.orchestration.later", 1, "mlops_factory.loops.dev") in edges
    assert not arch._allowed("mlops_factory.orchestration.later", "mlops_factory.loops.dev")


# ----------------------------------------------------------------------------- S2: snapshot


def _git(root: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True)


def _write(root: Path, rel: str, text: str = "x\n") -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _console_tree(root: Path) -> None:
    for rel in (
        "console/src/App.tsx",
        "console/e2e/a.spec.ts",
        "console/package.json",
        "console/package-lock.json",
    ):
        _write(root, rel)
    for rel in (
        "console/node_modules/react/index.js",
        "console/node_modules/.bin/vite",
        "console/dist/index.html",
        "console/test-results/r.json",
        "console/playwright-report/index.html",
        ".factory/temporal/temporal.db",
        ".factory/temporal/temporal.db-wal",
    ):
        _write(root, rel)


SOURCE = {"console/src/App.tsx", "console/e2e/a.spec.ts", "console/package.json", "console/package-lock.json"}


def test_snapshot_excludes_console_artifacts_with_reason_and_count_and_keeps_the_source(
    tmp_path: Path,
) -> None:
    _git(tmp_path, "init", "-q")
    _console_tree(tmp_path)
    snap = take_snapshot(tmp_path)
    included = {str(f["path"]) for f in snap.files}
    excluded = {e["path"]: e["reason"] for e in snap.excluded}
    assert included >= SOURCE
    assert not any(p.startswith(("console/node_modules", "console/dist", ".factory")) for p in included)
    assert excluded["console/node_modules/react/index.js"] == "node-modules"
    assert excluded["console/node_modules/.bin/vite"] == "node-modules"
    assert excluded["console/dist/index.html"] == "build-output"
    assert excluded["console/test-results/r.json"] == "build-output"
    assert excluded["console/playwright-report/index.html"] == "build-output"
    assert excluded[".factory/temporal/temporal.db"] == "runtime-state"
    assert excluded[".factory/temporal/temporal.db-wal"] == "runtime-state"
    assert snap.excluded_counts == {"build-output": 3, "node-modules": 2, "runtime-state": 2}
    assert set(excluded) == {e["path"] for e in snap.excluded}, "every exclusion has its own entry"


def test_snapshot_digest_ignores_console_artifacts_and_follows_the_console_source(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    _console_tree(tmp_path)
    before = take_snapshot(tmp_path).digest
    _write(tmp_path, "console/node_modules/react/index.js", "changed\n")
    _write(tmp_path, "console/dist/new.js", "built\n")
    _write(tmp_path, ".factory/temporal/temporal.db", "changed\n")
    assert take_snapshot(tmp_path).digest == before
    _write(tmp_path, "console/src/App.tsx", "changed\n")
    assert take_snapshot(tmp_path).digest != before


def test_ignored_console_artifacts_are_recorded_not_dropped(tmp_path: Path) -> None:
    _git(tmp_path, "init", "-q")
    _write(tmp_path, ".gitignore", "/console/node_modules/\n/console/dist/\n/.factory/\n")
    _console_tree(tmp_path)
    snap = take_snapshot(tmp_path)
    included = {str(f["path"]) for f in snap.files}
    excluded = {e["path"]: e["reason"] for e in snap.excluded}
    assert included >= SOURCE
    assert excluded["console/node_modules/"] == "git-ignored"
    assert excluded["console/dist/"] == "git-ignored"
    assert excluded[".factory/"] == "git-ignored"
    assert not any(p.startswith(("console/node_modules", "console/dist", ".factory")) for p in included)
    # the files git did not ignore are still excluded for their own reasons
    assert excluded["console/test-results/r.json"] == "build-output"
    assert snap.excluded_counts["git-ignored"] == 3


def test_snapshot_without_git_walks_and_still_excludes_console_artifacts(tmp_path: Path) -> None:
    _console_tree(tmp_path)  # no git work tree: a directory walk
    snap = take_snapshot(tmp_path)
    assert {str(f["path"]) for f in snap.files} == SOURCE
    excluded = {e["path"]: e["reason"] for e in snap.excluded}
    # each collapsed directory is one entry with its reason; nothing is dropped silently
    assert excluded["console/node_modules/"] == "node-modules"
    assert excluded["console/dist/"] == "build-output"
    assert excluded["console/test-results/"] == "build-output"
    assert excluded["console/playwright-report/"] == "build-output"
    assert snap.excluded_counts == {"build-output": 3, "node-modules": 1}


def test_walk_records_node_modules_as_one_entry_however_many_files_it_holds(tmp_path: Path) -> None:
    _write(tmp_path, "src/a.py")
    _write(tmp_path, "console/src/App.tsx")
    for i in range(40):
        _write(tmp_path, f"console/node_modules/pkg{i}/lib/index.js")
        _write(tmp_path, f"console/node_modules/pkg{i}/package.json")
    _write(tmp_path, "tools/web/node_modules/left-pad/index.js")  # a node_modules anywhere
    _write(tmp_path, "console/node_modules/.package-lock.json")
    snap = take_snapshot(tmp_path)
    excluded = {e["path"]: e["reason"] for e in snap.excluded}
    assert excluded == {"console/node_modules/": "node-modules", "tools/web/node_modules/": "node-modules"}
    assert {str(f["path"]) for f in snap.files} == {"src/a.py", "console/src/App.tsx"}
    assert len(snap.as_dict()["excluded"]) == 2, "the embedded document stays small"


def test_walk_digest_is_the_same_with_or_without_the_collapsed_directories(tmp_path: Path) -> None:
    plain, loaded = tmp_path / "plain", tmp_path / "loaded"
    for root in (plain, loaded):
        _write(root, "src/a.py", "print(1)\n")
        _write(root, "console/src/App.tsx", "export {}\n")
        _write(root, "console/src/dist/a.ts", "x\n")  # source that merely has a directory called dist
    _write(loaded, "console/node_modules/p/index.js")
    _write(loaded, "console/dist/index.html")
    assert take_snapshot(plain).digest == take_snapshot(loaded).digest
    assert "console/src/dist/a.ts" in {str(f["path"]) for f in take_snapshot(loaded).files}
    assert take_snapshot(plain).excluded == []


def test_walk_does_not_follow_into_a_collapsed_directory_even_for_a_secret_file(tmp_path: Path) -> None:
    _write(tmp_path, "console/src/App.tsx")
    _write(tmp_path, "console/node_modules/p/.env", "TOKEN=abc")
    snap = take_snapshot(tmp_path)
    assert [e["path"] for e in snap.excluded] == ["console/node_modules/"]
    assert "console/node_modules/p/.env" not in {str(f["path"]) for f in snap.files}


@pytest.mark.parametrize(
    ("rel", "reason"),
    [
        ("console/coverage/lcov.info", "build-output"),
        ("console/coverage/index.html", "build-output"),
        ("console/tsconfig.tsbuildinfo", "build-output"),
        ("console/.tsbuildinfo", "build-output"),
        ("console/dist/a.js", "build-output"),
        ("console/test-results/a.json", "build-output"),
        ("console/playwright-report/index.html", "build-output"),
        ("console/src/coverage/x.ts", None),
        ("console/src/dist/a.ts", None),
        ("console/src/test-results/a.ts", None),
        ("console/src/app.tsbuildinfo.ts", None),
        ("console/src/tsconfig.tsbuildinfo", None),
    ],
)
def test_build_output_patterns_exclude_only_the_console_top_level_outputs(
    rel: str, reason: str | None
) -> None:
    assert exclusion_reason(rel) == reason


def test_nested_node_modules_anywhere_is_a_dependency_not_source() -> None:
    assert exclusion_reason("console/node_modules/a/b.js") == "node-modules"
    assert exclusion_reason("tools/web/node_modules/a/b.js") == "node-modules"
    assert exclusion_reason("console/dist/assets/x.js") == "build-output"
    for rel in ("console/src/dist/x.ts", "console/src/node_modules_note.md", "console/e2e/a.spec.ts",
                "console/package.json", "console/package-lock.json", "console/README.md"):  # fmt: skip
        assert exclusion_reason(rel) is None, rel


def test_secrets_inside_the_console_keep_their_secret_reason(tmp_path: Path) -> None:
    assert exclusion_reason("console/.env") == "secret"
    assert exclusion_reason("console/.env.local") == "secret"


def test_the_real_snapshot_includes_the_console_placeholder() -> None:
    snap = take_snapshot(ROOT)
    assert "console/README.md" in {str(f["path"]) for f in snap.files}
    assert not [p for p in (str(f["path"]) for f in snap.files) if "/node_modules/" in p]


# ----------------------------------------------------------------------------- S3: doctor


def _probes(**overrides: object) -> doctor.Probes:
    base: dict[str, object] = dict(
        machine=lambda: "arm64",
        mac_ver=lambda: "27.0",
        ram_bytes=lambda: 64 * GIB,
        cpu_count=lambda: 8,
        disk_free_bytes=lambda p: 500 * GIB,
        port_free=lambda port: True,
        tool_version=lambda exe, args: f"{exe} 1.0",
        mps_status=lambda: {"torch": None, "mps_available": None},
        git_toplevel=lambda p: p.resolve(),
        git_dirty_count=lambda p: 0,
        load_avg=lambda: (1.0, 1.0, 1.0),
        which=lambda exe: f"/usr/local/bin/{exe}",
        find_libomp=lambda: "/opt/homebrew/opt/libomp/lib/libomp.dylib",
    )
    base.update(overrides)
    return doctor.Probes(**base)  # type: ignore[arg-type]


def _diagnose(tmp_path: Path, **overrides: object) -> dict[str, doctor.Check]:
    checks = doctor.diagnose(tmp_path, get_profile("lite"), probes=_probes(**overrides))
    return {c.name: c for c in checks}


def _tools(**present: str | None) -> object:
    return lambda exe, args: present.get(exe, f"{exe} 1.0")


def test_present_tools_are_reported_with_version_and_path(tmp_path: Path) -> None:
    by = _diagnose(
        tmp_path,
        tool_version=_tools(
            temporal="temporal version 1.6.1 (Server 1.30.1, UI 2.45.3)", node="v22.14.0", npm="11.4.2"
        ),
    )
    assert by["temporal"].status == "pass" and "1.6.1" in by["temporal"].message
    assert by["temporal"].detail["version"].startswith("temporal version 1.6.1")
    assert by["temporal"].detail["path"] == "/usr/local/bin/temporal"
    assert by["node"].status == "pass" and by["node"].detail["version"] == "v22.14.0"
    assert by["npm"].status == "pass" and by["npm"].detail["version"] == "11.4.2"
    assert by["libomp"].status == "pass" and by["libomp"].detail["found"] is True


@pytest.mark.parametrize("tool", ["temporal", "node", "npm"])
def test_a_missing_tool_warns_and_does_not_fail(tmp_path: Path, tool: str) -> None:
    checks = doctor.diagnose(
        tmp_path, get_profile("lite"), probes=_probes(tool_version=_tools(**{tool: None}))
    )
    by = {c.name: c for c in checks}
    assert by[tool].status == "warn"
    assert by[tool].detail["found"] is False
    assert "人が導入" in by[tool].message, "the message says who installs it"
    if tool != "npm":
        assert "doctorは導入しない" in by[tool].message
    assert doctor.exit_code(checks) == 0, "a missing M7 tool is never blocking"


def test_missing_libomp_warns_with_the_remediation_and_the_search_places(tmp_path: Path) -> None:
    checks = doctor.diagnose(tmp_path, get_profile("lite"), probes=_probes(find_libomp=lambda: None))
    libomp = {c.name: c for c in checks}["libomp"]
    assert libomp.status == "warn"
    assert "brew install libomp" in libomp.message and "xgboost" in libomp.message
    assert libomp.detail["remediation"] == "brew install libomp"
    assert set(libomp.detail["searched"]) == {"/opt/homebrew/opt/libomp/lib", "/usr/local/opt/libomp/lib"}
    assert doctor.exit_code(checks) == 0


def test_everything_missing_still_exits_zero_with_four_warnings(tmp_path: Path) -> None:
    checks = doctor.diagnose(
        tmp_path,
        get_profile("lite"),
        probes=_probes(tool_version=_tools(temporal=None, node=None, npm=None), find_libomp=lambda: None),
    )
    warned = {c.name for c in checks if c.status == "warn"}
    assert {"temporal", "node", "npm", "libomp"} <= warned
    assert doctor.exit_code(checks) == doctor.EXIT_OK


@pytest.mark.parametrize(
    ("version", "status", "problem"),
    [
        ("v22.13.0", "pass", None),
        ("v22.12.0", "warn", "too_old"),
        ("v22.14.0", "pass", None),
        ("v24.5.0", "pass", None),
        ("v22.11.0", "warn", "too_old"),
        ("v20.19.0", "warn", "too_old"),
        ("v18.20.4", "warn", "too_old"),
        ("v23.1.0", "warn", "unsupported_major"),
        ("v25.0.0", "warn", "unsupported_major"),
        ("v26.0.0", "warn", "unsupported_major"),
        ("garbage", "warn", "unparseable"),
        ("v22", "warn", "unparseable"),
    ],
)
def test_node_outside_the_measured_range_warns_with_the_kind_of_problem(
    tmp_path: Path, version: str, status: str, problem: str | None
) -> None:
    checks = doctor.diagnose(tmp_path, get_profile("lite"), probes=_probes(tool_version=_tools(node=version)))
    node = {c.name: c for c in checks}["node"]
    assert node.status == status
    assert node.detail.get("problem") == problem
    assert doctor.exit_code(checks) == doctor.EXIT_OK
    if status == "warn":
        assert "^22.13" in node.message and "^24" in node.message
        assert node.detail["supported"] == "^22.13 || ^24"


# a tool that is on PATH but gives no usable version is a warning with the remedy and a reason


@pytest.mark.parametrize("tool", ["temporal", "node", "npm"])
@pytest.mark.parametrize(
    ("probe_value", "reason"),
    [
        ("unavailable:timeout", "timeout"),
        ("unavailable:oserror", "oserror"),
        ("unavailable:exit-1", "exit-1"),
        ("unavailable:no-output", "no-output"),
        ("unavailable", "unavailable"),
        ("unknown", "no-output"),
        ("command not found", "unparseable"),
    ],
)
def test_a_broken_tool_warns_with_remedy_and_reason_not_pass(
    tmp_path: Path, tool: str, probe_value: str, reason: str
) -> None:
    checks = doctor.diagnose(
        tmp_path, get_profile("lite"), probes=_probes(tool_version=_tools(**{tool: probe_value}))
    )
    check = {c.name: c for c in checks}[tool]
    assert check.status == "warn"
    assert check.detail["found"] is True and check.detail["working"] is False
    assert check.detail["reason"] == reason
    assert "人が再導入" in check.message and "doctorは導入しない" in check.message
    assert "version" not in check.detail, "no version is claimed for a tool that did not give one"
    assert doctor.exit_code(checks) == doctor.EXIT_OK


def _real_probes() -> doctor.Probes:
    return doctor.Probes(
        machine=lambda: "arm64",
        ram_bytes=lambda: 64 * GIB,
        disk_free_bytes=lambda p: 500 * GIB,
        port_free=lambda port: True,
        mps_status=lambda: {},
        git_toplevel=lambda p: p.resolve(),
    )


def _with_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **scripts: str) -> dict[str, doctor.Check]:
    bin_dir = tmp_path / "bin"
    for name, body in scripts.items():
        _fake_tool(bin_dir, name, body)
    bin_dir.mkdir(exist_ok=True)
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setenv("HOME", str(tmp_path))
    checks = doctor.diagnose(tmp_path, get_profile("lite"), probes=_real_probes())
    by = {c.name: c for c in checks}
    # PATH holds only the fake tools, so uv and git are missing (blocking, as before); M7 checks never block
    assert {by[n].status for n in ("temporal", "node", "npm", "libomp", "m7_ports")} <= {
        "pass",
        "warn",
        "info",
    }
    return by


def test_a_hanging_tool_times_out_and_warns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(doctor, "TOOL_TIMEOUT_SECONDS", 0.5)
    by = _with_path(
        tmp_path, monkeypatch, temporal="exec /bin/sleep 30", node="echo v22.14.0", npm="echo 11.0.0"
    )
    assert by["temporal"].status == "warn" and by["temporal"].detail["reason"] == "timeout"
    assert by["node"].status == "pass" and by["npm"].status == "pass"


def test_a_tool_that_crashes_without_output_warns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    by = _with_path(
        tmp_path,
        monkeypatch,
        temporal="echo temporal version 1.6.1",
        node="echo v22.14.0",
        npm="kill -SEGV $$",
    )
    assert by["npm"].status == "warn"
    assert by["npm"].detail["reason"].startswith("exit-") and by["npm"].detail["reason"] != "exit-0"


def test_a_tool_that_exits_zero_with_no_output_warns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    by = _with_path(tmp_path, monkeypatch, temporal="exit 0", node="echo v22.14.0", npm="echo 11.0.0")
    assert by["temporal"].status == "warn" and by["temporal"].detail["reason"] == "no-output"


def test_a_tool_that_exits_nonzero_even_with_version_text_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    by = _with_path(
        tmp_path,
        monkeypatch,
        temporal="echo temporal version 1.6.1; exit 3",
        node="echo v22.14.0",
        npm="echo 11.0.0",
    )
    assert by["temporal"].status == "warn" and by["temporal"].detail["reason"] == "exit-3"
    assert "version" not in by["temporal"].detail


def test_a_tool_that_prints_garbage_warns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    by = _with_path(tmp_path, monkeypatch, temporal="echo oops", node="echo not-a-version", npm="echo 11.0.0")
    assert by["temporal"].detail["reason"] == "unparseable"
    assert by["node"].status == "warn" and by["node"].detail["problem"] == "unparseable"


def _fake_tool(directory: Path, name: str, body: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    path.write_text(f"#!/bin/sh\n{body}\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def test_tools_are_found_through_path_and_absent_when_path_has_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    home = tmp_path / "home"
    bin_dir = home / "bin"
    _fake_tool(bin_dir, "temporal", 'echo "temporal version 9.9.9"')
    _fake_tool(bin_dir, "node", 'echo "v22.99.0"')
    _fake_tool(bin_dir, "npm", 'echo "11.0.0"')
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("PATH", str(bin_dir))
    monkeypatch.setattr(doctor, "LIBOMP_DIRS", (str(tmp_path / "nowhere"),))
    by = {c.name: c for c in doctor.diagnose(tmp_path, get_profile("lite"), probes=doctor.Probes(
        machine=lambda: "arm64", ram_bytes=lambda: 64 * GIB, disk_free_bytes=lambda p: 500 * GIB,
        port_free=lambda port: True, mps_status=lambda: {}, git_toplevel=lambda p: p.resolve()))}  # fmt: skip
    assert by["temporal"].status == "pass" and by["temporal"].detail["version"] == "temporal version 9.9.9"
    assert by["node"].detail["version"] == "v22.99.0" and by["npm"].detail["version"] == "11.0.0"
    assert by["temporal"].detail["path"] == "~/bin/temporal", "the home directory is not printed"
    assert by["libomp"].status == "warn"
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    gone = {c.name: c for c in doctor.diagnose(tmp_path, get_profile("lite"), probes=doctor.Probes(
        machine=lambda: "arm64", ram_bytes=lambda: 64 * GIB, disk_free_bytes=lambda p: 500 * GIB,
        port_free=lambda port: True, mps_status=lambda: {}, git_toplevel=lambda p: p.resolve()))}  # fmt: skip
    assert {gone[n].status for n in ("temporal", "node", "npm")} == {"warn"}


def test_libomp_is_found_in_either_homebrew_prefix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    arm, intel = tmp_path / "arm", tmp_path / "intel"
    monkeypatch.setattr(doctor, "LIBOMP_DIRS", (str(arm), str(intel)))
    assert doctor._find_libomp() is None
    intel.mkdir()
    (intel / "libomp.dylib").write_text("")
    assert doctor._find_libomp() == str(intel / "libomp.dylib")
    arm.mkdir()
    (arm / "libomp.dylib").write_text("")
    assert doctor._find_libomp() == str(arm / "libomp.dylib"), "the first prefix wins"


def test_the_tool_environment_does_not_reach_the_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = "sk-test-0123456789-not-a-real-key"
    monkeypatch.setenv("FACTORY_API_TOKEN", secret)
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    _fake_tool(tmp_path / "bin", "temporal", 'echo "temporal version 1.0 token=$FACTORY_API_TOKEN"')
    checks = doctor.diagnose(tmp_path, get_profile("lite"), probes=doctor.Probes(
        machine=lambda: "arm64", ram_bytes=lambda: 64 * GIB, disk_free_bytes=lambda p: 500 * GIB,
        port_free=lambda port: True, mps_status=lambda: {}, git_toplevel=lambda p: p.resolve()))  # fmt: skip
    rendered = json.dumps(doctor.report(tmp_path, get_profile("lite"), checks)) + doctor._render(checks)
    assert secret not in rendered
    assert "token=" in rendered, "the tool ran, with an environment that holds no secret"


def test_doctor_never_installs_anything(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    real_run = subprocess.run

    def spy(argv: list[str], *args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append([str(a) for a in argv])
        return real_run(argv, *args, **kwargs)  # type: ignore[call-overload,no-any-return]

    monkeypatch.setattr(subprocess, "run", spy)
    monkeypatch.setattr(doctor, "LIBOMP_DIRS", (str(tmp_path / "nowhere"),))
    doctor.diagnose(tmp_path, get_profile("lite"))
    assert calls, "the probes ran"
    flat = [a for argv in calls for a in argv]
    assert not any(Path(argv[0]).name in {"brew", "npm", "pip", "uv"} and "install" in argv for argv in calls)
    assert "install" not in flat and "brew" not in {Path(a).name for a in flat}


def test_planned_ports_are_information_only(tmp_path: Path) -> None:
    by = _diagnose(tmp_path, port_free=lambda port: port not in (7233, 8233, 8300))
    ports = by["m7_ports"]
    assert ports.status == "info"
    assert ports.detail["planned"] == {"console": 8300, "temporal_grpc": 7233, "temporal_ui": 8233}
    assert ports.detail["busy"] == ports.detail["planned"]
    assert "Docker" in ports.message and "停止しない" in ports.message
    assert by["ports"].status == "pass", "a busy planned port is not a failure of the existing ports check"
    checks = doctor.diagnose(
        tmp_path, get_profile("lite"), probes=_probes(port_free=lambda p: p not in (8300,))
    )
    assert doctor.exit_code(checks) == doctor.EXIT_OK


def test_the_planned_console_port_overlaps_no_existing_port() -> None:
    assert doctor.CONSOLE_PORT == 8300 and doctor.CONSOLE_PORT not in doctor.DEFAULT_PORTS.values()
    assert set(doctor.TEMPORAL_DEFAULT_PORTS.values()) == {7233, 8233}
    assert not set(doctor.TEMPORAL_DEFAULT_PORTS.values()) & set(doctor.DEFAULT_PORTS.values())


def test_existing_doctor_output_contract_is_kept(tmp_path: Path) -> None:
    checks = doctor.diagnose(tmp_path, get_profile("lite"), probes=_probes())
    names = [c.name for c in checks]
    for expected in (
        "platform",
        "memory",
        "disk",
        "ports",
        "python",
        "tools",
        "environment",
        "device",
        "git",
    ):
        assert expected in names
    assert {c.status for c in checks} <= {"pass", "warn", "fail", "info"}
    rep = doctor.report(tmp_path, get_profile("lite"), checks)
    assert rep["schema_version"] == "factory.doctor/v1" and rep["exit_code"] == 0
    assert all(set(c) == {"name", "status", "message", "detail"} for c in rep["checks"])
