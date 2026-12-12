"""I02-S1 and I02-S2: one console build per pytest session, and what `xdist_group` needs (ADR-0078, cause 1).

S1 (once per session, no test lost): `tests/support/shared_build.py` makes an artifact at most once per key
across pytest-xdist workers (a file lock in the directory the workers share; the result is published by a
rename after its completion marker). A throwaway pytest project in `tmp_path`, run with `-n 4`, has several
modules whose module-scoped fixture asks for the artifact; the fake builder appends a line to a counter file
and sleeps, so workers really wait. Exactly one build happens and every test passes (the count of passed
tests equals the count of tests). The negative control keys the same fixture to each worker's own basetemp
(what the module fixtures did before): it builds once per worker. A new key builds again; a builder that
raises, or a process that dies in the middle of a build, leaves no complete result and the next caller builds.
The shared directory is decided from the config (a nested pytest that inherits PYTEST_XDIST_WORKER keeps its
own). The console wiring is checked without npm on prepared artifacts: each module gets its own copy (with
`node_modules` linked, never copied) and the report the check wrote; the stand-in for `e2echeck.build_dist`
copies the shared bundle and returns what `build_dist` returns, and passes any other console to the real one.
The real console modules (Y03, Y04, Y09, Y12, Y13, a browser and a security module) run under `-n 4` in the
repository with the npm builders replaced by recording stand-ins: one check and one bundle, for one digest.
Only the test that sets up a waiting fixture gets a pytest-timeout above the wait (method kept), and
the `build_dist` stand-in ends with the module that needed it.

S2 (`xdist_group`): pytest 9.2 + xdist 3.8 ignore the marks even under `--dist loadgroup` (the group xdist
writes into `item._nodeid` is lost), and `-n N` alone is `--dist load`. A throwaway project of grouped tests,
recording the worker that ran each, pins both causes and the remedy (`tests/support/xdist_groups.py`, set
up as `tests/conftest.py` does): `-n N` alone and `--dist loadgroup` keep each group on one worker
without changing node ids; an explicit `--dist load` is kept; nothing changes without workers or with
`-p no:xdist`. A worker that dies mid-test (`os._exit`) under `-n 2` and `-n 4` fails that test once,
every other test runs once and the run ends (xdist 3.8 reran or hung). In the repository: no `--dist` in
addopts (it would break `-p no:xdist`), `-n 2` alone schedules by group, `-p no:xdist` runs, and the
verify harness adds no `--dist`.

No npm or network is used; except for the real-session test, everything is written under `tmp_path` (that
test writes there too, and needs Node, `console/node_modules` and the browser only for the modules'
toolchain checks, which run before the stand-in builders are asked).
"""

from __future__ import annotations

import ast
import importlib.util
import json
import os
import re
import shlex
import subprocess
import sys
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import filelock
import pytest

ROOT = Path(__file__).resolve().parents[2]
SHARED_BUILD = ROOT / "tests" / "support" / "shared_build.py"
XDIST_GROUPS = ROOT / "tests" / "support" / "xdist_groups.py"
CONFTEST = ROOT / "tests" / "integration" / "conftest.py"


def _load(path: Path, name: str) -> ModuleType:
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


sb = _load(SHARED_BUILD, "factory_tests_support_shared_build")


@dataclass(frozen=True)
class Run:
    returncode: int | None  # None: it did not finish in time (its whole process group was stopped)
    stdout: str  # stdout and stderr together


def run_pytest(
    project: Path, *args: str, timeout: float = 240, extra_env: dict[str, str] | None = None
) -> Run:
    """pytest in a fresh process group, in `project` (a throwaway project has its own ini and conftest; the
    repository root gets the repository's). A run that does not end in `timeout` s is stopped with its
    workers and reported with returncode None (a hang is a failure, never a wait without end)."""
    from mlops_factory.console.webcheck import run_in_group

    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "COV_"))}
    env["SHARED_BUILD"] = str(SHARED_BUILD)
    env["XDIST_GROUPS"] = str(XDIST_GROUPS)
    env.update(extra_env or {})
    argv = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *args]
    run = run_in_group(argv, cwd=project, env=env, timeout_s=timeout)
    return Run(None if run.timed_out else run.returncode, run.output)


def passed(result: Run) -> int:
    found = re.search(r"(\d+) passed", result.stdout)
    return int(found.group(1)) if found else 0


def no_failures(result: Run) -> None:
    assert result.returncode is not None, "the run hung: " + result.stdout[-3000:]
    assert result.returncode == 0, result.stdout[-3000:]
    assert not re.search(r"\d+ (failed|error|errors|skipped)\b", result.stdout), result.stdout[-2000:]


# ----------------------------------------------------------------------------- S1: across workers

PROJECT_CONFTEST = """
import ast
import importlib.util
import os
import sys
import time
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("shared_build_under_test", os.environ["SHARED_BUILD"])
sb = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = sb
spec.loader.exec_module(sb)

COUNTER = Path(__file__).with_name("builds.txt")
WORKERS = Path(__file__).with_name("workers.txt")
MODE = Path(__file__).with_name("mode.txt").read_text().strip()


def fake_build(work: Path) -> None:
    with COUNTER.open("a") as out:  # one line per build that actually ran
        out.write(os.environ.get("PYTEST_XDIST_WORKER", "main") + "\\n")
    time.sleep(1.5)  # long enough that the other workers arrive and wait
    (work / "artifact.txt").write_text("built", encoding="utf-8")


@pytest.fixture(scope="module")
def artifact(tmp_path_factory, pytestconfig):
    base = tmp_path_factory.getbasetemp()
    # "per-worker" = the pre-I02 behaviour
    where = sb.shared_dir(base, pytestconfig) if MODE == "shared" else base
    done = sb.build_once(where, "fake-console", fake_build, timeout=120)
    return (done / "artifact.txt").read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def _record_worker():
    with WORKERS.open("a") as out:
        out.write(os.environ.get("PYTEST_XDIST_WORKER", "main") + "\\n")
    yield
"""

PROJECT_MODULE = """
import pytest


@pytest.mark.parametrize("n", range({tests}))
def test_uses_the_artifact(artifact, n):
    assert artifact == "built"
"""

MODULES = 4
TESTS_PER_MODULE = 4


def fake_console_project(root: Path, mode: str) -> Path:
    root.mkdir()
    (root / "pytest.ini").write_text("[pytest]\naddopts =\n", encoding="utf-8")
    (root / "conftest.py").write_text(PROJECT_CONFTEST, encoding="utf-8")
    (root / "mode.txt").write_text(mode, encoding="utf-8")
    for i in range(MODULES):
        (root / f"test_module_{i}.py").write_text(
            PROJECT_MODULE.format(tests=TESTS_PER_MODULE), encoding="utf-8"
        )
    return root


def lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").split() if path.is_file() else []


def test_parallel_modules_share_one_build_and_every_test_runs(tmp_path: Path) -> None:
    project = fake_console_project(tmp_path / "shared", "shared")
    result = run_pytest(project, "-n", "4", f"--basetemp={tmp_path / 'bt-shared'}")
    no_failures(result)
    assert passed(result) == MODULES * TESTS_PER_MODULE, result.stdout[-2000:]
    workers = set(lines(project / "workers.txt"))
    assert len(workers) >= 2 and all(w.startswith("gw") for w in workers), workers  # really in parallel
    assert len(lines(project / "builds.txt")) == 1, lines(project / "builds.txt")


def test_the_control_without_sharing_builds_once_per_worker(tmp_path: Path) -> None:
    """The pre-I02 shape (each worker's own basetemp): the count above is not blind to repeated builds."""
    project = fake_console_project(tmp_path / "per-worker", "per-worker")
    result = run_pytest(project, "-n", "4", f"--basetemp={tmp_path / 'bt-per-worker'}")
    no_failures(result)
    assert passed(result) == MODULES * TESTS_PER_MODULE
    builds = lines(project / "builds.txt")
    workers = set(lines(project / "workers.txt"))
    assert len(workers) >= 2
    assert sorted(builds) == sorted(workers), (builds, workers)  # one build in every worker that ran a test


def test_shared_dir_is_the_session_directory_under_xdist(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = tmp_path / "pytest-7" / "popen-gw2"
    worker = SimpleNamespace(workerinput={"workerid": "gw2"})
    assert sb.shared_dir(base, worker) == tmp_path / "pytest-7"
    # a pytest started inside a worker inherits PYTEST_XDIST_WORKER but is not a worker itself: its own
    # basetemp, never the parent (which would be pytest-of-<user>/, shared by every session)
    monkeypatch.setenv("PYTEST_XDIST_WORKER", "gw2")
    assert sb.shared_dir(tmp_path / "pytest-9", SimpleNamespace()) == tmp_path / "pytest-9"


NESTED = """
import os


def test_nested_session_keeps_its_own_shared_dir(tmp_path_factory, pytestconfig):
    import importlib.util, sys
    spec = importlib.util.spec_from_file_location("sb_nested", os.environ["SHARED_BUILD"])
    sb = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = sb
    spec.loader.exec_module(sb)
    assert os.environ.get("PYTEST_XDIST_WORKER")  # inherited from the outer worker
    base = tmp_path_factory.getbasetemp()
    assert sb.shared_dir(base, pytestconfig) == base
"""


def test_a_nested_pytest_in_a_worker_does_not_share_with_other_sessions(tmp_path: Path) -> None:
    project = tmp_path / "nested"
    project.mkdir()
    (project / "pytest.ini").write_text("[pytest]\naddopts =\n", encoding="utf-8")
    (project / "test_nested.py").write_text(NESTED, encoding="utf-8")
    result = run_pytest(project, f"--basetemp={tmp_path / 'bt'}", extra_env={"PYTEST_XDIST_WORKER": "gw7"})
    no_failures(result)
    assert passed(result) == 1


# ----------------------------------------------------------------------------- S1: keys and crashes


class Counting:
    def __init__(self, content: str = "ok") -> None:
        self.calls = 0
        self.content = content

    def __call__(self, work: Path) -> None:
        self.calls += 1
        assert list(work.iterdir()) == [], "the builder gets an empty directory"
        (work / "out.txt").write_text(self.content, encoding="utf-8")


def test_a_result_is_reused_and_a_new_key_builds_again(tmp_path: Path) -> None:
    builder = Counting()
    first = sb.build_once(tmp_path, "k1", builder, timeout=10)
    again = sb.build_once(tmp_path, "k1", builder, timeout=10)
    assert first == again == tmp_path / "k1" and builder.calls == 1
    assert (first / sb.MARKER).is_file() and (first / "out.txt").read_text(encoding="utf-8") == "ok"
    other = sb.build_once(tmp_path, "k2", builder, timeout=10)
    assert other == tmp_path / "k2" and builder.calls == 2


def test_the_key_follows_the_console_sources_and_not_the_installation(tmp_path: Path) -> None:
    console = tmp_path / "console"
    (console / "src").mkdir(parents=True)
    (console / "src" / "App.tsx").write_text("export const a = 1;\n", encoding="utf-8")
    (console / "package.json").write_text("{}", encoding="utf-8")
    key = sb.sources_digest(console)
    for skipped in ("node_modules", "dist", ".vite-cache"):
        (console / skipped).mkdir()
        (console / skipped / "x.js").write_text("noise", encoding="utf-8")
    assert sb.sources_digest(console) == key, "installation, bundle and caches are not sources"
    (console / "src" / "App.tsx").write_text("export const a = 2;\n", encoding="utf-8")
    changed = sb.sources_digest(console)
    assert changed != key
    (console / "src" / "App.tsx").rename(console / "src" / "Other.tsx")  # same bytes, another name
    assert sb.sources_digest(console) not in (key, changed)


def test_a_builder_that_raises_leaves_no_result_and_the_next_caller_builds(tmp_path: Path) -> None:
    def broken(work: Path) -> None:
        (work / "out.txt").write_text("half", encoding="utf-8")
        raise RuntimeError("the build crashed")

    with pytest.raises(RuntimeError, match="crashed"):
        sb.build_once(tmp_path, "k", broken, timeout=10)
    assert not (tmp_path / "k").exists(), "a crashed build must not look complete"
    builder = Counting("second")
    done = sb.build_once(tmp_path, "k", builder, timeout=10)
    assert builder.calls == 1 and (done / "out.txt").read_text(encoding="utf-8") == "second"


DIE_MID_BUILD = """
import importlib.util, os, sys
from pathlib import Path
spec = importlib.util.spec_from_file_location("sb_die", sys.argv[1])
sb = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = sb
spec.loader.exec_module(sb)

def dies(work):
    (work / "out.txt").write_text("half", encoding="utf-8")
    os._exit(9)  # a worker killed in the middle of a build, holding the lock

sb.build_once(Path(sys.argv[2]), "k", dies, timeout=10)
"""


def test_a_process_that_dies_mid_build_releases_the_lock_and_leaves_no_result(tmp_path: Path) -> None:
    run = subprocess.run(
        [sys.executable, "-c", DIE_MID_BUILD, str(SHARED_BUILD), str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert run.returncode == 9, run.stderr
    assert not (tmp_path / "k").exists()
    builder = Counting()
    done = sb.build_once(tmp_path, "k", builder, timeout=10)  # not stuck on the dead process's lock
    assert builder.calls == 1 and (done / sb.MARKER).is_file()


def test_a_waiter_gives_up_with_an_explicit_timeout(tmp_path: Path) -> None:
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import sys, time, filelock; l = filelock.FileLock(sys.argv[1]); l.acquire();"
            " print('held', flush=True); time.sleep(60)",
            str(tmp_path / "k.lock"),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None and holder.stdout.readline().strip() == "held"
        builder = Counting()
        with pytest.raises(filelock.Timeout):
            sb.build_once(tmp_path, "k", builder, timeout=0.5)
        assert builder.calls == 0
    finally:
        holder.kill()
        holder.wait()


def test_an_unsafe_key_is_refused(tmp_path: Path) -> None:
    for key in ("", "../escape", "a/b", ".hidden"):
        with pytest.raises(ValueError):
            sb.build_once(tmp_path, key, Counting(), timeout=1)


# ----------------------------------------------------------------------------- S1: the console wiring


@pytest.fixture
def fake_artifacts(tmp_path: Path) -> Iterator[tuple[Any, Path]]:
    """A `SharedConsoleBuild` whose check and bundle were already made (by stand-in builders, no npm)."""
    basetemp = tmp_path / "basetemp"
    basetemp.mkdir()
    handle = sb.SharedConsoleBuild(basetemp)
    digest = sb.sources_digest()

    def check(work: Path) -> None:
        copy = work / "console"
        (copy / "dist").mkdir(parents=True)
        (copy / "dist" / "index.html").write_text("<html></html>", encoding="utf-8")
        (copy / "package-lock.json").write_text('{"lock": 1}', encoding="utf-8")
        (copy / "node_modules").symlink_to(sb.CONSOLE / "node_modules", target_is_directory=True)
        (work / "package-lock.before.json").write_text('{"lock": 1}', encoding="utf-8")
        steps = [
            {"name": n, "status": "passed", "seconds": 1.0, "exit_code": 0, "tail": ""}
            for n in ("typecheck", "lint", "test", "build", "check:api", "dist")
        ]
        report = {"reason": None, "message": "", "node": "v22.20.0", "npm": "10.9.3", "steps": steps}
        (work / "report.json").write_text(json.dumps(report), encoding="utf-8")

    def bundle(work: Path) -> None:
        (work / "dist" / "assets").mkdir(parents=True)
        (work / "dist" / "index.html").write_text("<html>shared</html>", encoding="utf-8")
        (work / "dist" / "assets" / "app.js").write_text("console.log(1)", encoding="utf-8")
        (work / "build.json").write_text(
            json.dumps({"returncode": 0, "timed_out": False, "tail": ""}), encoding="utf-8"
        )

    sb.build_once(handle.shared, f"console-check-{digest}", check, timeout=10)
    sb.build_once(handle.shared, f"console-bundle-{digest}", bundle, timeout=10)
    yield handle, handle.shared


def test_each_module_gets_its_own_copy_of_the_checked_console(
    fake_artifacts: tuple[Any, Path], tmp_path: Path
) -> None:
    from mlops_factory.console.webcheck import ALL_STEPS

    handle, shared = fake_artifacts
    a = handle.check_copy(tmp_path / "a" / "console")
    b = handle.check_copy(tmp_path / "b" / "console")
    assert a.copy != b.copy and a.report.console_dir == a.copy
    assert a.report.ok and [s.name for s in a.report.steps] == list(ALL_STEPS)
    assert a.lock_before == (a.copy / "package-lock.json").read_bytes()
    # node_modules is linked to the real installation, never copied
    assert (a.copy / "node_modules").is_symlink()
    assert (a.copy / "node_modules").readlink() == sb.CONSOLE / "node_modules"
    # a module that rebuilds in its copy changes neither the other module's copy nor the shared result
    (a.copy / "dist" / "index.html").write_text("changed by module a", encoding="utf-8")
    assert (b.copy / "dist" / "index.html").read_text(encoding="utf-8") == "<html></html>"
    done = shared / f"console-check-{sb.sources_digest()}"
    assert (done / "console" / "dist" / "index.html").read_text(encoding="utf-8") == "<html></html>"


def test_a_failed_shared_check_reaches_every_module_as_a_failure(tmp_path: Path) -> None:
    basetemp = tmp_path / "bt"
    basetemp.mkdir()
    handle = sb.SharedConsoleBuild(basetemp)

    def failing(work: Path) -> None:
        (work / "console").mkdir()
        (work / "package-lock.before.json").write_text("{}", encoding="utf-8")
        steps = [{"name": "typecheck", "status": "failed", "seconds": 1.0, "exit_code": 2, "tail": "TS2322"}]
        steps += [
            {"name": n, "status": "not_run", "seconds": 0.0, "exit_code": None, "tail": ""}
            for n in ("lint", "test", "build", "check:api", "dist")
        ]
        data = {
            "reason": "check_failed",
            "message": "typecheck failed",
            "node": "v22",
            "npm": "10",
            "steps": steps,
        }
        (work / "report.json").write_text(json.dumps(data), encoding="utf-8")

    sb.build_once(handle.shared, f"console-check-{sb.sources_digest()}", failing, timeout=10)
    report = handle.check_copy(tmp_path / "m" / "console").report
    assert not report.ok and report.exit_code != 0 and report.steps[0].tail == "TS2322"


def test_the_e2e_build_dist_stand_in_copies_the_shared_bundle(
    fake_artifacts: tuple[Any, Path], tmp_path: Path
) -> None:
    from mlops_factory.console.static import validate_dist

    handle, _ = fake_artifacts
    calls: list[Path] = []

    def original(console_dir: Path, out: Path, env: Any, *, timeout_s: float = 300.0) -> list[str]:
        calls.append(Path(console_dir))
        return ["the real build_dist ran"]

    build_dist = handle.e2e_build_dist(original)
    out = tmp_path / "work" / "dist"
    problems = build_dist(sb.CONSOLE, out, {})
    assert calls == [], "the repository's console uses the shared bundle"
    assert (out / "index.html").read_text(encoding="utf-8") == "<html>shared</html>"
    assert problems == validate_dist(out)  # what build_dist returns after a good build
    other = tmp_path / "another-console"
    assert build_dist(other, tmp_path / "o", {}) == ["the real build_dist ran"] and calls == [other]


def test_a_failed_shared_bundle_is_the_same_refusal_as_build_dist(tmp_path: Path) -> None:
    basetemp = tmp_path / "bt"
    basetemp.mkdir()
    handle = sb.SharedConsoleBuild(basetemp)

    def failed(work: Path) -> None:
        (work / "build.json").write_text(
            json.dumps({"returncode": 1, "timed_out": False, "tail": "error TS"}), encoding="utf-8"
        )

    sb.build_once(handle.shared, f"console-bundle-{sb.sources_digest()}", failed, timeout=10)
    out = tmp_path / "dist"
    problems = handle.e2e_build_dist(lambda *a, **k: [])(sb.CONSOLE, out, {})
    assert problems == ["npm run build failed (exit 1): error TS"]
    assert not out.exists()
    bundle = handle.bundle(tmp_path / "module-dist")
    assert not bundle.built and bundle.returncode == 1


E2E_PROJECT_CONFTEST = """
import importlib.util
import os
import sys

NAME = "factory_tests_support_shared_build"
spec = importlib.util.spec_from_file_location(NAME, os.environ["SHARED_BUILD"])
shared_build = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = shared_build
spec.loader.exec_module(shared_build)
shared_console_build = shared_build.shared_console_build  # re-exported exactly as the conftests do
shared_e2e_bundle = shared_build.shared_e2e_bundle
"""

E2E_PROJECT_TEST = """
import json

from mlops_factory.console import e2echeck

sb = __import__("sys").modules["factory_tests_support_shared_build"]


def fake_bundle(work):
    (work / "dist").mkdir()
    (work / "dist" / "index.html").write_text("<html>shared</html>", encoding="utf-8")
    (work / "build.json").write_text(json.dumps({"returncode": 0, "timed_out": False, "tail": ""}))


def test_prepare_stack_gets_the_shared_bundle(shared_console_build, tmp_path):
    # the session's bundle, made here by a stand-in builder (no npm), as the first caller would make it
    key = f"console-bundle-{sb.sources_digest()}"
    sb.build_once(shared_console_build.shared, key, fake_bundle, timeout=10)
    problems = e2echeck.build_dist(sb.CONSOLE, tmp_path / "dist", {})  # what prepare_stack calls
    assert (tmp_path / "dist" / "index.html").read_text(encoding="utf-8") == "<html>shared</html>"
    assert problems == e2echeck.validate_dist(tmp_path / "dist")


def test_another_console_still_reaches_the_real_build_dist(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "npm").write_text("#!/bin/sh\\necho fake npm ran\\nexit 3\\n", encoding="utf-8")
    (bin_dir / "npm").chmod(0o755)
    other = tmp_path / "other-console"
    other.mkdir()
    problems = e2echeck.build_dist(other, tmp_path / "out", {"PATH": str(bin_dir)})
    assert problems and problems[0].startswith("npm run build failed (exit 3)"), problems
    assert "fake npm ran" in problems[0]
"""


def test_the_conftest_fixture_makes_prepare_stack_use_the_shared_bundle(tmp_path: Path) -> None:
    """The browser modules call `e2echeck.prepare_stack`, which calls the module-level `build_dist`: the
    session fixture the conftests re-export replaces it (autouse) for the repository's console only."""
    integration = _load(CONFTEST, "factory_tests_integration_conftest_unit")
    assert integration.shared_e2e_bundle is sb.shared_e2e_bundle
    assert integration.shared_console_build is sb.shared_console_build
    project = tmp_path / "e2e"
    project.mkdir()
    (project / "pytest.ini").write_text("[pytest]\naddopts =\n", encoding="utf-8")
    (project / "conftest.py").write_text(E2E_PROJECT_CONFTEST, encoding="utf-8")
    (project / "test_e2e_bundle.py").write_text(E2E_PROJECT_TEST, encoding="utf-8")
    result = run_pytest(project, f"--basetemp={tmp_path / 'bt'}")
    no_failures(result)
    assert passed(result) == 2


def test_the_console_modules_take_the_shared_build() -> None:
    for module, fixture, shared in (
        ("test_y03_web_build", "built", "check_copy"),
        ("test_y04_views", "built", "check_copy"),
        ("test_y09_open_read_ui", "built", "check_copy"),
        ("test_y12_theme", "bundle", "bundle"),
        ("test_y13_info_chips", "bundle", "bundle"),
    ):
        called = fixture_calls(ROOT / "tests" / "integration" / f"{module}.py", fixture)
        assert f"shared_console_build.{shared}" in called, (module, called)
        assert not called & {"run_console_check", "subprocess.run"}, f"{module}.{fixture} still builds itself"


def fixture_calls(path: Path, name: str) -> set[str]:
    """The dotted names called in the body of the module-level function `name` of `path`."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    (func,) = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    return {ast.unparse(n.func) for n in ast.walk(func) if isinstance(n, ast.Call)}


# ----------------------------------------------------------------------------- S1: one build per real session

# Cheap tests of the real console modules: each one only needs the module fixture that asks for the shared
# check or bundle (or, for the browser modules, `prepare_stack`). With FACTORY_I02_FAKE_BUILDS=1 the builders
# record their run and leave a FAILED result at once, so these tests fail fast; only the counts matter here.
REAL_CONSUMERS = (
    "tests/integration/test_y03_web_build.py::test_console_check_runs_every_step_offline_and_passes",
    "tests/integration/test_y03_web_build.py::test_built_bundle_names_no_external_origin_and_nothing_inline",
    "tests/integration/test_y04_views.py::test_console_check_passes_on_the_views",
    "tests/integration/test_y09_open_read_ui.py::test_console_check_passes_on_the_open_read_ui",
    "tests/integration/test_y12_theme.py::test_the_bundle_is_acceptable_to_the_console_server",
    "tests/integration/test_y13_info_chips.py::test_the_bundle_with_the_chips_is_acceptable_to_the_console_server",
    "tests/integration/test_y38_console_fixture_project.py::test_quick_and_tracking_hold_the_planted_runs",
    "tests/security/test_y07_console_security.py::test_every_route_is_covered",
)


@pytest.mark.timeout(900)
def test_a_real_parallel_session_builds_one_check_and_one_bundle(tmp_path: Path) -> None:
    """The real console modules (Y03, Y04, Y09, Y12, Y13, the Y38 browser module and the Y07 security
    module) under `-n 4` in the repository: one check and one bundle are built, for one digest, and every
    module's fixture asked for them (from more than one worker)."""
    bt = tmp_path / "bt"
    result = run_pytest(
        ROOT, "-n", "4", f"--basetemp={bt}", *REAL_CONSUMERS, timeout=840, extra_env={sb.FAKE_ENV: "1"}
    )
    assert result.returncode is not None, "the run hung: " + result.stdout[-3000:]
    assert "fake build (I02 test)" in result.stdout, result.stdout[
        -3000:
    ]  # the fixtures read the shared result
    for kind, min_calls in (("check", 3), ("bundle", 4)):
        builds = sorted(bt.glob(f"console-{kind}-*.builds"))
        calls = sorted(bt.glob(f"console-{kind}-*.calls"))
        assert len(builds) == 1 and len(calls) == 1, (kind, builds, calls)  # one digest for every caller
        assert builds[0].name.removesuffix(".builds") == f"console-{kind}-{sb.sources_digest()}"
        assert len(builds[0].read_text(encoding="utf-8").splitlines()) == 1, kind
        callers = calls[0].read_text(encoding="utf-8").splitlines()
        assert len(callers) >= min_calls, (kind, callers)
    every_call = [line.split()[0] for f in bt.glob("console-*.calls") for line in f.read_text().splitlines()]
    assert len(set(every_call)) >= 2 and all(w.startswith("gw") for w in every_call), every_call


def test_the_waits_fit_well_inside_a_feature_verify() -> None:
    """pytest-timeout (300 s by default) would stop a waiter before the lock's own limit could apply, so the
    test that sets up a waiting fixture gets a little more than the wait; both stay far below the 1800 s
    deadline of a feature verify (a hung test must time out with a traceback, not at the deadline)."""
    assert sb.CHECK_WAIT_S < sb.CHECK_TEST_TIMEOUT_S <= 900
    assert sb.BUNDLE_WAIT_S < sb.BUNDLE_TEST_TIMEOUT_S <= 900


TIMEOUT_PROJECT_CONFTEST = """
import importlib.util
import os
import sys

NAME = "factory_tests_support_shared_build"
spec = importlib.util.spec_from_file_location(NAME, os.environ["SHARED_BUILD"])
shared_build = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = shared_build
spec.loader.exec_module(shared_build)
shared_console_build = shared_build.shared_console_build  # re-exported as tests/integration/conftest.py does
shared_e2e_bundle = shared_build.shared_e2e_bundle
pytest_runtest_protocol = shared_build.pytest_runtest_protocol
"""

TIMEOUT_FIXTURES = """
import pytest
import pytest_timeout

import factory_tests_support_shared_build as sb  # noqa: F401  (loaded by the conftest)


@pytest.fixture(scope="module")
def built(shared_console_build):
    return shared_console_build


@pytest.fixture(scope="module")
def bundle(shared_console_build):
    return shared_console_build


def settings(request):
    return pytest_timeout._get_item_settings(request.node)  # what pytest-timeout itself applies
"""

TIMEOUT_TESTS = {
    "test_a_plain.py": """
def test_first_user_of_built_sets_it_up(built, request):
    assert settings(request).timeout == sb.CHECK_TEST_TIMEOUT_S


def test_a_later_user_keeps_the_default(built, request):
    assert settings(request).timeout == 300


def test_first_user_of_bundle_sets_it_up(bundle, request):
    assert settings(request).timeout == sb.BUNDLE_TEST_TIMEOUT_S


def test_no_waiting_fixture_keeps_the_default(request):
    assert settings(request).timeout == 300
""",
    "test_b_method.py": """
@pytest.mark.timeout(30, method="thread")
def test_the_own_method_is_kept(built, request):
    assert settings(request).timeout == sb.CHECK_TEST_TIMEOUT_S
    assert settings(request).method == "thread"
""",
    "test_c_larger.py": """
@pytest.mark.timeout(5000)
def test_a_larger_timeout_is_kept(built, request):
    assert settings(request).timeout == 5000
""",
}


def test_only_the_test_that_sets_up_a_waiting_fixture_gets_the_longer_timeout(tmp_path: Path) -> None:
    project = tmp_path / "timeouts"
    project.mkdir()
    (project / "pytest.ini").write_text("[pytest]\naddopts =\ntimeout = 300\n", encoding="utf-8")
    (project / "conftest.py").write_text(TIMEOUT_PROJECT_CONFTEST, encoding="utf-8")
    for name, body in TIMEOUT_TESTS.items():
        (project / name).write_text(TIMEOUT_FIXTURES + body, encoding="utf-8")
    result = run_pytest(project, f"--basetemp={tmp_path / 'bt'}", "-p", "no:xdist", "-p", "no:randomly")
    no_failures(result)
    assert passed(result) == 6


PATCH_SCOPE_PROJECT = {
    "a_integration/conftest.py": TIMEOUT_PROJECT_CONFTEST,
    "a_integration/test_browser.py": """
from mlops_factory.console import e2echeck


def test_the_browser_module_sees_the_shared_bundle_stand_in():
    assert e2echeck.build_dist.__module__ == "factory_tests_support_shared_build"
""",
    "b_unit/test_after.py": """
from mlops_factory.console import e2echeck


def test_a_later_module_elsewhere_sees_the_real_build_dist():
    assert e2echeck.build_dist.__module__ == "mlops_factory.console.e2echeck", e2echeck.build_dist
""",
}


def test_the_build_dist_stand_in_ends_with_the_module_that_needed_it(tmp_path: Path) -> None:
    """The stand-in holds while a module of tests/integration or tests/security runs; tests/unit and
    tests/scenarios modules that the same worker runs later see the real `build_dist`."""
    project = tmp_path / "scope"
    for rel, body in PATCH_SCOPE_PROJECT.items():
        (project / rel).parent.mkdir(parents=True, exist_ok=True)
        (project / rel).write_text(body, encoding="utf-8")
    (project / "pytest.ini").write_text("[pytest]\naddopts =\n", encoding="utf-8")
    result = run_pytest(project, f"--basetemp={tmp_path / 'bt'}", "-p", "no:xdist", "-p", "no:randomly")
    no_failures(result)
    assert passed(result) == 2


# ----------------------------------------------------------------------------- S2: xdist_group

# What tests/conftest.py does (I02): `-n N` defaults to loadgroup before xdist picks `load`, and the plugin
# object is registered. WITH_PLUGIN=0 leaves both out (pytest-xdist 3.8 as it is).
GROUP_CONFTEST = """
import importlib.util
import os
import sys

import pytest

spec = importlib.util.spec_from_file_location("xdist_groups_under_test", os.environ["XDIST_GROUPS"])
xdist_groups = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = xdist_groups
spec.loader.exec_module(xdist_groups)
ON = os.environ.get("WITH_PLUGIN") == "1"


@pytest.hookimpl(tryfirst=True)
def pytest_cmdline_main(config):
    if ON:
        xdist_groups.default_to_loadgroup(config)


def pytest_configure(config):
    if ON:
        xdist_groups.register(config)
"""

GROUP_MODULE = """
import os
import time
from pathlib import Path

import pytest

OUT = Path(__file__).with_name("ran-on.txt")


def record(group, request):
    time.sleep(0.2)
    with OUT.open("a") as out:
        out.write(f"{group} {os.environ.get('PYTEST_XDIST_WORKER', 'main')} {request.node.nodeid}\\n")


@pytest.mark.xdist_group("g")
@pytest.mark.parametrize("n", range(8))
def test_in_g(n, request):
    record("g", request)


@pytest.mark.xdist_group(name="h")
@pytest.mark.parametrize("n", range(4))
def test_in_h(n, request):
    record("h", request)


@pytest.mark.parametrize("n", range(4))
def test_in_no_group(n, request):
    record("-", request)
"""

GROUPED_TESTS = 16


def group_project(root: Path, module: str = GROUP_MODULE) -> Path:
    root.mkdir()
    (root / "pytest.ini").write_text("[pytest]\naddopts =\n", encoding="utf-8")
    (root / "conftest.py").write_text(GROUP_CONFTEST, encoding="utf-8")
    (root / "test_grouped.py").write_text(module, encoding="utf-8")
    return root


def run_grouped(tmp_path: Path, *args: str, plugin: bool) -> dict[str, set[str]]:
    """Run the 16 tests; {group: the workers that ran its tests}. Node ids must be the plain ones."""
    project = group_project(tmp_path / "p")
    result = run_pytest(project, *args, timeout=300, extra_env={"WITH_PLUGIN": "1" if plugin else "0"})
    no_failures(result)
    assert passed(result) == GROUPED_TESTS, result.stdout[-2000:]
    rows = [line.split(" ", 2) for line in (project / "ran-on.txt").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == GROUPED_TESTS
    assert all("@" not in nodeid for _, _, nodeid in rows), "node ids must not change (evidence matches them)"
    by_group: dict[str, set[str]] = {}
    for group, worker, _ in rows:
        by_group.setdefault(group, set()).add(worker)
    return by_group


def test_the_cause_loadgroup_alone_spreads_a_group_under_pytest_9(tmp_path: Path) -> None:
    """Without the remedy, `--dist loadgroup` does not keep a group together: xdist 3.8 writes the group
    into `item._nodeid`, which pytest 9.2 no longer reads (`nodeid` comes from `item._id`)."""
    import xdist

    by_group = run_grouped(tmp_path, "-n", "4", "--dist", "loadgroup", plugin=False)
    assert len(by_group["g"]) >= 2, (
        f"group g ran on one worker without the remedy (pytest {pytest.__version__}, "
        f"xdist {xdist.__version__}): xdist may group again by itself; "
        "tests/support/xdist_groups.py could then be dropped"
    )


def test_without_the_remedy_n_alone_is_dist_load_which_ignores_groups(tmp_path: Path) -> None:
    by_group = run_grouped(tmp_path, "-n", "4", plugin=False)
    assert len(by_group["g"]) >= 2, by_group


def test_with_the_remedy_n_alone_keeps_each_group_on_one_worker(tmp_path: Path) -> None:
    """The default for `-n N` (what `make test`, `factory verify` and the Makefile pass) is loadgroup."""
    by_group = run_grouped(tmp_path, "-n", "4", plugin=True)
    assert len(by_group["g"]) == 1 and len(by_group["h"]) == 1, by_group


def test_with_the_remedy_loadgroup_keeps_each_group_on_one_worker(tmp_path: Path) -> None:
    by_group = run_grouped(tmp_path, "-n", "4", "--dist", "loadgroup", plugin=True)
    assert len(by_group["g"]) == 1 and len(by_group["h"]) == 1, by_group
    assert by_group["g"] | by_group["h"] <= {"gw0", "gw1", "gw2", "gw3"}


def test_an_explicit_dist_load_is_kept_with_the_remedy(tmp_path: Path) -> None:
    by_group = run_grouped(tmp_path, "-n", "4", "--dist", "load", plugin=True)
    assert len(by_group["g"]) >= 2, by_group


@pytest.mark.parametrize("args", [(), ("-n", "0"), ("-p", "no:xdist")], ids=["no-n", "n0", "no-xdist"])
def test_the_remedy_is_harmless_without_workers(tmp_path: Path, args: tuple[str, ...]) -> None:
    by_group = run_grouped(tmp_path, *args, plugin=True)
    assert set().union(*by_group.values()) == {"main"}


CRASH_MODULE = """
import os
from pathlib import Path

import pytest

OUT = Path(__file__).with_name("ran-on.txt")


def record(name):
    with OUT.open("a") as out:
        out.write(name + "\\n")


@pytest.mark.parametrize("n", range(6))
def test_ok(n):
    record(f"ok{n}")


def test_crash():
    record("crash")
    os._exit(3)  # the worker dies in the middle of a test


@pytest.mark.xdist_group("g")
def test_group_crash():
    record("group-crash")
    os._exit(3)


@pytest.mark.xdist_group("g")
@pytest.mark.parametrize("n", range(3))
def test_group_after_the_crash(n):
    record(f"group{n}")
"""


@pytest.mark.parametrize("workers", ["2", "4"])
def test_a_crashed_worker_fails_its_test_once_and_the_run_ends(tmp_path: Path, workers: str) -> None:
    """xdist 3.8's scope schedulers put the whole workload of a dead worker back: the crashed test ran and
    failed again, and `-n 2` hung. The remedy reports it failed once, runs every other test once, ends."""
    project = group_project(tmp_path / "p", CRASH_MODULE)
    result = run_pytest(project, "-n", workers, timeout=300, extra_env={"WITH_PLUGIN": "1"})
    assert result.returncode is not None, "the run hung after a worker crash: " + result.stdout[-3000:]
    assert result.returncode == 1, result.stdout[-3000:]
    assert re.search(r"\b2 failed, 9 passed\b", result.stdout), result.stdout[-3000:]
    ran = sorted((project / "ran-on.txt").read_text(encoding="utf-8").split())
    expected = ["crash", "group-crash", "group0", "group1", "group2", *[f"ok{n}" for n in range(6)]]
    assert ran == sorted(expected), ran  # every test exactly once: no rerun, none lost


def test_the_groups_reader_takes_the_marks_as_xdist_names_them(tmp_path: Path) -> None:
    xg = _load(XDIST_GROUPS, "factory_tests_support_xdist_groups_unit")
    (tmp_path / "gw0.json").write_text(json.dumps({"a.py::t": "g"}), encoding="utf-8")
    (tmp_path / "gw1.json").write_text(json.dumps({"a.py::u": "h"}), encoding="utf-8")
    assert xg.read_groups(tmp_path) == {"a.py::t": "g", "a.py::u": "h"}


# ----------------------------------------------------------------------------- S2: the repository

CHEAP = "tests/unit/test_i02_shared_console_build.py::test_an_unsafe_key_is_refused"


def addopts() -> list[str]:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return shlex.split(data["tool"]["pytest"]["ini_options"]["addopts"])


def test_the_repository_has_no_dist_in_addopts() -> None:
    """`--dist` is an xdist option: in addopts it would make every `-p no:xdist` run a usage error."""
    assert not [a for a in addopts() if a == "--dist" or a.startswith("--dist=")], addopts()


@pytest.mark.parametrize(
    ("args", "scheduler"),
    [(("-n", "2"), "MarkedGroupScheduling"), (("-n", "2", "--dist", "load"), "LoadScheduling")],
    ids=["n-alone", "explicit-load"],
)
def test_the_repository_schedules_n_alone_by_group(
    tmp_path: Path, args: tuple[str, ...], scheduler: str
) -> None:
    """`make test`, `factory verify` and the Makefile pass only `-n N`: in this repository that is the
    group-aware scheduler (tests/conftest.py); an explicit `--dist` is kept."""
    result = run_pytest(ROOT, "-vv", *args, f"--basetemp={tmp_path / 'bt'}", CHEAP, timeout=180)
    no_failures(result)
    assert f"scheduling tests via {scheduler}" in result.stdout, result.stdout[-2000:]


def test_the_repository_still_runs_with_xdist_disabled(tmp_path: Path) -> None:
    result = run_pytest(ROOT, "-p", "no:xdist", f"--basetemp={tmp_path / 'bt'}", CHEAP, timeout=180)
    no_failures(result)
    assert passed(result) == 1


def test_the_repository_registers_the_remedy(request: pytest.FixtureRequest) -> None:
    """`tests/conftest.py` registers tests/support/xdist_groups.py in every pytest process of the repo."""
    assert request.config.pluginmanager.get_plugin("factory-xdist-groups") is not None


def test_the_verify_harness_adds_no_dist_of_its_own() -> None:
    from mlops_factory.contracts.tasks import VerifyCommand
    from mlops_factory.harness.tasks import _argv

    argv = _argv(VerifyCommand(name="pytest", kind="pytest", args=["-n", "4", "tests/unit"]), None)
    assert not [a for a in argv if a == "--dist" or a.startswith("--dist=")], argv
    assert argv[-3:] == ["-n", "4", "tests/unit"]
