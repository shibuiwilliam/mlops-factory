"""Build an expensive test artifact once per pytest session, across pytest-xdist workers (I02, ADR-0078).

The console tests used to run `console-check` or `vite build` in a module-scoped fixture, so every worker
that ran a test of such a module built again (18 builds, 4,548 s summed in one integration run). Here the
first caller builds under a file lock in the directory every worker of the session shares; the others wait
for it and reuse the result. Nothing about what is checked changes: each test module still gets its OWN copy
of the shared result (a module that reruns a tool in its copy cannot race another), and the shared result is
never written by a test.

Protocol of `build_once` (the only primitive; the console helpers below use it):

* one lock file per key (`<key>.lock`) in the shared directory; the waiter's timeout is explicit;
* the builder writes into a fresh temporary directory; the completion marker is written LAST, then the
  directory is renamed to `<key>` (atomic on one file system), so `<key>` exists only when it is complete;
* a builder that raises (or a worker that dies: the lock is released with the process) leaves no `<key>`
  and no marker, and the next caller builds again. A failed attempt's directory is left where it is (it may
  hold a symlink to `console/node_modules`; nothing here deletes anything).

A failure of the shared check is now one correlated result: the three modules that read it (Y03, Y04,
Y09) all fail together, with the same report, where before each module ran its own check (and a flaky step
could fail one module only). That is stricter, not weaker: no module can pass on a check that failed.

Waiting has explicit limits: a waiter's lock gives up after `CHECK_WAIT_S`/`BUNDLE_WAIT_S` with
`filelock.Timeout`, and `pytest_runtest_protocol` raises the pytest-timeout of the one test per module and
worker that sets up a waiting fixture (no other test of the module gets a longer limit)
(`tests/integration/conftest.py`) to a value above that wait, so the lock's own message is what a hang shows.
The browser modules wait for the bundle inside `prepare_stack` under their existing per-test limit, as their
own build ran there before (same worst case: one build of at most `BUILD_TIMEOUT_S`).

Every completed build appends one line to `<shared>/<key>.builds` and every request one line to
`<shared>/<key>.calls` (worker and pid), so a run's build count can be read afterwards. The environment
variable `FACTORY_I02_FAKE_BUILDS=1` replaces the two npm builders by stand-ins that record the same lines
and leave a failed result at once (the process-level test of I02 uses it; nothing else sets it).

This file is loaded by path (`tests/` is not a package), e.g. from `tests/integration/conftest.py`.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from filelock import FileLock

MARKER = ".complete"
_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")

CHECK_TIMEOUT_S = 300.0  # per step: the timeout every module gave `run_console_check` before I02
BUILD_TIMEOUT_S = 300.0  # the timeout of `e2echeck.build_dist` and of the modules' `vite build`
# A console-check is about 100-250 s on a loaded Mac and a bundle about 10-60 s. A waiter gives up after
# these many seconds (an explicit `filelock.Timeout`, never a silent skip); the test that sets up a waiting
# fixture gets a pytest-timeout a minute above the wait (`pytest_runtest_protocol`), far below the 1800 s
# deadline of a feature verify. A check slower than the wait fails explicitly instead of hanging.
CHECK_WAIT_S = 600.0
BUNDLE_WAIT_S = 360.0
CHECK_TEST_TIMEOUT_S = 660
BUNDLE_TEST_TIMEOUT_S = 420
FAKE_ENV = "FACTORY_I02_FAKE_BUILDS"

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
# Directories under console/ that are not sources: the installation, bundles and tool caches.
NOT_SOURCES = frozenset({"node_modules", "dist", ".vite", ".vite-cache", "test-results", "playwright-report"})


def shared_dir(basetemp: Path, config: Any) -> Path:
    """The directory every worker of this session shares: the parent of a worker's basetemp
    (`pytest-N/popen-gwK` -> `pytest-N`), or the basetemp itself when this process is not an xdist worker.
    Decided from the config (`workerinput` exists only in a worker), not from `PYTEST_XDIST_WORKER`, which a
    pytest started inside a worker inherits."""
    return basetemp.parent if hasattr(config, "workerinput") else basetemp


def _record(shared: Path, key: str, kind: str) -> None:
    line = f"{os.environ.get('PYTEST_XDIST_WORKER', 'main')} {os.getpid()}\n"
    with (shared / f"{key}.{kind}").open("a", encoding="utf-8") as out:
        out.write(line)


def build_once(shared: Path, key: str, builder: Callable[[Path], None], *, timeout: float) -> Path:
    """The complete directory `shared/key`, built by `builder(tmp)` at most once per key.

    `builder` fills the empty directory it is given; it is called only when no complete result exists.
    Raises `filelock.Timeout` when another caller holds the lock longer than `timeout` seconds."""
    if not _KEY.fullmatch(key):
        raise ValueError(f"not a usable key: {key!r}")
    shared.mkdir(parents=True, exist_ok=True)
    final = shared / key
    with FileLock(str(shared / f"{key}.lock"), timeout=timeout):
        _record(shared, key, "calls")
        if (final / MARKER).is_file():
            return final
        if final.exists():  # cannot happen through this function (it renames only complete results)
            raise RuntimeError(f"{final} exists without its completion marker; not reusing it")
        work = Path(tempfile.mkdtemp(prefix=f"{key}.building-", dir=shared))
        builder(work)
        (work / MARKER).write_text("complete\n", encoding="utf-8")
        os.rename(work, final)
        _record(shared, key, "builds")
        return final


def sources_digest(console: Path = CONSOLE) -> str:
    """SHA-256 over the relative path and bytes of every file of `console/` that is not an installation,
    a bundle or a cache (so the key changes when anything a check or a build reads changes)."""
    h = hashlib.sha256()
    for top, dirs, files in os.walk(console):
        dirs[:] = sorted(d for d in dirs if d not in NOT_SOURCES)
        for name in sorted(files):
            path = Path(top) / name
            if path.is_symlink() or not path.is_file():
                continue
            rel = path.relative_to(console).as_posix()
            h.update(rel.encode("utf-8") + b"\0")
            h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()[:24]


def copy_console(dest: Path, source: Path = CONSOLE) -> Path:
    """A copy of `source` without its installation and bundle, with `node_modules` symlinked to the real one
    (what each console test module did before I02)."""
    shutil.copytree(source, dest, ignore=shutil.ignore_patterns("node_modules", "dist"))
    (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)
    return dest


def no_registry_env() -> dict[str, str]:
    """The environment of the shared npm runs: offline, a registry and proxies that cannot be reached, and
    none of the live-fixture switches of Y04/Y09 (those are set only by the tests that rerun Vitest)."""
    from mlops_factory.console.webcheck import offline_env

    env: dict[str, str] = dict(offline_env(os.environ, sys.executable))
    env["npm_config_registry"] = "http://127.0.0.1:9/"
    env["HTTP_PROXY"] = env["HTTPS_PROXY"] = "http://127.0.0.1:9"
    env.pop("Y04_LIVE_FIXTURES", None)
    env.pop("Y09_LIVE_FIXTURES", None)
    return env


# ------------------------------------------------------------------------------------ console helpers


@dataclass(frozen=True)
class CheckCopy:
    """A module's own copy of the console after the shared `console-check`, and that check's report."""

    copy: Path
    report: Any  # mlops_factory.console.webcheck.CheckReport (its console_dir is this copy)
    lock_before: bytes  # package-lock.json of the copy the check ran on, read before the check


@dataclass(frozen=True)
class Bundle:
    """A module's own copy of the shared production bundle (`npm run build` = `vite build`)."""

    dist: Path
    returncode: int | None
    timed_out: bool
    tail: str  # the end of the build's output (for a failure message)

    @property
    def built(self) -> bool:
        return self.returncode == 0 and not self.timed_out


def _check_builder(work: Path) -> None:
    from mlops_factory.console.webcheck import run_console_check

    copy = copy_console(work / "console")
    lock_before = (copy / "package-lock.json").read_bytes()
    (work / "package-lock.before.json").write_bytes(lock_before)
    report = run_console_check(copy, env=no_registry_env(), timeout_s=CHECK_TIMEOUT_S)
    data = {
        "reason": report.reason,
        "message": report.message,
        "node": report.node,
        "npm": report.npm,
        "steps": [
            {
                "name": s.name,
                "status": s.status,
                "seconds": s.seconds,
                "exit_code": s.exit_code,
                "tail": s.tail,
            }
            for s in report.steps
        ],
    }
    (work / "report.json").write_text(json.dumps(data), encoding="utf-8")


def _bundle_builder(work: Path) -> None:
    from mlops_factory.console.webcheck import _tail, run_in_group

    copy = copy_console(work / "console")
    env = no_registry_env()
    run = run_in_group(
        [
            shutil.which("npm", path=env.get("PATH", "")) or "npm",
            "run",
            "build",
            "--",
            "--outDir",
            str(work / "dist"),
            "--emptyOutDir",
        ],
        cwd=copy,
        env=env,
        timeout_s=BUILD_TIMEOUT_S,
    )
    meta = {"returncode": run.returncode, "timed_out": run.timed_out, "tail": _tail(run.output)}
    (work / "build.json").write_text(json.dumps(meta), encoding="utf-8")


def _fake_check_builder(work: Path) -> None:
    """FACTORY_I02_FAKE_BUILDS: a check that failed at its first step, made at once (no npm)."""
    (work / "console").mkdir()
    (work / "package-lock.before.json").write_bytes(b"")
    steps = [{"name": "typecheck", "status": "failed", "seconds": 0.0, "exit_code": 1, "tail": "fake"}]
    data = {"reason": "check_failed", "message": "fake build (I02 test)", "node": None, "npm": None}
    (work / "report.json").write_text(json.dumps({**data, "steps": steps}), encoding="utf-8")


def _fake_bundle_builder(work: Path) -> None:
    """FACTORY_I02_FAKE_BUILDS: a bundle build that failed, made at once (no npm)."""
    meta = {"returncode": 1, "timed_out": False, "tail": "fake build (I02 test)"}
    (work / "build.json").write_text(json.dumps(meta), encoding="utf-8")


def _copy_tree(source: Path, dest: Path) -> None:
    """Copy without ever following the `node_modules` symlink (it is re-created, never copied)."""
    shutil.copytree(source, dest, symlinks=True, ignore=shutil.ignore_patterns("node_modules"))
    if (source / "node_modules").is_symlink():
        (dest / "node_modules").symlink_to(CONSOLE / "node_modules", target_is_directory=True)


class SharedConsoleBuild:
    """The console-check and the bundle of this session, each made once across workers (lazily: a session
    that runs no console test builds nothing)."""

    def __init__(self, shared: Path) -> None:
        self.shared = shared
        fake = os.environ.get(FAKE_ENV) == "1"
        self._check_builder = _fake_check_builder if fake else _check_builder
        self._bundle_builder = _fake_bundle_builder if fake else _bundle_builder

    def _check_dir(self) -> Path:
        key = f"console-check-{sources_digest()}"
        return build_once(self.shared, key, self._check_builder, timeout=CHECK_WAIT_S)

    def _bundle_dir(self) -> Path:
        key = f"console-bundle-{sources_digest()}"
        return build_once(self.shared, key, self._bundle_builder, timeout=BUNDLE_WAIT_S)

    def check_copy(self, dest: Path) -> CheckCopy:
        """`dest` becomes this module's copy of the checked console (with its `dist/`)."""
        from mlops_factory.console.webcheck import CheckReport, StepResult

        done = self._check_dir()
        _copy_tree(done / "console", dest)
        data = json.loads((done / "report.json").read_text(encoding="utf-8"))
        report = CheckReport(
            console_dir=dest,
            reason=data["reason"],
            message=data["message"],
            node=data["node"],
            npm=data["npm"],
            steps=[StepResult(**s) for s in data["steps"]],
        )
        return CheckCopy(dest, report, (done / "package-lock.before.json").read_bytes())

    def bundle(self, dest: Path) -> Bundle:
        """`dest` becomes this module's copy of the bundle (when the build succeeded)."""
        done = self._bundle_dir()
        meta = json.loads((done / "build.json").read_text(encoding="utf-8"))
        result = Bundle(dest, meta["returncode"], meta["timed_out"], meta["tail"])
        if result.built:
            if dest.exists():  # the build's `--emptyOutDir` would have emptied it
                shutil.rmtree(dest)
            shutil.copytree(done / "dist", dest, symlinks=True)
        return result

    def e2e_build_dist(self, original: Callable[..., list[str]]) -> Callable[..., list[str]]:
        """A stand-in for `console.e2echeck.build_dist`: for the repository's console it copies the shared
        bundle into `out` and returns what `build_dist` returns (the build failure, else `validate_dist` of
        `out`); any other console directory goes to the real function."""

        def build_dist(
            console_dir: Path, out: Path, env: Mapping[str, str], *, timeout_s: float = 300.0
        ) -> list[str]:
            if Path(console_dir).resolve() != CONSOLE.resolve():
                return original(console_dir, out, env, timeout_s=timeout_s)
            from mlops_factory.console.static import validate_dist

            bundle = self.bundle(Path(out))
            if not bundle.built:
                return [f"npm run build failed (exit {bundle.returncode}): {bundle.tail}"]
            return validate_dist(Path(out))

        return build_dist


# ------------------------------------------------------------------------------------ the fixtures
# Defined here once and re-exported by the conftest of every test directory that builds the console
# (`tests/integration/conftest.py`; `tests/security/conftest.py`): `name = shared_build.name`.


@pytest.fixture(scope="session")
def shared_console_build(
    tmp_path_factory: pytest.TempPathFactory, pytestconfig: pytest.Config
) -> SharedConsoleBuild:
    """The lazy handle: `check_copy(dest)` (Y03/Y04/Y09) and `bundle(dest)` (Y12/Y13)."""
    return SharedConsoleBuild(shared_dir(tmp_path_factory.getbasetemp(), pytestconfig))


@pytest.fixture(scope="module", autouse=True)
def shared_e2e_bundle(shared_console_build: SharedConsoleBuild) -> Iterator[None]:
    """`console.e2echeck.build_dist` copies the shared bundle for the repository's console, so every
    `prepare_stack` of the browser checks uses the bundle built once. Another console directory, or a test
    that patches `build_dist` itself, gets what it asked for. Module-scoped: the patch holds only while a
    module of the directory whose conftest re-exports this fixture runs (tests/integration, tests/security),
    so a later module of tests/unit or tests/scenarios on the same worker sees the real `build_dist`."""
    from mlops_factory.console import e2echeck

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(e2echeck, "build_dist", shared_console_build.e2e_build_dist(e2echeck.build_dist))
        yield


def wait_timeout(item: pytest.Item) -> int | None:
    """The pytest-timeout `item` needs because it will set up a fixture that waits for the shared check or
    bundle (None: it sets up none). A fixture waits when it takes `shared_console_build` and is not the
    autouse `shared_e2e_bundle` (read from the fixture's arguments), and it is set up by this test only if it
    has no cached result yet (a module-scoped fixture: the first test of the module on this worker). The
    check's limit applies to the modules' `built` fixtures (Y03/Y04/Y09), the bundle's to the others."""
    info = getattr(item, "_fixtureinfo", None)
    needed = 0
    for name, defs in getattr(info, "name2fixturedefs", {}).items():
        if name == "shared_e2e_bundle" or not defs:
            continue
        fixturedef = defs[-1]
        if "shared_console_build" in fixturedef.argnames and fixturedef.cached_result is None:
            needed = max(needed, CHECK_TEST_TIMEOUT_S if name == "built" else BUNDLE_TEST_TIMEOUT_S)
    return needed or None


def raise_timeout(item: pytest.Item, needed: int) -> None:
    """Make `item`'s pytest-timeout at least `needed` s, keeping the rest of its own marker (`method`,
    `func_only`); a larger timeout it already has is kept."""
    marker = item.get_closest_marker("timeout")
    args = list(marker.args) if marker is not None else []
    kwargs = dict(marker.kwargs) if marker is not None else {}
    current = args[0] if args else kwargs.get("timeout")
    if current is not None and float(current) >= needed:
        return
    if args:
        args[0] = needed
    else:
        kwargs["timeout"] = needed
    item.add_marker(pytest.mark.timeout(*args, **kwargs), append=False)


@pytest.hookimpl(wrapper=True, tryfirst=True)  # outside pytest-timeout's wrapper, which reads the marker
def pytest_runtest_protocol(item: pytest.Item, nextitem: pytest.Item | None) -> Any:
    needed = wait_timeout(item)
    if needed is not None:
        raise_timeout(item, needed)
    return (yield)
