"""The one serial re-run of only the failed tests of a pytest verify command (H20, ADR-0089 decision 3).

The policy: a pytest command that exits exactly 1, with 1 to `RERUN_LIMIT` tests that failed in their call,
has those tests run once more, serially, under the same deadline. The first failure counts as passed only if
the re-run exits 0 and every one of those ids passed in it; both commands stay in the evidence. A test run
alone must be able to show the same failure again, so there is no re-run
- after a timeout or another exit code, or when the sources changed;
- after any error (setup, teardown, a crashed worker): a module or session fixture's teardown error is
  charged to whichever test ran last, which may not even use the fixture;
- after a collection error, or when a collected test has no outcome (a crashed worker can leave tests unrun);
- when pytest's rootdir is not the project root (a nested ini file: the ids would name other tests);
- when the project's own code hooks the end of the session or its run loop (`GATE_HOOKS`): such a gate can
  fail the session for a reason that one test alone does not trigger.

`passed_on_rerun` is what `evidence.judge` accepts: it is decided from the recorded commands alone, so a
record that only claims a re-run does not pass.

This module is also the pytest plugin (`-p mlops_factory.harness.rerun`) that records what `pytest_report`
does not: failed collections, the ids collected, the rootdir and the project's session gates. It must not
import pytest: product code imports it through `evidence`.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol


class _Command(Protocol):
    """The fields of `harness.evidence.CommandResult` this module reads. Not imported: `evidence`
    imports this module, and a type-only import back would close an import cycle (P02)."""

    @property
    def name(self) -> str: ...
    @property
    def argv(self) -> list[str]: ...
    @property
    def exit_code(self) -> int: ...
    @property
    def retried_by(self) -> str | None: ...
    @property
    def failed_tests(self) -> list[str]: ...
    @property
    def passed_tests(self) -> list[str]: ...
    @property
    def error_count(self) -> int: ...


RERUN_LIMIT = 10
RERUN_SUFFIX = " [serial rerun of failed]"
COLLECTION_OPTION = "--factory-collection"
GATE_HOOKS = ("pytest_sessionfinish", "pytest_runtestloop", "pytest_terminal_summary")

# options of a verify command that take their value as the next argument (anything else that does not start
# with "-" is a test target, which a re-run replaces by the failed ids)
_VALUE_OPTIONS = ("-W", "-r", "--tb", "--timeout", "--durations", "--durations-min", "--capture", "--color")
_DISTRIBUTION = ("-n", "--numprocesses", "--dist", "--maxprocesses", "--max-worker-restart")


def rerun_name(name: str) -> str:
    return name + RERUN_SUFFIX


def rerun_options(args: list[str]) -> list[str]:
    """The options of a pytest verify command without its targets and its distribution, then `-n 0`."""
    out: list[str] = []
    rest = iter(args)
    for a in rest:
        if a in _DISTRIBUTION:
            next(rest, None)
        elif a.startswith("-n") or a.split("=", 1)[0] in _DISTRIBUTION:
            continue
        elif a in _VALUE_OPTIONS:
            out += [a, next(rest, "")]
        elif a.startswith("-"):
            out.append(a)
    return [*out, "-n", "0"]


def plugin_args(collection: Path) -> list[str]:
    return ["-p", __name__, f"{COLLECTION_OPTION}={collection}"]


def _rerunnable(ids: list[str]) -> bool:
    """1 to `RERUN_LIMIT` distinct individual test ids."""
    return 1 <= len(ids) <= RERUN_LIMIT and len(set(ids)) == len(ids) and all("::" in i for i in ids)


def error_count(outcomes: dict[str, str]) -> int:
    return sum(o == "error" for o in outcomes.values())


def _seen(collection: Path, root: Path) -> dict[str, Any] | None:
    """What the plugin recorded, if pytest ran with `root` as its rootdir; else None (nothing is known)."""
    try:
        doc = json.loads(collection.read_text(encoding="utf-8"))
        seen = {k: list(doc[k]) for k in ("errors", "collected", "gates")}
        return seen if os.path.samefile(str(doc["rootdir"]), root) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def ran_at_root(collection: Path, root: Path) -> bool:
    """Whether the ids of that run name tests as seen from the project root."""
    return _seen(collection, root) is not None


def eligible_failures(exit_code: int, outcomes: dict[str, str], collection: Path, root: Path) -> list[str]:
    """The sorted ids to run again after a command, or nothing when the policy does not allow a re-run."""
    if exit_code != 1 or error_count(outcomes):
        return []
    seen = _seen(collection, root)
    if seen is None or seen["errors"] or seen["gates"]:
        return []
    failed = sorted(n for n, o in outcomes.items() if o == "failed")
    collected = set(seen["collected"])
    if not _rerunnable(failed):
        return []
    if not set(failed) <= collected or not collected <= outcomes.keys():
        return []
    return failed


def passed_on_rerun(commands: Sequence[_Command], index: int) -> bool:
    """Whether the non-zero command at `index` is answered by the serial re-run recorded right after it."""
    first = commands[index]
    if first.exit_code != 1 or first.error_count or first.retried_by != rerun_name(first.name):
        return False
    if index + 1 >= len(commands) or not _rerunnable(first.failed_tests):
        return False
    again = commands[index + 1]
    if again.name != first.retried_by or again.exit_code != 0 or again.error_count or "--" not in again.argv:
        return False
    ran = again.argv[again.argv.index("--") + 1 :]
    wanted = sorted(first.failed_tests)
    return sorted(ran) == wanted and sorted(again.passed_tests) == wanted


def flaky_tests(commands: Sequence[_Command]) -> list[str]:
    """The tests that failed and then passed in the serial re-run."""
    return sorted({t for i, c in enumerate(commands) if passed_on_rerun(commands, i) for t in c.failed_tests})


# ------------------------------------------------------------------- pytest plugin

_errors: list[str] = []
_collected: set[str] = set()


def pytest_addoption(parser: Any) -> None:
    parser.addoption(COLLECTION_OPTION, default=None, help="write failed collections and collected ids here")


def pytest_collectreport(report: Any) -> None:
    if report.failed:
        _errors.append(report.nodeid)


def pytest_collection_finish(session: Any) -> None:
    _collected.update(item.nodeid for item in session.items)  # empty in an xdist controller


class _XdistCollection:
    """Registered only with xdist: the hook is unknown to pytest without it, which would break the run."""

    def pytest_xdist_node_collection_finished(self, node: Any, ids: list[str]) -> None:
        _collected.update(ids)


def pytest_configure(config: Any) -> None:
    if config.pluginmanager.hasplugin("xdist"):
        config.pluginmanager.register(_XdistCollection(), "factory-rerun-xdist")


def _project_gates(config: Any) -> list[str]:
    """The `GATE_HOOKS` implemented by a conftest or by other code under the rootdir (installed packages and
    the factory's own plugins aside)."""
    root, own = Path(config.rootpath).resolve(), Path(__file__).resolve().parent
    found = []
    for hook in GATE_HOOKS:
        for impl in getattr(config.pluginmanager.hook, hook).get_hookimpls():
            code = getattr(impl.function, "__code__", None)
            file = Path(code.co_filename).resolve() if code else None
            if file is not None and (file.parent == own or "site-packages" in file.parts):
                continue
            if file is None or file.name == "conftest.py" or file.is_relative_to(root):
                found.append(f"{hook}: {impl.plugin_name}")
    return found


def pytest_sessionfinish(session: Any, exitstatus: Any) -> None:
    path = session.config.getoption(COLLECTION_OPTION)
    if path and not hasattr(session.config, "workerinput"):  # controller only
        seen = {
            "errors": _errors,
            "collected": sorted(_collected),
            "rootdir": str(session.config.rootpath),
            "gates": _project_gates(session.config),
        }
        Path(path).write_text(json.dumps(seen), encoding="utf-8")
