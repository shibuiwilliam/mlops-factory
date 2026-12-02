"""Make `@pytest.mark.xdist_group` work again, and make it the default for `-n N` (I02, ADR-0078 cause 1).

The cause (reproduced in `tests/unit/test_i02_shared_console_build.py`): pytest-xdist 3.8 groups a test
by appending `@<group>` to its node id in the worker, by assigning `item._nodeid`. pytest 9.2 keeps the node
id in `item._id` (a structured `NodeId`) and `item.nodeid` no longer reads `_nodeid`, so the assignment is
lost: the controller's `LoadGroupScheduling` sees no group and spreads a group's tests over every worker,
each of which then builds the module's fixtures again (a console stack and a browser run per worker). With
`-n N` alone the distribution is `load`, which ignores groups anyway.

The remedy keeps node ids unchanged (task evidence matches tests by node id) and uses xdist's public hooks:

* `default_to_loadgroup` (called by `tests/conftest.py`'s `pytest_cmdline_main`, which runs before xdist's):
  `-n N` without `--dist`/`--distload` means `loadgroup` instead of `load`. It is not an `addopts` default,
  because `--dist` is an unknown option when xdist is disabled (`-p no:xdist`);
* controller, `pytest_configure_node`: gives every worker a directory (in `workerinput`);
* worker, `pytest_collection_finish` (before xdist reports the collection): writes `{node id: group}` for
  the collected tests that carry `xdist_group` marks;
* controller, `pytest_xdist_make_scheduler` (only for `--dist loadgroup`): a `LoadGroupScheduling` whose scope
  of a test is its group from those files, else what xdist decides (so a future xdist that appends the suffix
  again still works). The scheduler reads the files when it schedules, i.e. after every worker reported its
  collection.

The scheduler also replaces xdist 3.8's `remove_node` of the scope schedulers: after a worker crash that one
put the whole workload back (the crashed test and the finished ones included), so the crashed test ran and
failed again, finished units were sent as empty work and `-n 2` hung. Here the crashed test is marked done
(xdist reports it as failed once), only units with tests still to run go back to the queue, and the other
workers are rescheduled.

It is registered by `tests/conftest.py` (`pytest_configure`), loaded by path (`tests/` is not a package).
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pytest
from xdist.scheduler import LoadGroupScheduling

KEY = "factory_xdist_groups_dir"


def default_to_loadgroup(config: pytest.Config) -> None:
    """`-n N` (or `-n auto`) with no distribution mode asked for: `loadgroup`. An explicit `--dist`,
    `--distload` or `-n 0` is left alone; nothing happens when xdist is not loaded (no such options)."""
    option = config.option
    if not hasattr(option, "numprocesses") or not hasattr(option, "dist"):
        return
    if option.numprocesses and option.dist == "no" and not getattr(option, "distload", False):
        option.dist = "loadgroup"


def groups_of(items: list[pytest.Item]) -> dict[str, str]:
    """{node id: group} of the items with `xdist_group` marks (the group name as xdist forms it)."""
    out: dict[str, str] = {}
    for item in items:
        names = {
            str(mark.args[0] if mark.args else mark.kwargs.get("name", "default"))
            for mark in item.iter_markers("xdist_group")
        }
        if names:
            out[item.nodeid] = "_".join(sorted(names))
    return out


def read_groups(directory: Path) -> dict[str, str]:
    merged: dict[str, str] = {}
    for path in sorted(directory.glob("*.json")):
        merged.update(json.loads(path.read_text(encoding="utf-8")))
    return merged


class MarkedGroupScheduling(LoadGroupScheduling):
    """`LoadGroupScheduling` that learns the groups from the workers instead of from node-id suffixes, and
    recovers from a crashed worker without rerunning tests or hanging."""

    def __init__(self, config: pytest.Config, log: Any, directory: Path) -> None:
        super().__init__(config, log)
        self._directory = directory
        self._groups: dict[str, str] | None = None

    def _split_scope(self, nodeid: str) -> str:
        if self._groups is None:  # first call: inside schedule(), after every collection arrived
            self._groups = read_groups(self._directory)
        group = self._groups.get(nodeid)
        return group if group is not None else super()._split_scope(nodeid)

    def remove_node(self, node: Any) -> str | None:
        """The test that was running when `node` went down (None when it had nothing left to run)."""
        workload = self.assigned_work.pop(node)
        crashed = next(
            (nodeid for unit in workload.values() for nodeid, done in unit.items() if not done),
            None,
        )
        if crashed is None:
            return None  # a normal shutdown: everything it was given has run
        for unit in workload.values():
            if crashed in unit:
                unit[crashed] = True  # reported once as failed by xdist; never sent again
        self.workqueue.update({scope: unit for scope, unit in workload.items() if not all(unit.values())})
        for other in self.assigned_work:
            self._reschedule(other)
        return crashed


class XdistGroups:
    """The plugin object (controller and worker sides)."""

    def __init__(self) -> None:
        self.directory: Path | None = None

    # ---------------------------------------------------------------- controller

    def _controller_dir(self) -> Path:
        if self.directory is None:
            self.directory = Path(tempfile.mkdtemp(prefix="factory-xdist-groups-"))
        return self.directory

    @pytest.hookimpl(optionalhook=True)
    def pytest_configure_node(self, node: Any) -> None:
        node.workerinput[KEY] = str(self._controller_dir())

    @pytest.hookimpl(optionalhook=True, tryfirst=True)
    def pytest_xdist_make_scheduler(self, config: pytest.Config, log: Any) -> Any:
        if config.getvalue("dist") != "loadgroup":
            return None  # xdist's own choice
        return MarkedGroupScheduling(config, log, self._controller_dir())

    def pytest_unconfigure(self, config: pytest.Config) -> None:
        if self.directory is not None and not hasattr(config, "workerinput"):
            shutil.rmtree(self.directory, ignore_errors=True)  # only the JSON files written here
            self.directory = None

    # ---------------------------------------------------------------- worker

    @pytest.hookimpl(tryfirst=True)  # before xdist sends the collection to the controller
    def pytest_collection_finish(self, session: pytest.Session) -> None:
        workerinput = getattr(session.config, "workerinput", None)
        if not workerinput or KEY not in workerinput:
            return
        directory = Path(workerinput[KEY])
        worker = str(workerinput.get("workerid", os.getpid()))
        tmp = directory / f".{worker}.json.tmp"
        tmp.write_text(json.dumps(groups_of(session.items)), encoding="utf-8")
        os.replace(tmp, directory / f"{worker}.json")


def register(config: pytest.Config, name: str = "factory-xdist-groups") -> None:
    """Register the plugin once (controller and workers both call this from `pytest_configure`)."""
    if config.pluginmanager.get_plugin(name) is None:
        config.pluginmanager.register(XdistGroups(), name)
