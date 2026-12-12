"""The dashboard (O01) read model, as the console's single source of aggregates (Y02).

The console never aggregates itself: the counts, rates, percentiles, quality, drift and review values
are `obs.dashboard.collect.build(paths)`'s rows, converted unchanged. `build` takes a read-only
snapshot of the control ledger and writes nothing. A build costs a copy of the ledger, so one result is
kept for `ttl_s` seconds and polling clients share it.

* `get()` serves the cached build while it is younger than the TTL.
* `get(fresh=True)` never serves a build that started before the request arrived: the kill switch, the
  budget holds and the running jobs are safety-relevant and are not read from the cache (the kill switch
  itself is read straight from the ledger, see `api`).
* A build is single-flight and the state lock is never held while it runs (`peek()` and the bookkeeping
  stay responsive); requests that need a newer build wait for the one in flight. A failed build is
  remembered for `backoff_s` seconds so that a broken project is not rebuilt on every request.
* No build is made over a ledger, files below `.factory` or contracts that the console does not open
  (`ledger.ledger_refused`, `dashboard_files_refused`; Y38): the dashboard is unavailable. A refused ledger
  also refuses a cached build; when only the files changed, a build cached before is served for `ttl_s`.
"""

from __future__ import annotations

import os
import re
import stat
import threading
import time
from collections.abc import Callable
from fnmatch import fnmatchcase
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.obs.dashboard.collect import build
from mlops_factory.obs.dashboard.model import Dashboard
from mlops_factory.obs.dashboard.snapshot import PROFILE_FILE
from mlops_factory.paths import FactoryPaths

from .files import contract_refused, directory_state
from .ledger import ledger_refused

if TYPE_CHECKING:
    from .inference_reads import AttemptsRead

DEFAULT_TTL_S = 2.0
FAILURE_BACKOFF_S = 1.0
SCAN_LIMIT_DEFAULT = 2000

# the names `obs.dashboard` (and the batch output check it calls) opens below `.factory`
EXPORT_FILES = "[0-9]*-[0-9]*.jsonl"  # events/predictions/, read when an export is recorded
REPORT_FILE = re.compile(r"[0-9a-f]{64}\.json", re.IGNORECASE)  # an evaluation report, opened by its digest
BATCH_JOB = re.compile(r"bj-[0-9a-f]{64}", re.IGNORECASE)  # the published outputs of a batch job
CONTRACTS = ("data.yaml", "evaluation.yaml")  # of contracts/cases/<case>/: the label rule and primary metric


def _mode(path: Path) -> int | None:
    """The kind of what is at `path` (no link followed), or None when it is not there or cannot be looked at:
    it cannot be opened either."""
    try:
        return path.lstat().st_mode
    except OSError:
        return None


def _odd(path: Path) -> bool:
    """Whether `path` is there and is neither a plain file nor a directory (a link, a pipe, a socket, a
    device)."""
    mode = _mode(path)
    return mode is not None and not (stat.S_ISREG(mode) or stat.S_ISDIR(mode))


def _listed(factory: Path, directory: Path) -> tuple[bool, list[Path]]:
    """(whether a directory on the way to `directory`, itself included, is a link or not a directory; what
    is in it - nothing when it is not there or cannot be listed)."""
    state, _problem = directory_state(factory, directory)
    if state != "present":
        return state == "refused", []
    try:
        return False, [directory / name for name in os.listdir(directory)]
    except OSError:
        return False, []


def _odd_among(factory: Path, directory: Path, opened: Callable[[str], object]) -> bool:
    """Whether the way to `directory` is refused, or an entry of it whose name `opened` accepts is odd."""
    refused, entries = _listed(factory, directory)
    return refused or any(_odd(entry) for entry in entries if opened(entry.name))


def _drift_report(name: str) -> bool:
    return name.endswith(".json")


def _odd_batch_outputs(factory: Path) -> bool:
    refused, entries = _listed(factory, factory / "reports" / "batch")
    for job in (entry for entry in entries if BATCH_JOB.fullmatch(entry.name)):
        mode = _mode(job)
        if _odd(job) or (
            mode is not None and stat.S_ISDIR(mode) and _odd_among(factory, job, lambda _name: True)
        ):
            return True
    return refused


def _odd_replay_reports(factory: Path) -> bool:
    refused, entries = _listed(factory, factory / "replays" / "drift")
    for replay in entries:
        mode = _mode(replay)
        if mode is None:
            continue
        # the build follows a link here; a plain file beside the replays (Finder's `.DS_Store`) holds nothing
        if stat.S_ISLNK(mode):
            return True
        reports = replay / ".factory" / "reports" / "drift"
        if stat.S_ISDIR(mode) and _odd_among(factory, reports, _drift_report):
            return True
    return refused


def _odd_contracts(root: Path) -> bool:
    cases = root / "contracts" / "cases"
    return any(contract_refused(root, cases / case / name) for case in CASES for name in CONTRACTS)


def dashboard_files_refused(paths: FactoryPaths) -> bool:
    """Whether something the dashboard's build opens, other than the ledger (`ledger_refused`), is there in a
    form that is not opened (Y38). `obs.dashboard` would follow a link, or block on a pipe. Nothing is opened:
    paths are only looked at and listed.

    Below `.factory`: a directory on the way is a link or not a directory, or the file is a link, a pipe or
    anything else that is neither a plain file nor a directory. Looked at: the recorded profile (`runtime/`),
    the prediction event exports (`events/predictions/`), the evaluation reports, the drift reports (live and
    of every drift replay) and the published batch outputs. A missing directory or file, and a directory in a
    file's place, are left to the build.

    Of the project's contracts (`contracts/cases/<case>/data.yaml` and `evaluation.yaml` of every case): what
    is there is not a plain file, or something on the way is not a directory; links are followed
    (`files.contract_refused`), so a checkout is not refused for a link to a plain file.

    Not looked at: the candidate documents of `lineage/` (the build opens only a plain file there, but follows
    a link). A swap between this check and an open is not prevented."""
    factory, reports = paths.factory, paths.reports
    return (
        _odd_contracts(paths.root)
        or directory_state(factory, paths.runtime)[0] == "refused"
        or _odd(paths.runtime / PROFILE_FILE)
        or _odd_among(factory, paths.events / "predictions", lambda n: fnmatchcase(n, EXPORT_FILES))
        or _odd_among(factory, reports / "evaluation" / "reports", REPORT_FILE.fullmatch)
        or _odd_among(factory, reports / "drift", _drift_report)
        or _odd_batch_outputs(factory)
        or _odd_replay_reports(factory)
    )


class DashboardUnavailable(RuntimeError):
    """The dashboard could not be built at all (a missing dependency, an unreadable project)."""


class StoreUnreadable(RuntimeError):
    """A store a detail answer depends on cannot be read at all (a corrupt job store, a table the ledger
    lacks, a dashboard that could not read its ledger): the route answers 503, never 404 and never
    "none"."""


def releases_readable(dash: Dashboard) -> bool:
    """Whether the dashboard could read the release records: its ledger is there and intact and the
    collector of the `releases` section did not fail. When it could not, "no row names this release"
    is not a finding."""
    snap = dash.snapshot
    if not snap.get("present") or snap.get("problem"):
        return False
    return not any(str(p).startswith("section_failed: releases") for p in dash.problems)


class DashboardCache:
    def __init__(
        self,
        paths: FactoryPaths,
        *,
        ttl_s: float = DEFAULT_TTL_S,
        backoff_s: float = FAILURE_BACKOFF_S,
        clock: Callable[[], float] = time.monotonic,
        builder: Callable[[FactoryPaths], Dashboard] | None = None,
    ) -> None:
        self.paths = paths
        self.ttl_s = ttl_s
        self.backoff_s = backoff_s
        self._clock = clock
        self._builder: Callable[[FactoryPaths], Dashboard] = builder or (lambda p: build(p))
        self._state = threading.Lock()  # short: never held while a build runs
        self._build = threading.Lock()  # held by the one build in flight
        self._at: float | None = None  # when the cached build finished
        self._started: float | None = None  # when the cached build started
        self._value: Dashboard | None = None
        self._failed_at: float | None = None
        self._failure = ""
        self.builds = 0

    def peek(self) -> Dashboard | None:
        """The cached build, if any, without waiting for a build in flight."""
        with self._state:
            return self._value

    def _usable(self, arrived: float, fresh: bool) -> Dashboard | None:
        """The cached build when it serves this request (call with the state lock held)."""
        if self._value is None or self._at is None or self._started is None:
            return None
        if fresh:
            return self._value if self._started >= arrived else None
        return self._value if self._clock() - self._at < self.ttl_s else None

    def _backing_off(self) -> bool:
        return self._failed_at is not None and self._clock() - self._failed_at < self.backoff_s

    def get(self, *, fresh: bool = False) -> Dashboard:
        # the builder is not run over a ledger the console does not open (a link, a pipe beside it: it would
        # follow the link or block): the dashboard's screens say it is unavailable (Y38)
        if ledger_refused(self.paths):
            raise DashboardUnavailable("LedgerRefused")
        arrived = self._clock()
        with self._state:
            hit = self._usable(arrived, fresh)
            if hit is not None:
                return hit
            if self._backing_off():
                raise DashboardUnavailable(self._failure)
        with self._build:  # single flight: a waiter re-checks once the build in flight is over
            with self._state:
                hit = self._usable(arrived, fresh)
                if hit is not None:
                    return hit
                if self._backing_off():
                    raise DashboardUnavailable(self._failure)
            # looked at right before the build, so after any wait for another one; not backed off: a
            # refused project is looked at again by the next request (Y38)
            if dashboard_files_refused(self.paths):
                raise DashboardUnavailable("FilesRefused")
            started = self._clock()
            try:
                value = self._builder(self.paths)
            except Exception as exc:  # noqa: BLE001 - the cause is a type name, never a message
                with self._state:
                    self._failed_at, self._failure = self._clock(), type(exc).__name__
                raise DashboardUnavailable(type(exc).__name__) from None
            with self._state:
                self._value, self._started, self._at = value, started, self._clock()
                self._failed_at = None
                self.builds += 1
            return value


class ReadModels:
    """What the routes of one console app share: the dashboard cache, the project paths and the
    candidate scan limit."""

    def __init__(
        self,
        paths: FactoryPaths,
        *,
        ttl_s: float = DEFAULT_TTL_S,
        scan_limit: int = SCAN_LIMIT_DEFAULT,
        attempts: Callable[[FactoryPaths], AttemptsRead] | None = None,
        **kw: Any,
    ) -> None:
        self.paths = paths
        self.scan_limit = scan_limit
        # what reads the answered attempts of the Inference breakdown (None: the ledger, `inference_reads`);
        # replaced, like the dashboard's builder, where records of live traffic are needed without it (tests)
        self.attempts = attempts
        self.dashboard = DashboardCache(paths, ttl_s=ttl_s, **kw)
