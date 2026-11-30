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
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from mlops_factory.obs.dashboard.collect import build
from mlops_factory.obs.dashboard.model import Dashboard
from mlops_factory.paths import FactoryPaths

from .ledger import ledger_refused

if TYPE_CHECKING:
    from .inference_reads import AttemptsRead

DEFAULT_TTL_S = 2.0
FAILURE_BACKOFF_S = 1.0
SCAN_LIMIT_DEFAULT = 2000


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
