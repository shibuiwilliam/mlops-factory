"""The local ExperimentTracker and ModelRegistry: `tracking/mlflow_adapter.py` behind the ports (design 19 §3,
P07).

Both adapters call today's `MlflowTracking` unchanged (the file is byte-pinned: it is a `code_deps` entry of
the pipelines), so a run, a model version or an alias written through them is the one a direct call writes:

- `LocalExperimentTracker.record` turns a `TrialUpdate` into today's `TrialRecord` (the same fields) and
  calls `MlflowTracking.record`; `ensure_experiment`, `ensure_run`, `get_run` and `find_runs` call the
  methods of the same names. Runs are found by their trial-key tag under today's host-wide file lock, so a
  re-send (also after a restart, or from another process) never creates a second run.
- `LocalModelRegistry.ensure_version` calls `MlflowTracking.ensure_model_version`, `get` calls
  `get_model_version`, `set_alias` and `resolve_alias` the methods of the same names (`set_alias` then reads
  the version back to return it).

Where the store is (`MlflowStore`): an explicit loopback server, the factory server when it is running
(`tracking.server`'s state file, as `cases.<case>.pipeline.open_tracking` decides), or the SQLite file under
`.factory/mlflow` directly (as `quick.record.open_tracking`). The store is opened at the first call, inside
that call's time limit, so building an adapter imports no MLflow (the composition root stays light). The
choice is made ONCE per adapter: an adapter keeps the server or the file it opened first for its whole life,
so a long-lived adapter (one from `composition.build()`) does not follow a server that starts, stops or moves
afterwards; build a new adapter to choose again (today's callers open a store per command, too).

Time limits: each call runs through `BoundedCalls` (a worker thread; the caller waits at most `timeout_s`).
`MlflowTracking` cannot be interrupted, so a call that timed out keeps running in its worker thread and may
still apply after the caller got `PortTimeout`; a re-send is safe because every write is idempotent (search
before create under the trial or candidate lock).

Two phases per call. First the input is checked with today's own checks (`mlflow_adapter`'s name, key and
value patterns, its reserved version tags, the `TrialRecord` model) before the store is touched: a
`ValueError` there is `Refused` (nothing was applied). Then the store is called, and its errors are mapped
(the ports' docstrings): `TrackingConflict` -> `Conflict`; `TrackingNotFound` -> `NotFound`;
`TrackingUnavailable`, any other `TrackingError` (a run or version that was created but cannot be found) and
an `OSError` -> `PortUnavailable`; a file lock that was not acquired in time (`TimeoutError`) ->
`PortTimeout`. A `ValueError` (a pydantic validation error included) raised in this phase is `PortUnavailable`
(outcome unknown): it comes from decoding a stored run or version, or from the middle of a write (`record`
may already have created the run when its signature cannot be digested), so "nothing applied" cannot be
promised. An `MlflowException` that today's adapter lets through is mapped by its error code: already exists
-> `Conflict`, does not exist -> `NotFound`, invalid parameter -> `Refused` for a read and `PortUnavailable`
for a write (MLflow may refuse the second step of a write after the first was applied, e.g. a value over its
length limit after `record` created the run), anything else -> `PortUnavailable`; it is recognised by its
class name so that this module imports no MLflow. A run without a trial-key tag or a version without a
candidate-key tag (written outside the factory) is `Conflict`: the ports name runs and versions by those keys.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from mlops_factory.adapters.local._calls import BoundedCalls, check_timeout
from mlops_factory.interfaces.tracking import ModelVersionInfo, RunInfo, TrackingUnavailable
from mlops_factory.ports.errors import (
    Conflict,
    NotFound,
    PortError,
    PortTimeout,
    PortUnavailable,
    Refused,
)
from mlops_factory.ports.registry import CANDIDATE_KEY_TAG, ModelVersion
from mlops_factory.ports.tracking import TRIAL_KEY_TAG, TrackedRun, TrialUpdate

if TYPE_CHECKING:
    from mlops_factory.tracking.mlflow_adapter import MlflowTracking, TrialRecord

_REFUSED_CODES = frozenset({"INVALID_PARAMETER_VALUE", "BAD_REQUEST", "INVALID_STATE"})


@dataclass(frozen=True)
class MlflowStore:
    """Where the project's MLflow store is, and how to open it (today's three ways)."""

    mlflow_dir: Path  # `.factory/mlflow`: the SQLite file `mlflow.db`, the artifact root and the server state
    lock_dir: Path  # the host-wide locks of a server store (`.factory/locks/tracking`, as today's callers)
    tracking_uri: str | None = None  # an explicit loopback server (`http://127.0.0.1:<port>`)
    use_running_server: bool = True  # the factory server when it is running, else the SQLite file

    def open(self) -> MlflowTracking:
        """Today's `MlflowTracking` over this store."""
        from mlops_factory.tracking.mlflow_adapter import MlflowTracking

        if self.tracking_uri is not None:
            return MlflowTracking.for_server(self.tracking_uri, lock_dir=self.lock_dir)
        if self.use_running_server:
            from mlops_factory.tracking.server import health, is_owned, read_state

            handle = read_state(self.mlflow_dir)
            if handle is not None and is_owned(handle) and health(handle.host, handle.port):
                return MlflowTracking.for_server(handle.url, lock_dir=self.lock_dir)
        return MlflowTracking.local(self.mlflow_dir)


def _is_mlflow_exception(exc: BaseException) -> bool:
    return any(
        c.__name__ == "MlflowException" and c.__module__.split(".")[0] == "mlflow" for c in type(exc).__mro__
    )


def port_error(exc: BaseException, *, writing: bool = False) -> PortError | None:
    """The port exception for an exception that today's tracking code raised while it was called (after the
    input check), or None for one that is not a tracking or store failure (a programming error is not
    converted). `writing`: the call may have applied part of a write before it failed."""
    from mlops_factory.tracking.mlflow_adapter import TrackingConflict, TrackingError, TrackingNotFound

    if isinstance(exc, PortError):
        return exc
    if isinstance(exc, TrackingConflict):
        return Conflict(str(exc))
    if isinstance(exc, TrackingNotFound):  # a KeyError: its message is its first argument
        return NotFound(str(exc.args[0]) if exc.args else "not found")
    if isinstance(exc, TrackingUnavailable | TrackingError):
        return PortUnavailable(str(exc))
    if _is_mlflow_exception(exc):
        code = str(getattr(exc, "error_code", ""))
        if code in _REFUSED_CODES:
            if writing:
                return PortUnavailable(
                    f"MLflow refused part of a write ({code}); an earlier part may be applied"
                )
            return Refused(f"MLflow refused the request ({code})")
        if code == "RESOURCE_ALREADY_EXISTS":
            return Conflict(f"MLflow: already exists ({code})")
        if code == "RESOURCE_DOES_NOT_EXIST":
            return NotFound(f"MLflow: not found ({code})")
        return PortUnavailable(f"MLflow failed ({code or type(exc).__name__})")
    if isinstance(exc, TimeoutError):  # a host lock of the trial or candidate was not acquired in time
        return PortTimeout(f"{type(exc).__name__}: {exc}")
    if isinstance(exc, OSError):
        return PortUnavailable(f"{type(exc).__name__}: {exc}")
    if isinstance(exc, ValueError):  # after the input check: a stored value that cannot be read, or mid-write
        return PortUnavailable(f"the store answered with a value that cannot be used ({type(exc).__name__})")
    if type(exc).__module__.split(".")[0] == "sqlalchemy":
        return PortUnavailable(f"the MLflow store failed ({type(exc).__name__})")
    return None


def refusal(exc: ValueError) -> Refused:
    """The input check refused the request (nothing was applied)."""
    text = str(exc)
    return Refused(text.splitlines()[0] if text else type(exc).__name__)


def check_name(name: str, what: str) -> None:
    """Today's check of an experiment or registered model name (`mlflow_adapter._NAME`)."""
    from mlops_factory.tracking import mlflow_adapter as m

    m._check(m._NAME, name, what)


def check_key(key: str, what: str) -> None:
    """Today's check of a tag, param, metric or alias name (`mlflow_adapter._KEY`)."""
    from mlops_factory.tracking import mlflow_adapter as m

    m._check(m._KEY, key, what)


def check_value(value: str, what: str) -> None:
    """Today's check of a value in a search filter, a trial or candidate key (`mlflow_adapter._VALUE`)."""
    from mlops_factory.tracking import mlflow_adapter as m

    m._check(m._VALUE, value, what)


def check_version_tags(tags: Mapping[str, str] | None) -> None:
    """Today's reserved version tags (`MlflowTracking.ensure_model_version`)."""
    from mlops_factory.tracking import mlflow_adapter as m

    reserved = [
        k for k in (tags or {}) if k in (m.TAG_CANDIDATE, m.TAG_DUPLICATE_OF) or k.startswith("mlflow.")
    ]
    if reserved:
        raise ValueError(f"version tags {reserved} are reserved")


class _Opened:
    """One `MlflowTracking` per adapter, opened by the first call (locked: calls run in worker threads)."""

    def __init__(self, store: MlflowStore, opener: Callable[[], MlflowTracking] | None) -> None:
        self.store = store
        self._opener = opener or store.open
        self._tracking: MlflowTracking | None = None
        self._lock = threading.Lock()

    def get(self) -> MlflowTracking:
        with self._lock:
            if self._tracking is None:
                self._tracking = self._opener()
            return self._tracking


class _LocalMlflowPort:
    def __init__(
        self,
        store: MlflowStore,
        *,
        calls: BoundedCalls | None = None,
        opener: Callable[[], MlflowTracking] | None = None,
    ) -> None:
        """`opener` replaces `store.open` (a test that wraps the store); the composition root leaves it."""
        self.store = store
        self._opened = _Opened(store, opener)
        self._calls = calls or BoundedCalls()

    def _run[T](
        self,
        op: str,
        fn: Callable[[MlflowTracking], T],
        timeout_s: float,
        *,
        check: Callable[[], None] | None = None,
        writing: bool = False,
    ) -> T:
        """Run `check` (the input check: a `ValueError` is `Refused`), then `fn` on the store (its errors
        mapped by `port_error`), both within `timeout_s`."""
        check_timeout(op, timeout_s)

        def call(stop: threading.Event) -> T:
            if check is not None:
                try:
                    check()
                except ValueError as exc:
                    raise refusal(exc) from exc
            try:
                return fn(self._opened.get())
            except Exception as exc:
                mapped = port_error(exc, writing=writing)
                if mapped is None or mapped is exc:
                    raise
                raise mapped from exc

        return self._calls.run(op, call, timeout_s)


def tracked_run(info: RunInfo) -> TrackedRun:
    """Today's `RunInfo` as the port's `TrackedRun` (`Conflict` for a run that carries no trial key)."""
    key = info.tags.get(TRIAL_KEY_TAG)
    if key is None:
        raise Conflict(f"run {info.run_id} carries no {TRIAL_KEY_TAG} tag (not written by the factory)")
    if info.status not in ("RUNNING", "FINISHED", "FAILED", "KILLED"):
        raise Conflict(f"run {info.run_id} is {info.status}, which the tracker port does not name")
    return TrackedRun(
        run_id=info.run_id,
        experiment=info.experiment,
        trial_key=key,
        status=info.status,
        tags=dict(info.tags),
        params=dict(info.params),
        metrics=dict(info.metrics),
    )


def model_version(info: ModelVersionInfo) -> ModelVersion:
    """Today's `ModelVersionInfo` as the port's `ModelVersion` (`Conflict` without a candidate key)."""
    key = info.tags.get(CANDIDATE_KEY_TAG)
    if key is None:
        raise Conflict(
            f"version {info.version} of {info.name} carries no {CANDIDATE_KEY_TAG} tag "
            "(it was not registered by the factory)"
        )
    return ModelVersion(
        name=info.name,
        version=info.version,
        candidate_key=key,
        run_id=info.run_id,
        source=info.source,
        tags=dict(info.tags),
    )


class LocalExperimentTracker(_LocalMlflowPort):
    """The ExperimentTracker port over today's `MlflowTracking`."""

    def __repr__(self) -> str:
        return f"LocalExperimentTracker({self.store!r})"

    def ensure_experiment(self, name: str, *, timeout_s: float) -> str:
        return self._run(
            "ensure_experiment",
            lambda t: t.ensure_experiment(name),
            timeout_s,
            check=lambda: check_name(name, "experiment name"),
            writing=True,
        )

    def ensure_run(
        self, trial_key: str, experiment: str, *, tags: dict[str, str], timeout_s: float
    ) -> TrackedRun:
        def check() -> None:
            check_value(trial_key, "trial key")
            check_name(experiment, "experiment name")

        return self._run(
            "ensure_run",
            lambda t: tracked_run(t.ensure_run(trial_key, experiment, dict(tags))),
            timeout_s,
            check=check,
            writing=True,
        )

    def record(self, update: TrialUpdate, *, timeout_s: float) -> TrackedRun:
        records: list[TrialRecord] = []

        def check() -> None:  # the record model's validation (a pydantic ValidationError is a ValueError)
            from mlops_factory.tracking.mlflow_adapter import TrialRecord

            records.append(TrialRecord.model_validate(update.model_dump()))

        return self._run(
            "record", lambda t: tracked_run(t.record(records[0])), timeout_s, check=check, writing=True
        )

    def get_run(self, run_id: str, *, timeout_s: float) -> TrackedRun:
        # an invalid run id is today's TrackingNotFound (NotFound), so there is no input check
        return self._run("get_run", lambda t: tracked_run(t.get_run(run_id)), timeout_s)

    def find_runs(self, tag: str, value: str, *, timeout_s: float) -> list[TrackedRun]:
        def check() -> None:
            check_key(tag, "tag key")
            check_value(value, "tag value")

        return self._run(
            "find_runs", lambda t: [tracked_run(r) for r in t.find_runs(tag, value)], timeout_s, check=check
        )


class LocalModelRegistry(_LocalMlflowPort):
    """The ModelRegistry port over the MLflow registry of today's `MlflowTracking`."""

    def __repr__(self) -> str:
        return f"LocalModelRegistry({self.store!r})"

    def ensure_version(
        self,
        name: str,
        *,
        candidate_key: str,
        run_id: str,
        source: str,
        tags: Mapping[str, str] | None = None,
        timeout_s: float,
    ) -> ModelVersion:
        def check() -> None:
            check_name(name, "model name")
            check_value(candidate_key, "candidate key")
            check_version_tags(tags)

        return self._run(
            "ensure_version",
            lambda t: model_version(t.ensure_model_version(name, run_id, source, candidate_key, tags=tags)),
            timeout_s,
            check=check,
            writing=True,
        )

    def get(self, name: str, version: int, *, timeout_s: float) -> ModelVersion:
        # an invalid name or version is today's TrackingNotFound (NotFound), so there is no input check
        return self._run("get", lambda t: model_version(t.get_model_version(name, version)), timeout_s)

    def set_alias(self, name: str, alias: str, version: int, *, timeout_s: float) -> ModelVersion:
        def call(t: MlflowTracking) -> ModelVersion:
            t.set_alias(name, alias, version)  # checks that the version exists first (TrackingNotFound)
            return model_version(t.get_model_version(name, version))

        return self._run("set_alias", call, timeout_s, check=lambda: check_key(alias, "alias"), writing=True)

    def resolve_alias(self, name: str, alias: str, *, timeout_s: float) -> ModelVersion:
        return self._run("resolve_alias", lambda t: model_version(t.resolve_alias(name, alias)), timeout_s)
