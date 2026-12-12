"""P07-S1: the local ExperimentTracker and ModelRegistry pass their ports' conformance suites, and the runs
and aliases they record are the ones today's `MlflowTracking` records.

The harnesses drive the real local adapters (`adapters.local.tracking`) over a real MLflow SQLite store in
`tmp_path` (no server, no network). Faults are injected into the adapters' call seam (`BoundedCalls`), side
effects are counted from the durable state (rows of the MLflow database: experiments, runs, model versions;
a `record` that changed the stored run counts one write). Mutated adapters show that the checks reach the
real adapter. The golden tests write the same records once through `MlflowTracking` directly and once through
the ports, into two stores, and compare what MLflow holds. The case packages and the pinned adapter are not
edited (their bytes are compared with the commit P07 started from).
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, NoReturn, cast

import filelock
import pytest
import yaml
from pydantic import ValidationError

from mlops_factory import composition
from mlops_factory.adapters.local import BoundedCalls, LocalExperimentTracker, LocalModelRegistry, MlflowStore
from mlops_factory.adapters.local.tracking import port_error
from mlops_factory.contracts.manifests import Resources
from mlops_factory.interfaces.tracking import TrackingUnavailable
from mlops_factory.paths import FactoryPaths
from mlops_factory.ports import ExperimentTracker, ModelRegistry
from mlops_factory.ports.common import Promise
from mlops_factory.ports.errors import (
    Conflict,
    NotFound,
    PortError,
    PortTimeout,
    PortUnavailable,
    Refused,
)
from mlops_factory.ports.registry import CANDIDATE_KEY_TAG
from mlops_factory.ports.tracking import TRIAL_KEY_TAG, DatasetRef, TrackedRun, TrialUpdate
from mlops_factory.testing import accepted_pins
from mlops_factory.testing.kits.ports.conformance import (
    SUITES,
    ExperimentTrackerHarness,
    ModelRegistryHarness,
    NotApplicable,
    fixture_work,
    run_check,
    run_suite,
)
from mlops_factory.testing.kits.ports.fakes import FakeExperimentTracker
from mlops_factory.tracking import mlflow_adapter
from mlops_factory.tracking.mlflow_adapter import (
    MlflowTracking,
    TrackingConflict,
    TrackingError,
    TrackingNotFound,
    TrialRecord,
)

ROOT = Path(__file__).resolve().parents[2]
HOLD_S = 1.5  # how long a held call waits when nobody stops it: longer than the kit's TIMEOUT_BOUND_S
PORTS = ("ExperimentTracker", "ModelRegistry")
# the commit P07 started from: the pinned files must equal it; M17's re-pin changes them and updates this pin
START_COMMIT = "ec3ae5f"
LONG = 60.0


# ============================================================================== the store


@pytest.fixture(scope="session")
def template_db(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An initialised MLflow SQLite database (its schema migrations take seconds; each harness copies it)."""
    d = tmp_path_factory.mktemp("mlflow-template")
    MlflowTracking.local(d).client.search_experiments()  # creates and migrates mlflow.db
    return d / "mlflow.db"


class Store:
    """One MLflow store under `root` (SQLite and a file artifact root), a copy of the template database."""

    def __init__(self, root: Path, template: Path) -> None:
        self.mlflow = root / "mlflow"
        self.mlflow.mkdir(parents=True)
        shutil.copyfile(template, self.mlflow / "mlflow.db")
        self.spec = MlflowStore(mlflow_dir=self.mlflow, lock_dir=root / "locks", use_running_server=False)
        self._direct: MlflowTracking | None = None

    def direct(self) -> MlflowTracking:
        """Today's `MlflowTracking` over the same store (the path the adapters wrap)."""
        if self._direct is None:
            self._direct = MlflowTracking.local(self.mlflow)
        return self._direct

    def rows(self, sql: str) -> list[tuple[Any, ...]]:
        with sqlite3.connect(f"file:{self.mlflow / 'mlflow.db'}?mode=ro", uri=True) as conn:
            return list(conn.execute(sql).fetchall())

    def count(self, table: str, where: str = "1=1") -> int:
        return int(self.rows(f"SELECT COUNT(*) FROM {table} WHERE {where}")[0][0])

    def run_state(self) -> tuple[Any, ...]:
        """Everything a `record` may write: runs, params, metric history, tags, dataset inputs."""
        return (
            tuple(self.rows("SELECT run_uuid, status, lifecycle_stage FROM runs ORDER BY run_uuid")),
            tuple(self.rows("SELECT run_uuid, key, value FROM params ORDER BY 1, 2")),
            tuple(self.rows("SELECT run_uuid, key, value, timestamp, step FROM metrics ORDER BY 1, 2, 4")),
            tuple(self.rows("SELECT run_uuid, key, value FROM tags ORDER BY 1, 2")),
            self.count("inputs"),
        )


# ============================================================================== the fault seam


class _Held(Exception):
    """A held call ended without being applied (its caller should have timed out long before)."""


class FaultyCalls(BoundedCalls):
    """`BoundedCalls` with the conformance kit's transport faults (as P04's harness), and observed writes.

    - stall: the call is replaced by one that holds (not applied) until the adapter gives up;
    - late: the call is applied in the caller's thread, then its answer is held past the limit;
    - lose: the call is applied, then its response is lost (`PortUnavailable`);
    `observed[op] = (snapshot, kind)`: a call of `op` that changes the snapshot counts one `kind` effect.
    `bounded=False` is the mutation of an adapter that ignores its limit (it waits for the call)."""

    def __init__(
        self,
        observed: dict[str, tuple[Callable[[], object], str]] | None = None,
        *,
        bounded: bool = True,
    ) -> None:
        self._faults: dict[str, set[str]] = {"stall": set(), "late": set(), "lose": set()}
        self._observed = observed or {}
        self._bounded = bounded
        self.counts: Counter[str] = Counter()

    def arm(self, fault: str, op: str) -> None:
        self._faults[fault].add(op)

    def _take(self, fault: str, op: str) -> bool:
        found = op in self._faults[fault]
        self._faults[fault].discard(op)
        return found

    @staticmethod
    def _hold(stop: threading.Event) -> NoReturn:
        stop.wait(HOLD_S)
        raise _Held("held call released without being applied")

    def _observe[T](self, op: str, fn: Callable[[threading.Event], T]) -> Callable[[threading.Event], T]:
        if op not in self._observed:
            return fn
        snapshot, kind = self._observed[op]

        def wrapped(stop: threading.Event) -> T:
            before = snapshot()
            try:
                return fn(stop)
            finally:
                if snapshot() != before:
                    self.counts[kind] += 1

        return wrapped

    def _bounded_run[T](self, op: str, fn: Callable[[threading.Event], T], timeout_s: float) -> T:
        if self._bounded:
            return super().run(op, fn, timeout_s)
        return fn(threading.Event())  # mutation: waits for the call, however long it takes

    def run[T](self, op: str, fn: Callable[[threading.Event], T], timeout_s: float) -> T:
        fn = self._observe(op, fn)
        if self._take("stall", op):
            return self._bounded_run(op, self._hold, timeout_s)
        if self._take("late", op):
            t0 = time.monotonic()
            fn(threading.Event())  # the fixture's work in the caller's thread: not the adapter's time
            fixture_work(time.monotonic() - t0)
            return self._bounded_run(op, self._hold, timeout_s)
        if self._take("lose", op):
            fn(threading.Event())
            raise PortUnavailable(f"{op}: the response was lost")
        return self._bounded_run(op, fn, timeout_s)


class _Hooks:
    calls: FaultyCalls

    def stall_next(self, op: str) -> None:
        self.calls.arm("stall", op)

    def late_next(self, op: str) -> None:
        self.calls.arm("late", op)

    def lose_next(self, op: str) -> None:
        self.calls.arm("lose", op)


# ============================================================================== harnesses


class TrackerH(_Hooks):
    def __init__(
        self,
        store: Store,
        *,
        adapter: type[LocalExperimentTracker] = LocalExperimentTracker,
        bounded: bool = True,
    ) -> None:
        self.store = store
        self._adapter = adapter
        self.calls = FaultyCalls({"record": (store.run_state, "write")}, bounded=bounded)
        self._port = self._new()

    def _new(self) -> LocalExperimentTracker:
        port = self._adapter(self.store.spec, calls=self.calls)
        port.find_runs(TRIAL_KEY_TAG, "warm-up", timeout_s=LONG)  # opens the store before a timed check
        return port

    @property
    def port(self) -> ExperimentTracker:
        return self._port

    def restart(self) -> None:
        self._port = self._new()  # a new adapter (a new MlflowTracking) over the same database

    def effects(self, kind: str) -> int:
        if kind == "experiment":
            return self.store.count("experiments", "name != 'Default'")
        if kind == "run":
            return self.store.count("runs")  # every run ever created, a soft-deleted duplicate included
        return self.calls.counts[kind]

    def delete_experiment(self, name: str) -> None:
        direct = self.store.direct()
        direct.client.delete_experiment(direct.ensure_experiment(name))


class RegistryH(_Hooks):
    def __init__(
        self,
        store: Store,
        *,
        adapter: type[LocalModelRegistry] = LocalModelRegistry,
        bounded: bool = True,
    ) -> None:
        self.store = store
        self._adapter = adapter
        self.calls = FaultyCalls(bounded=bounded)
        self._port = self._new()

    def _new(self) -> LocalModelRegistry:
        port = self._adapter(self.store.spec, calls=self.calls)
        with contextlib.suppress(NotFound, KeyError):  # opens the store before a timed check
            port.get("warm-up", 1, timeout_s=LONG)
        return port

    @property
    def port(self) -> ModelRegistry:
        return self._port

    def restart(self) -> None:
        self._port = self._new()

    def effects(self, kind: str) -> int:
        return self.store.count("model_versions") if kind == "version" else 0

    def _run(self, finished: bool) -> tuple[str, str]:
        direct = self.store.direct()
        key = f"run-{uuid.uuid4().hex[:12]}"
        if finished:
            run_id = direct.record(TrialRecord(trial_key=key, experiment="models", status="FINISHED")).run_id
        else:
            run_id = direct.ensure_run(key, "models").run_id
        return run_id, f"{direct.client.get_run(run_id).info.artifact_uri}/model"

    def make_finished_run(self) -> tuple[str, str]:
        return self._run(finished=True)

    def make_running_run(self) -> tuple[str, str]:
        return self._run(finished=False)


# checked by ty: each harness is a harness of its port's suite
_TYPED: tuple[type[ExperimentTrackerHarness], type[ModelRegistryHarness]] = (TrackerH, RegistryH)


def _maker(port: str, base: Path, template: Path, **kw: Any) -> Callable[[], Any]:
    counter = iter(range(1_000_000))

    def make() -> Any:
        store = Store(base / f"{port}-{next(counter)}", template)
        return TrackerH(store, **kw) if port == "ExperimentTracker" else RegistryH(store, **kw)

    return make


def _checks() -> Iterator[tuple[str, str]]:
    for port in PORTS:
        yield port, "basics"
        for promise, check in SUITES[port].promises.items():
            if not isinstance(check, NotApplicable):
                yield port, promise


def _check_fn(port: str, check: str) -> Callable[[Any, Path], None]:
    suite = SUITES[port]
    fn = suite.basics if check == "basics" else suite.promises[cast(Promise, check)]
    assert not isinstance(fn, NotApplicable)
    return fn


# ============================================================================== P07-S1: conformance


@pytest.mark.parametrize(("port", "check"), list(_checks()))
def test_p07_s1_each_local_adapter_passes_each_check_of_its_suite(
    port: str, check: str, tmp_path: Path, template_db: Path
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    run_check(_check_fn(port, check), _maker(port, tmp_path / "state", template_db)(), work)


def test_p07_s1_run_suite_reports_no_failure_and_only_the_declared_not_applicable(
    tmp_path: Path, template_db: Path
) -> None:
    results = {}
    for port in PORTS:
        report = run_suite(SUITES[port], _maker(port, tmp_path / "state", template_db), tmp_path / "work")
        results[port] = (report.failures, report.unsupported)
    assert results == {p: ([], []) for p in PORTS}
    declared = {
        (p, promise)
        for p in PORTS
        for promise, c in SUITES[p].promises.items()
        if isinstance(c, NotApplicable)
    }
    # both ports declare that no operation starts long-running work and that they hold no bytes
    assert declared == {(p, promise) for p in PORTS for promise in ("cancel", "corrupt")}


class _AlwaysNewRun(LocalExperimentTracker):
    """Mutation: creates a run on every ensure_run (no search before create)."""

    def ensure_run(
        self, trial_key: str, experiment: str, *, tags: dict[str, str], timeout_s: float
    ) -> TrackedRun:
        def call(t: MlflowTracking) -> TrackedRun:
            run = t.client.create_run(
                t.ensure_experiment(experiment), tags={**tags, TRIAL_KEY_TAG: trial_key}
            )
            info = t.get_run(run.info.run_id)
            return TrackedRun(
                run_id=info.run_id,
                experiment=info.experiment,
                trial_key=trial_key,
                status="RUNNING",
                tags=info.tags,
            )

        return self._run("ensure_run", call, timeout_s)


class _AlwaysNewVersion(LocalModelRegistry):
    """Mutation: registers a new version on every ensure_version (the candidate key is not looked up)."""

    def ensure_version(
        self,
        name: str,
        *,
        candidate_key: str,
        run_id: str,
        source: str,
        tags: Any = None,
        timeout_s: float,
    ) -> Any:
        def call(t: MlflowTracking) -> Any:
            t.ensure_registered_model(name)
            mv = t.client.create_model_version(
                name, source, run_id=run_id, tags={CANDIDATE_KEY_TAG: candidate_key}
            )
            return self.get(name, int(mv.version), timeout_s=timeout_s)

        return self._run("ensure_version", call, timeout_s)


class _RawErrors(LocalModelRegistry):
    """Mutation: lets today's exceptions out (TrackingConflict, TrackingNotFound) instead of port errors."""

    def _run[T](self, op: str, fn: Callable[[MlflowTracking], T], timeout_s: float, **_: Any) -> T:
        return fn(self._opened.get())


@pytest.mark.parametrize(
    ("port", "check", "kw", "expected"),
    [
        ("ExperimentTracker", "timeout", {"bounded": False}, "stalled ensure_run: raised _Held"),
        ("ExperimentTracker", "duplicate", {"adapter": _AlwaysNewRun}, "ensure_run created a second run"),
        ("ModelRegistry", "duplicate", {"adapter": _AlwaysNewVersion}, "created a second version"),
        ("ModelRegistry", "basics", {"adapter": _RawErrors}, "raised TrackingConflict"),
    ],
)
def test_p07_s1_the_checks_reach_the_real_adapter_and_catch_a_broken_one(
    port: str, check: str, kw: dict[str, Any], expected: str, tmp_path: Path, template_db: Path
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    with pytest.raises(AssertionError, match=expected):
        run_check(_check_fn(port, check), _maker(port, tmp_path / "state", template_db, **kw)(), work)


# ======================================================================= P07-S1: golden runs and aliases


DIGEST = "sha256:" + "cd" * 32
SIGNATURE: dict[str, Any] = {
    "inputs": '[{"type": "double", "name": "amount", "required": true}]',
    "outputs": '[{"type": "double", "required": true}]',
    "params": None,
}
RECORDS = (
    TrialRecord(
        trial_key="golden-trial-1",
        experiment="golden/exp",
        status="RUNNING",
        job_id="job-1",
        case_id="fraud_demo",
        request_id="req-1",
        params={"lr": 0.1, "depth": 3, "early": True, "model": "hgb"},
        metrics={"auc": 0.81},
        tags={"phase": "search"},
    ),
    TrialRecord(
        trial_key="golden-trial-1",
        experiment="golden/exp",
        status="FINISHED",
        job_id="job-1",
        case_id="fraud_demo",
        request_id="req-1",
        params={"lr": 0.1, "depth": 3, "early": True, "model": "hgb"},
        metrics={"auc": 0.83, "loss": 0.4},
        datasets=[
            mlflow_adapter.DatasetRef(
                name="train", digest=DIGEST, context="train", source="manifests/train.json"
            )
        ],
        resources=Resources(wall_seconds=12.5, cpu_seconds=3.0, peak_rss_mib=512.0),
        signature=SIGNATURE,
        tags={"phase": "search"},
    ),
    TrialRecord(
        trial_key="golden-baseline",
        experiment="golden/exp",
        status="FINISHED",
        baseline=True,
        params={"model": "dummy"},
        metrics={"auc": 0.5},
    ),
    TrialRecord(
        trial_key="golden-failed",
        experiment="golden/other",
        status="FAILED",
        failure_class="compute_resource",
        params={"model": "big"},
    ),
)


def _update(rec: TrialRecord) -> TrialUpdate:
    """The port's update with the record's fields (the field sets are equal; see the test below)."""
    fields = rec.model_dump()
    fields.pop("schema_version")
    datasets = [DatasetRef.model_validate(d) for d in fields.pop("datasets")]
    return TrialUpdate.model_validate({**fields, "datasets": datasets})


def _snapshot(direct: MlflowTracking, run_ids: list[str]) -> dict[str, Any]:
    """What MLflow holds for the runs, by trial key, without the store-specific ids and times."""
    out: dict[str, Any] = {}
    for run_id in run_ids:
        run = direct.client.get_run(run_id)
        key = run.data.tags[TRIAL_KEY_TAG]
        history = {
            m: [(x.value, x.step) for x in direct.client.get_metric_history(run_id, m)]
            for m in run.data.metrics
        }
        inputs = sorted(
            (
                i.dataset.name,
                i.dataset.digest,
                i.dataset.source_type,
                i.dataset.source,
                tuple(sorted((t.key, t.value) for t in i.tags)),
            )
            for i in run.inputs.dataset_inputs
        )
        artifacts = sorted(a.path for a in direct.client.list_artifacts(run_id, "model"))
        out[key] = {
            "experiment": direct.client.get_experiment(run.info.experiment_id).name,
            "status": run.info.status,
            "name": run.info.run_name,
            "params": dict(run.data.params),
            "metrics": dict(run.data.metrics),
            "history": history,
            "tags": dict(run.data.tags),
            "inputs": inputs,
            "artifacts": artifacts,
            "lifecycle": run.info.lifecycle_stage,
        }
    return out


def _all_run_ids(store: Store) -> list[str]:
    return [r[0] for r in store.rows("SELECT run_uuid FROM runs ORDER BY start_time, run_uuid")]


def test_p07_s1_the_update_and_the_record_have_the_same_fields() -> None:
    assert set(TrialUpdate.model_fields) == set(TrialRecord.model_fields) - {"schema_version"}


def test_p07_s1_runs_recorded_through_the_port_equal_the_direct_record(
    tmp_path: Path, template_db: Path
) -> None:
    today, ported = Store(tmp_path / "today", template_db), Store(tmp_path / "port", template_db)
    direct = today.direct()
    tracker = LocalExperimentTracker(ported.spec)
    for rec in RECORDS:
        want = direct.record(rec)
        got = tracker.record(_update(rec), timeout_s=LONG)
        # the port returns what the direct call returns (only the run id differs between the stores)
        assert (got.experiment, got.status, got.tags, got.params, got.metrics) == (
            want.experiment,
            want.status,
            want.tags,
            want.params,
            want.metrics,
        )
        assert got.trial_key == rec.trial_key
    want_runs = _snapshot(direct, _all_run_ids(today))
    got_runs = _snapshot(ported.direct(), _all_run_ids(ported))
    assert got_runs == want_runs
    assert set(got_runs) == {"golden-trial-1", "golden-baseline", "golden-failed"}
    assert got_runs["golden-trial-1"]["history"]["auc"] == [(0.81, 0), (0.83, 0)]  # each value logged once
    assert got_runs["golden-trial-1"]["artifacts"] == ["model/signature.json"]
    assert got_runs["golden-failed"]["tags"]["factory.failure_class"] == "compute_resource"
    # re-sending every record through the port writes nothing (the stored rows are unchanged)
    before = ported.run_state()
    for rec in RECORDS:
        tracker.record(_update(rec), timeout_s=LONG)
    assert ported.run_state() == before
    # the reads agree as well
    for key in ("golden-trial-1", "golden-failed"):
        [port_run] = tracker.find_runs(TRIAL_KEY_TAG, key, timeout_s=LONG)
        [direct_run] = direct.find_runs(TRIAL_KEY_TAG, key)
        assert (port_run.params, port_run.metrics, port_run.tags, port_run.status) == (
            direct_run.params,
            direct_run.metrics,
            direct_run.tags,
            direct_run.status,
        )
        assert tracker.get_run(port_run.run_id, timeout_s=LONG) == port_run


def test_p07_s1_versions_and_aliases_through_the_port_equal_the_direct_path(
    tmp_path: Path, template_db: Path
) -> None:
    today, ported = Store(tmp_path / "today", template_db), Store(tmp_path / "port", template_db)
    registry = LocalModelRegistry(ported.spec)

    def finished(store: Store, key: str) -> tuple[str, str]:
        run_id = (
            store.direct()
            .record(TrialRecord(trial_key=key, experiment="fraud_demo", status="FINISHED"))
            .run_id
        )
        return run_id, f"{store.direct().client.get_run(run_id).info.artifact_uri}/model"

    for key, alias in (("cand-a", "live"), ("cand-b", "live"), ("cand-c", "previous")):
        run_t, source_t = finished(today, f"run-{key}")
        run_p, source_p = finished(ported, f"run-{key}")
        want = today.direct().ensure_model_version(
            "fraud_demo", run_t, source_t, key, tags={"case": "fraud_demo"}
        )
        got = registry.ensure_version(
            "fraud_demo",
            candidate_key=key,
            run_id=run_p,
            source=source_p,
            tags={"case": "fraud_demo"},
            timeout_s=LONG,
        )
        assert (got.version, got.tags, got.candidate_key) == (want.version, want.tags, key)
        # the same source: the run's artifact location under each store's own root
        assert got.source.replace(run_p, "<run>").removeprefix(ported.mlflow.resolve().as_uri()) == (
            want.source.replace(run_t, "<run>").removeprefix(today.mlflow.resolve().as_uri())
        )
        today.direct().set_alias("fraud_demo", alias, want.version)
        moved = registry.set_alias("fraud_demo", alias, got.version, timeout_s=LONG)
        assert moved == got
    for alias in ("live", "previous"):
        want_v = today.direct().resolve_alias("fraud_demo", alias)
        got_v = registry.resolve_alias("fraud_demo", alias, timeout_s=LONG)
        assert (got_v.version, got_v.tags) == (want_v.version, want_v.tags)
        assert registry.get("fraud_demo", got_v.version, timeout_s=LONG) == got_v

    def registry_rows(store: Store) -> tuple[Any, ...]:
        return (
            tuple(store.rows("SELECT name, alias, version FROM registered_model_aliases ORDER BY 1, 2")),
            tuple(store.rows("SELECT name, version, key, value FROM model_version_tags ORDER BY 1, 2, 3")),
            tuple(store.rows("SELECT name, version, status FROM model_versions ORDER BY 1, 2")),
        )

    assert registry_rows(ported) == registry_rows(today)
    assert registry_rows(ported)[0] == (("fraud_demo", "live", 2), ("fraud_demo", "previous", 3))


def test_p07_s1_quick_records_through_the_port_as_the_port_reference_does(
    tmp_path: Path, template_db: Path
) -> None:
    """`quick.record.record_run` depends on the port only: the P03 fake (the port's reference semantics) and
    the local adapter end with the same runs."""
    from mlops_factory.quick import record

    unit = ROOT / "tests" / "unit" / "test_a05_quick_report.py"
    spec = importlib.util.spec_from_file_location("p07_a05_quick_report_fixtures", unit)
    assert spec is not None and spec.loader is not None
    fixtures = importlib.util.module_from_spec(spec)
    sys.modules["p07_a05_quick_report_fixtures"] = fixtures
    spec.loader.exec_module(fixtures)
    inputs = fixtures.make_inputs()

    fake = FakeExperimentTracker()
    store = Store(tmp_path / "local", template_db)
    local = LocalExperimentTracker(store.spec)
    assert record.record_run(inputs, fake, wall_seconds=4.0) == record.record_run(
        inputs, local, wall_seconds=4.0
    )

    def runs(port: ExperimentTracker) -> dict[str, tuple[Any, ...]]:
        prefix = f"quick-{inputs.run_id}-"
        keys = [r[0] for r in store.rows(f"SELECT value FROM tags WHERE key = '{TRIAL_KEY_TAG}'")]
        out = {}
        for key in keys:
            assert key.startswith(prefix)
            [run] = port.find_runs(TRIAL_KEY_TAG, key, timeout_s=LONG)
            tags = {k: v for k, v in run.tags.items() if not k.startswith("mlflow.")}
            out[key] = (run.experiment, run.status, run.params, run.metrics, tags)
        return out

    assert runs(local) == runs(fake)
    assert len(runs(local)) == 7


# ================================================================ P07-S1: errors and the composition root


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (TrackingConflict("same key, other content"), Conflict),
        (TrackingNotFound("run x: not found"), NotFound),
        (TrackingUnavailable("down"), PortUnavailable),
        (TrackingError("created but cannot be found"), PortUnavailable),
        (filelock.Timeout("lock"), PortTimeout),
        (OSError("disk"), PortUnavailable),
        # after the input check, a ValueError comes from a stored value or from the middle of a write: the
        # outcome is unknown, so it is never `Refused` ("nothing applied")
        (ValueError("a stored value that cannot be decoded"), PortUnavailable),
    ],
)
def test_p07_s1_todays_errors_become_port_errors(exc: Exception, expected: type[PortError]) -> None:
    assert type(port_error(exc)) is expected
    assert type(port_error(exc, writing=True)) is expected
    assert port_error(RuntimeError("a bug")) is None  # a programming error is not dressed up as a port error


def test_p07_s1_mlflow_exceptions_are_mapped_by_their_error_code() -> None:
    from mlflow.exceptions import MlflowException
    from mlflow.protos import databricks_pb2

    codes = {
        "INVALID_PARAMETER_VALUE": Refused,
        "RESOURCE_ALREADY_EXISTS": Conflict,
        "RESOURCE_DOES_NOT_EXIST": NotFound,
        "INTERNAL_ERROR": PortUnavailable,
        "TEMPORARILY_UNAVAILABLE": PortUnavailable,
    }
    for code, expected in codes.items():
        exc = MlflowException("x", error_code=getattr(databricks_pb2, code))
        assert exc.error_code == code
        assert type(port_error(exc)) is expected, code
    # MLflow may refuse the second step of a write after the first was applied: outcome unknown, not Refused
    refused = MlflowException("x", error_code=databricks_pb2.INVALID_PARAMETER_VALUE)
    assert type(port_error(refused, writing=True)) is PortUnavailable
    with pytest.raises(ValidationError) as info:
        TrialRecord(trial_key="Upper-Case", experiment="e")
    assert type(port_error(info.value)) is PortUnavailable  # outside the input check


def test_p07_s1_the_adapters_raise_port_errors_with_todays_error_as_the_cause(
    tmp_path: Path, template_db: Path
) -> None:
    store = Store(tmp_path / "s", template_db)
    tracker = LocalExperimentTracker(store.spec)
    with pytest.raises(NotFound) as missing:
        tracker.get_run("not-a-run-id", timeout_s=LONG)
    assert isinstance(missing.value.__cause__, TrackingNotFound)
    # the input check refuses before the store is touched: nothing is written
    before = store.run_state(), store.count("experiments")
    with pytest.raises(Refused):
        tracker.ensure_experiment("bad name with spaces", timeout_s=LONG)
    with pytest.raises(Refused):
        tracker.record(TrialUpdate(trial_key="Upper", experiment="e"), timeout_s=LONG)  # not an Identifier
    with pytest.raises(Refused):
        tracker.ensure_run("trial-x", "bad name", tags={}, timeout_s=LONG)
    with pytest.raises(Refused):
        tracker.find_runs("bad tag!", "v", timeout_s=LONG)
    assert (store.run_state(), store.count("experiments")) == before
    # a ValueError in the middle of a write is outcome-unknown: `record` created the run, then could not
    # digest the signature (a NaN); the port says PortUnavailable and the run is there to confirm
    nan = TrialUpdate(trial_key="trial-nan", experiment="e", signature={"inputs": float("nan")})
    with pytest.raises(PortUnavailable) as midway:
        tracker.record(nan, timeout_s=LONG)
    assert isinstance(midway.value.__cause__, ValueError)
    assert len(tracker.find_runs(TRIAL_KEY_TAG, "trial-nan", timeout_s=LONG)) == 1
    # a stored value the port cannot represent (a NaN metric logged outside the factory) is not `Refused`
    [run] = tracker.find_runs(TRIAL_KEY_TAG, "trial-nan", timeout_s=LONG)
    store.direct().client.log_metric(run.run_id, "auc", float("nan"))
    with pytest.raises(PortUnavailable) as undecodable:
        tracker.get_run(run.run_id, timeout_s=LONG)
    assert isinstance(undecodable.value.__cause__, ValidationError)
    with pytest.raises(ValueError, match="timeout_s"):
        tracker.ensure_experiment("e", timeout_s=0)

    def down() -> MlflowTracking:
        raise TrackingUnavailable("MLflow tracking is unavailable")

    offline = LocalModelRegistry(store.spec, opener=down)
    with pytest.raises(PortUnavailable) as unavailable:
        offline.resolve_alias("fraud_demo", "live", timeout_s=LONG)
    assert isinstance(unavailable.value.__cause__, TrackingUnavailable)
    # a run written outside the factory (no trial key) is not a run of the port
    foreign = store.direct().client.create_run(store.direct().ensure_experiment("foreign"))
    with pytest.raises(Conflict, match=r"no factory\.trial_key"):
        tracker.get_run(foreign.info.run_id, timeout_s=LONG)


def test_p07_s1_the_composition_root_builds_the_tracker_and_registry_at_todays_store(tmp_path: Path) -> None:
    paths = FactoryPaths(tmp_path)
    ports = composition.build(paths)
    assert isinstance(ports.tracker, ExperimentTracker) and isinstance(ports.tracker, LocalExperimentTracker)
    assert isinstance(ports.registry, ModelRegistry) and isinstance(ports.registry, LocalModelRegistry)
    # the case pipelines' choice: the running factory server, else the SQLite file
    auto = MlflowStore(mlflow_dir=paths.mlflow, lock_dir=paths.locks / "tracking", use_running_server=True)
    assert ports.tracker.store == ports.registry.store == auto
    quick = composition.experiment_tracker(paths, server=False)
    assert isinstance(quick, LocalExperimentTracker) and not quick.store.use_running_server
    explicit = composition.model_registry(paths, tracking_uri="http://127.0.0.1:5999")
    assert isinstance(explicit, LocalModelRegistry) and explicit.store.tracking_uri == "http://127.0.0.1:5999"
    # with no server state file, the store is today's SQLite file (`MlflowTracking.local`)
    opened = auto.open()
    assert not opened.is_http and opened.tracking_uri == f"sqlite:///{paths.mlflow.resolve() / 'mlflow.db'}"
    assert not (paths.mlflow / "server.json").exists()


def test_p07_s1_building_the_ports_imports_no_mlflow(tmp_path: Path) -> None:
    code = (
        "import sys\n"
        "from pathlib import Path\n"
        "from mlops_factory import composition\n"
        "from mlops_factory.paths import FactoryPaths\n"
        f"ports = composition.build(FactoryPaths(Path({str(tmp_path)!r})))\n"
        "assert ports.tracker is not None and ports.registry is not None\n"
        "print(sorted(m for m in sys.modules if m == 'mlflow' or m.startswith('mlflow.')"
        " or m == 'mlops_factory.tracking.mlflow_adapter'))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env={"FACTORY_NO_NETWORK": "1", "PATH": "/usr/bin:/bin"},
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.strip().splitlines()[-1] == "[]"


# ======================================================================= P07-S1: pinned files untouched


# V16 (ADR-0086): the case packages and pipeline directories were renamed `<case>` -> `<case>_demo`. A renamed
# file is compared with the bytes of its predecessor at the baseline commit (a moved file with the same bytes
# is no change); the changed files are recorded in contracts/pins/accepted-changes.yaml under the new path.
_CASE_DIR = r"(src/mlops_factory/cases|pipelines)/(anomaly|fraud|forecast|recommendation|vision|nlp)"


def _predecessor(path: str) -> str:
    """The path a file had before the V16 rename (the path itself when it was not renamed)."""
    return re.sub(rf"^{_CASE_DIR}_demo/", r"\1/\2/", path)


def _successor(path: str) -> str:
    """The path a file of the baseline commit has since the V16 rename."""
    return re.sub(rf"^{_CASE_DIR}/", r"\1/\2_demo/", path)


def _blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest()


def _pinned_paths() -> set[str]:
    """The files P07 must not edit: the case packages, the shared case and evaluation interfaces, the stage
    runner, the tracking interface and module, and every code dep of a pipeline spec (read from the YAML)."""
    out = {
        "src/mlops_factory/tracking/mlflow_adapter.py",
        "src/mlops_factory/interfaces/tracking.py",
        "src/mlops_factory/interfaces/cases.py",
        "src/mlops_factory/interfaces/evaluation.py",
        "src/mlops_factory/pipelines/stage.py",
    }
    for spec in sorted((ROOT / "pipelines").glob("*/pipeline.yaml")):
        doc = yaml.safe_load(spec.read_text(encoding="utf-8"))
        out.update(str(p) for p in doc.get("common_code_deps") or [])
        for stage in doc.get("stages") or []:
            out.update(str(p) for p in stage.get("code_deps") or [])
    out.update(
        p.relative_to(ROOT).as_posix()
        for p in (ROOT / "src" / "mlops_factory" / "cases").rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    )
    return out


def test_p07_s1_the_case_packages_and_the_pinned_tracking_module_are_not_edited() -> None:
    """The pinned files equal START_COMMIT (the commit P07 started from). M17's re-pin edits these files on
    purpose and moves this pin to its own commit."""
    pinned = _pinned_paths()
    assert "uv.lock" in pinned and "src/mlops_factory/pipelines/stage.py" in pinned
    assert len(pinned) > 80, f"the pipeline specs name too few code deps: {len(pinned)}"
    git = shutil.which("git")
    assert git is not None, "git is needed to compare the pinned files (no skip)"
    listed = subprocess.run(
        [git, "ls-tree", "-r", "-z", START_COMMIT, "--", *sorted(_predecessor(p) for p in pinned)],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    assert listed.returncode == 0, listed.stderr.decode()[-500:]
    blobs = {}
    for entry in listed.stdout.split(b"\0"):
        if entry:
            meta, _, name = entry.partition(b"\t")
            blobs[_successor(name.decode())] = meta.split()[2].decode()
    added = sorted(pinned - set(blobs))
    assert not added, f"pinned files that did not exist at {START_COMMIT}: {added}"
    changed = sorted(p for p in pinned if _blob((ROOT / p).read_bytes()) != blobs[p])
    # uv.lock: the one accepted change since, mcp for the agent broker (M15 G15, the user's decision of
    # 2026-12-05; what it invalidates is recorded in tasks/G15.yaml), pinned to that exact digest
    lock = hashlib.sha256((ROOT / "uv.lock").read_bytes()).hexdigest()
    if lock in (
        "a61d9fdd0171f7e46304133c9ea88f482c4a50bfafe142b740d42a49dc1a8ac6",
        "27750f715a7ec6043e267dadb81eb2543904e9430fb4384ef2bba879635ed8a2",
    ):  # G15, then V09 (Linux arm64, M17)
        changed = [p for p in changed if p != "uv.lock"]
    # the changes recorded with their exact digest as a human decision (M17)
    changed = [p for p in changed if not accepted_pins.accepted(p, (ROOT / p).read_bytes())]
    assert not changed, f"P07 must not edit these files: {changed}"
    assert Path(mlflow_adapter.__file__).resolve() == ROOT / "src/mlops_factory/tracking/mlflow_adapter.py"
