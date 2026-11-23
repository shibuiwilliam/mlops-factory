"""MLflow-backed `TrackingStore` with idempotent runs/versions and ledger reconciliation (R01).

Responsibilities (docs/design/03-stack.md): MLflow holds experiments, runs and the model registry;
the Factory control ledger stays the source of truth for jobs. This adapter projects ledger facts
into MLflow and can always be re-run:

- One logical trial = one MLflow run, keyed by the tag `factory.trial_key`. `ensure_run` searches
  before it creates (under a host-wide file lock), so a re-send or a lost response never creates a
  second run. `record` applies a `TrialRecord` as a diff (params are immutable, metrics are logged
  only when their latest value differs, a terminal run is frozen), so replaying it is a no-op.
- One candidate = one registry version, keyed by the version tag `factory.candidate_key`.
  `ensure_model_version` returns the numeric version; only a FINISHED run can be registered.
  Aliases are mutable pointers; callers pin the numeric version (stages are never used).
- When MLflow is unreachable every call raises `TrackingUnavailable`; `record_or_queue` then puts
  the record into the ledger outbox and `reconcile` later replays it, attaches the run id to the
  job exactly once, and closes runs left RUNNING by failed/cancelled jobs.

Importing this module sets the no-egress MLflow environment (`tracking.env`) before mlflow loads.
"""

from __future__ import annotations

import re
import time
from collections.abc import Collection, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal, cast
from urllib.parse import urlparse

from filelock import FileLock
from pydantic import Field, StringConstraints, model_validator

from mlops_factory.canonical import digest_json, sha256_hex
from mlops_factory.contracts.base import Digest, FactoryModel, Identifier, NonEmptyStr
from mlops_factory.contracts.manifests import FailureClass, Resources
from mlops_factory.control.db import write_tx
from mlops_factory.control.ledger import Ledger, StaleVersion
from mlops_factory.interfaces.tracking import ModelVersionInfo, RunInfo, RunStatus, TrackingUnavailable
from mlops_factory.tracking.env import apply_client_env

apply_client_env()

from mlflow.entities import (  # noqa: E402  (after the no-egress environment is set)
    Dataset,
    DatasetInput,
    InputTag,
    Metric,
    Param,
    Run,
    RunTag,
    ViewType,
)
from mlflow.entities.model_registry import ModelVersion  # noqa: E402
from mlflow.exceptions import MlflowException  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

TAG_TRIAL = "factory.trial_key"
TAG_JOB = "factory.job_id"
TAG_CASE = "factory.case_id"
TAG_REQUEST = "factory.request_id"
TAG_BASELINE = "factory.baseline"
TAG_FAILURE = "factory.failure_class"
TAG_SIGNATURE = "factory.signature_digest"
TAG_DATASET_PREFIX = "factory.dataset."
TAG_CANDIDATE = "factory.candidate_key"
TAG_DUPLICATE_OF = "factory.duplicate_of"
INPUT_TAG_CONTEXT = "mlflow.data.context"
INPUT_TAG_DIGEST = "factory.digest"
SIGNATURE_ARTIFACT = "model/signature.json"
RESOURCE_METRICS = {
    "wall_seconds": "resource.wall_seconds",
    "cpu_seconds": "resource.cpu_seconds",
    "peak_rss_mib": "resource.peak_rss_mib",
}
OUTBOX_KIND = "tracking.record"
TERMINAL_RUN = frozenset({"FINISHED", "FAILED", "KILLED"})
JOB_TO_RUN_STATUS = {"succeeded": "FINISHED", "failed": "FAILED", "cancelled": "KILLED"}
_UNAVAILABLE_CODES = frozenset({"TEMPORARILY_UNAVAILABLE"})
_BATCH = {"metrics": 1000, "params": 100, "tags": 100}  # mlflow log_batch limits

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/\-]{0,199}$")  # experiment / registered model
_KEY = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/\-]{0,249}$")  # tag / param / metric keys
_VALUE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/@+=\-]{0,499}$")  # values usable in a search filter
_RUN_ID = re.compile(r"^[0-9a-f]{32}$")

ExperimentName = Annotated[str, StringConstraints(pattern=_NAME.pattern)]
Key = Annotated[str, StringConstraints(pattern=_KEY.pattern)]
FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


class TrackingError(RuntimeError):
    pass


class TrackingConflict(TrackingError):
    """Same logical key (trial / candidate), different content: refused (HTTP 409 semantics)."""


class TrackingNotFound(KeyError):
    """Unknown run, model version or alias (a KeyError, like the shared InMemoryTracking double)."""


# ---------------------------------------------------------------------- records


class DatasetRef(FactoryModel):
    """A reference to a dataset by manifest and digest; never the data itself."""

    name: Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_.\-/]{0,99}$")]
    digest: Digest
    context: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,31}$")]  # train / dev / ...
    source: NonEmptyStr  # e.g. project-relative manifest path


class TrialRecord(FactoryModel):
    """What one trial reports to tracking. Re-sending the same record is a no-op."""

    schema_version: Literal["factory.tracking-record/v1"] = "factory.tracking-record/v1"
    trial_key: Identifier
    experiment: ExperimentName
    status: Literal["RUNNING", "FINISHED", "FAILED", "KILLED"] = "RUNNING"
    job_id: Identifier | None = None
    case_id: Identifier | None = None
    request_id: Identifier | None = None
    baseline: bool = False
    params: dict[Key, str | int | float | bool] = {}
    metrics: dict[Key, FiniteFloat] = {}
    datasets: list[DatasetRef] = []
    resources: Resources | None = None
    failure_class: FailureClass | None = None
    signature: dict[str, Any] | None = None  # mlflow ModelSignature.to_dict()
    tags: dict[Key, str] = {}

    @model_validator(mode="after")
    def _consistency(self) -> TrialRecord:
        if self.status in ("RUNNING", "FINISHED") and self.failure_class is not None:
            raise ValueError(f"a {self.status} run cannot carry a failure class")
        if self.status in ("FAILED", "KILLED") and self.failure_class is None:
            raise ValueError(f"a {self.status} run needs a failure class (KILLED: 'cancelled')")
        reserved = [k for k in self.tags if k.startswith(("factory.", "mlflow."))]
        if reserved:
            raise ValueError(f"tags {reserved} are reserved for the adapter / mlflow")
        clash = set(self.metrics) & set(RESOURCE_METRICS.values())
        if clash:
            raise ValueError(f"metrics {sorted(clash)} are reserved for resources")
        if self.signature is not None and not set(self.signature) <= {"inputs", "outputs", "params"}:
            raise ValueError("signature must be mlflow ModelSignature.to_dict() output")
        return self


def signature_from_examples(inputs: Any, outputs: Any = None) -> dict[str, Any]:
    """Model signature (schema only, no values) inferred by mlflow from small example frames."""
    from mlflow.models import infer_signature

    return dict(infer_signature(inputs, outputs).to_dict())


def _param_str(value: str | int | float | bool) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return repr(value)
    return str(value)


def _check(pattern: re.Pattern[str], value: str, what: str) -> str:
    if not isinstance(value, str) or not pattern.match(value):
        raise ValueError(f"invalid {what}: {value!r}")
    return value


# ---------------------------------------------------------------------- error mapping


def _is_transport_failure(exc: BaseException) -> bool:
    import http.client

    import sqlalchemy.exc
    import urllib3.exceptions

    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(
            cur,
            OSError  # requests.RequestException, ConnectionError, TimeoutError, socket errors
            | urllib3.exceptions.HTTPError
            | http.client.HTTPException
            | sqlalchemy.exc.OperationalError,
        ):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


@contextmanager
def _mlflow_errors(what: str) -> Iterator[None]:
    import sqlalchemy.exc

    try:
        yield
    except MlflowException as exc:
        if exc.error_code in _UNAVAILABLE_CODES or _is_transport_failure(exc):
            raise TrackingUnavailable(f"{what}: MLflow tracking is unavailable") from exc
        if exc.error_code == "RESOURCE_DOES_NOT_EXIST":
            raise TrackingNotFound(f"{what}: not found") from exc
        raise
    except (OSError, sqlalchemy.exc.OperationalError) as exc:
        raise TrackingUnavailable(f"{what}: MLflow tracking is unavailable") from exc


# ---------------------------------------------------------------------- reconciliation report


@dataclass
class ReconcileReport:
    replayed: list[str] = field(default_factory=list)  # outbox entries applied
    attached: dict[str, str] = field(default_factory=dict)  # job_id -> run_id (newly recorded)
    terminated: dict[str, str] = field(default_factory=dict)  # run_id -> status
    missing: list[str] = field(default_factory=list)  # jobs with a trial key and no run yet
    incomplete: list[str] = field(default_factory=list)  # succeeded jobs whose run never got a result
    conflicts: list[str] = field(default_factory=list)
    unavailable: bool = False

    @property
    def changed(self) -> bool:
        return bool(self.replayed or self.attached or self.terminated)

    def to_json(self) -> dict[str, Any]:
        return {
            "replayed": self.replayed,
            "attached": self.attached,
            "terminated": self.terminated,
            "missing": self.missing,
            "incomplete": self.incomplete,
            "conflicts": self.conflicts,
            "unavailable": self.unavailable,
        }


# ---------------------------------------------------------------------- adapter


def validate_tracking_uri(uri: str) -> str:
    """Loopback HTTP (`http://127.0.0.1:<port>`) or an absolute SQLite file; nothing else."""
    p = urlparse(uri)
    if p.scheme == "http":
        if p.hostname not in ("127.0.0.1", "localhost") or p.port is None or p.path not in ("", "/"):
            raise ValueError(f"tracking URI must be loopback http://127.0.0.1:<port>, got {uri!r}")
        return uri.rstrip("/")
    if p.scheme == "sqlite" and uri.startswith("sqlite:////"):
        return uri
    raise ValueError(f"unsupported tracking URI {uri!r} (loopback http or sqlite:////abs/path)")


class MlflowTracking:
    """TrackingStore over the factory MLflow server (or, offline, directly over its SQLite file)."""

    def __init__(
        self,
        tracking_uri: str,
        *,
        lock_dir: Path,
        artifact_root: Path | None = None,
        lock_timeout_s: float = 120.0,
    ) -> None:
        self.tracking_uri = validate_tracking_uri(tracking_uri)
        self.is_http = self.tracking_uri.startswith("http://")
        if not self.is_http and artifact_root is None:
            raise ValueError("a direct SQLite store needs an artifact_root")
        self.artifact_root = artifact_root.resolve() if artifact_root else None
        self.lock_dir = lock_dir
        self.lock_dir.mkdir(parents=True, exist_ok=True)
        self.lock_timeout_s = lock_timeout_s
        self.client = MlflowClient(tracking_uri=self.tracking_uri, registry_uri=self.tracking_uri)
        self._exp_ids: dict[str, str] = {}
        self._exp_names: dict[str, str] = {}

    @classmethod
    def for_server(cls, url: str, *, lock_dir: Path) -> MlflowTracking:
        return cls(url, lock_dir=lock_dir)

    @classmethod
    def local(cls, mlflow_dir: Path) -> MlflowTracking:
        """Direct SQLite access for offline tools and tests when no server is running."""
        d = mlflow_dir.resolve()
        (d / "artifacts").mkdir(parents=True, exist_ok=True)
        return cls(f"sqlite:///{d / 'mlflow.db'}", lock_dir=d / "locks", artifact_root=d / "artifacts")

    # ------------------------------------------------------------------ helpers

    @contextmanager
    def _lock(self, kind: str, key: str) -> Iterator[None]:
        """Host-wide lock per logical key (all writers of one MLflow share `lock_dir`). Not
        reentrant: never nest two `_lock` calls for the same key."""
        name = f"{kind}-{sha256_hex(key.encode())[:24]}.lock"
        with FileLock(str(self.lock_dir / name), timeout=self.lock_timeout_s):
            yield

    def _experiment_name(self, exp_id: str) -> str:
        if exp_id not in self._exp_names:
            with _mlflow_errors(f"experiment {exp_id}"):
                self._exp_names[exp_id] = self.client.get_experiment(exp_id).name
        return self._exp_names[exp_id]

    def _experiment_ids(self) -> list[str]:
        ids: list[str] = []
        token: str | None = None
        with _mlflow_errors("search experiments"):
            while True:
                page = self.client.search_experiments(
                    view_type=ViewType.ACTIVE_ONLY, max_results=1000, page_token=token
                )
                ids.extend(e.experiment_id for e in page)
                token = page.token
                if not token:
                    return ids

    def _search_runs(self, filter_string: str) -> list[Run]:
        exp_ids = self._experiment_ids()
        if not exp_ids:
            return []
        out: list[Run] = []
        token: str | None = None
        with _mlflow_errors("search runs"):
            while True:
                page = self.client.search_runs(
                    exp_ids,
                    filter_string,
                    run_view_type=ViewType.ACTIVE_ONLY,
                    max_results=1000,
                    order_by=["attributes.start_time ASC"],
                    page_token=token,
                )
                out.extend(page)
                token = page.token
                if not token:
                    return out

    def _find(self, tag: str, value: str) -> list[Run]:
        _check(_KEY, tag, "tag key")
        _check(_VALUE, value, "tag value")
        runs = [
            r for r in self._search_runs(f"tags.`{tag}` = '{value}'") if TAG_DUPLICATE_OF not in r.data.tags
        ]
        return sorted(runs, key=lambda r: (r.info.start_time or 0, r.info.run_id))

    def _raw_run(self, run_id: str) -> Run:
        if not isinstance(run_id, str) or not _RUN_ID.match(run_id):
            raise TrackingNotFound(f"run {run_id!r}: not an MLflow run id")
        with _mlflow_errors(f"run {run_id}"):
            return self.client.get_run(run_id)

    def _info(self, run: Run) -> RunInfo:
        return RunInfo(
            run_id=run.info.run_id,
            experiment=self._experiment_name(run.info.experiment_id),
            status=cast(RunStatus, run.info.status),
            tags=dict(run.data.tags),
            params=dict(run.data.params),
            metrics={k: float(v) for k, v in run.data.metrics.items()},
        )

    @staticmethod
    def _mv_info(mv: ModelVersion) -> ModelVersionInfo:
        return ModelVersionInfo(
            name=mv.name,
            version=int(mv.version),
            run_id=str(mv.run_id),
            source=str(mv.source),
            tags=dict(mv.tags or {}),
        )

    def _converge_runs(self, runs: list[Run]) -> Run:
        """Several active runs for one trial (a writer that bypassed the lock, or a resent create):
        keep the earliest, mark the others `factory.duplicate_of` and soft-delete them."""
        canonical, extras = runs[0], runs[1:]
        with _mlflow_errors("converge duplicate runs"):
            for extra in extras:
                self.client.set_tag(extra.info.run_id, TAG_DUPLICATE_OF, canonical.info.run_id)
                if extra.info.status not in TERMINAL_RUN:
                    self.client.set_terminated(extra.info.run_id, "KILLED")
                self.client.delete_run(extra.info.run_id)
        return canonical

    # ------------------------------------------------------------------ TrackingStore protocol

    def get_run(self, run_id: str) -> RunInfo:
        return self._info(self._raw_run(run_id))

    def find_runs(self, tag: str, value: str) -> list[RunInfo]:
        """Active runs with `tag == value`, oldest first (marked duplicates excluded)."""
        return [self._info(r) for r in self._find(tag, value)]

    # Exception contract (interfaces/tracking.py): lookups raise KeyError (TrackingNotFound) for an
    # unknown - including a malformed - run id, version or alias, and TrackingUnavailable when MLflow
    # cannot be reached; MlflowException(RESOURCE_DOES_NOT_EXIST) never leaks.

    def get_model_version(self, name: str, version: int) -> ModelVersionInfo:
        if not isinstance(name, str) or not _NAME.match(name):
            raise TrackingNotFound(f"model {name!r}: not a registered model name")
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            raise TrackingNotFound(f"model {name} version {version!r}: not a numeric registry version")
        with _mlflow_errors(f"model {name} v{version}"):
            return self._mv_info(self.client.get_model_version(name, str(version)))

    def resolve_alias(self, name: str, alias: str) -> ModelVersionInfo:
        """The numeric version an alias points to *now*. Pin the returned `version`, not the alias."""
        if not isinstance(name, str) or not _NAME.match(name):
            raise TrackingNotFound(f"model {name!r}: not a registered model name")
        if not isinstance(alias, str) or not _KEY.match(alias):
            raise TrackingNotFound(f"model {name}@{alias!r}: not an alias")
        with _mlflow_errors(f"model {name}@{alias}"):
            try:
                return self._mv_info(self.client.get_model_version_by_alias(name, alias))
            except MlflowException as exc:
                # mlflow 3.18 reports a missing alias as INVALID_PARAMETER_VALUE
                if exc.error_code == "INVALID_PARAMETER_VALUE" and alias not in (
                    self.client.get_registered_model(name).aliases or {}
                ):
                    raise TrackingNotFound(f"model {name}@{alias}: alias not set") from exc
                raise

    # ------------------------------------------------------------------ experiments & runs

    def ensure_experiment(self, name: str) -> str:
        _check(_NAME, name, "experiment name")
        if name in self._exp_ids:
            return self._exp_ids[name]
        with _mlflow_errors(f"experiment {name}"):
            exp = self.client.get_experiment_by_name(name)
            if exp is None:
                location = (self.artifact_root / name).as_uri() if self.artifact_root else None
                try:
                    self.client.create_experiment(name, artifact_location=location)
                except MlflowException as exc:  # created concurrently, or response lost
                    if exc.error_code != "RESOURCE_ALREADY_EXISTS":
                        raise
                exp = self.client.get_experiment_by_name(name)
        if exp is None or exp.lifecycle_stage != "active":
            raise TrackingConflict(f"experiment {name!r} is deleted; restore it or use another name")
        self._exp_ids[name] = exp.experiment_id
        self._exp_names[exp.experiment_id] = name
        return str(exp.experiment_id)

    def ensure_run(self, trial_key: str, experiment: str, tags: Mapping[str, str] | None = None) -> RunInfo:
        """The single run of `trial_key`: found by its tag, created only if none exists."""
        _check(_VALUE, trial_key, "trial key")
        exp_id = self.ensure_experiment(experiment)
        with self._lock("run", trial_key):
            return self._info(self._ensure_run_locked(trial_key, exp_id, experiment, tags))

    def _ensure_run_locked(
        self, trial_key: str, exp_id: str, experiment: str, tags: Mapping[str, str] | None
    ) -> Run:
        runs = self._find(TAG_TRIAL, trial_key)
        if not runs:
            with _mlflow_errors(f"create run {trial_key}"):
                self.client.create_run(
                    exp_id, tags={**(tags or {}), TAG_TRIAL: trial_key}, run_name=trial_key
                )
            runs = self._find(TAG_TRIAL, trial_key)
            if not runs:
                raise TrackingError(f"run for {trial_key} was created but cannot be found")
        run = self._converge_runs(runs) if len(runs) > 1 else runs[0]
        if run.info.experiment_id != exp_id:
            raise TrackingConflict(
                f"trial {trial_key} is recorded in experiment "
                f"{self._experiment_name(run.info.experiment_id)!r}, not {experiment!r}"
            )
        return run

    def record(self, rec: TrialRecord) -> RunInfo:
        """Apply a trial record to its single run (idempotent; a terminal run is frozen).

        The whole read-diff-write runs under the trial's host lock, so concurrent re-sends of one
        trial neither create a second run nor log a metric twice."""
        identity = {TAG_BASELINE: "true" if rec.baseline else "false", **rec.tags}
        for tag, value in ((TAG_JOB, rec.job_id), (TAG_CASE, rec.case_id), (TAG_REQUEST, rec.request_id)):
            if value is not None:
                identity[tag] = value
        exp_id = self.ensure_experiment(rec.experiment)
        with self._lock("run", rec.trial_key):
            run = self._ensure_run_locked(rec.trial_key, exp_id, rec.experiment, identity)
            return self._apply(rec, run, identity)

    def _apply(self, rec: TrialRecord, run: Run, identity: Mapping[str, str]) -> RunInfo:
        run_id = run.info.run_id
        status = run.info.status
        terminal = status in TERMINAL_RUN
        if terminal and rec.status == "RUNNING":
            return self._info(run)  # a stale progress snapshot; the terminal record already won
        if terminal and rec.status != status:
            raise TrackingConflict(f"run of {rec.trial_key} is {status}; refusing {rec.status}")

        want_tags = dict(identity)
        if rec.failure_class is not None:
            want_tags[TAG_FAILURE] = rec.failure_class
        for ds in rec.datasets:
            want_tags[f"{TAG_DATASET_PREFIX}{ds.name}"] = ds.digest
        sig_digest = digest_json(rec.signature) if rec.signature is not None else None
        if sig_digest is not None:
            want_tags[TAG_SIGNATURE] = sig_digest
        want_metrics = dict(rec.metrics)
        if rec.resources is not None:
            for fld, key in RESOURCE_METRICS.items():
                value = getattr(rec.resources, fld)
                if value is not None:
                    want_metrics[key] = float(value)

        new_params: dict[str, str] = {}
        for k, v in rec.params.items():
            s = _param_str(v)
            cur = run.data.params.get(k)
            if cur is None:
                new_params[k] = s
            elif cur != s:
                raise TrackingConflict(f"param {k!r} of {rec.trial_key} is {cur!r}; refusing {s!r}")
        new_metrics = {k: v for k, v in want_metrics.items() if run.data.metrics.get(k) != v}
        new_tags = {k: v for k, v in want_tags.items() if run.data.tags.get(k) != v}
        logged = {
            (i.dataset.name, {t.key: t.value for t in i.tags}.get(INPUT_TAG_DIGEST))
            for i in (run.inputs.dataset_inputs if run.inputs is not None else [])
        }
        new_datasets = [d for d in rec.datasets if (d.name, d.digest) not in logged]
        if terminal and (new_params or new_metrics or new_tags or new_datasets):
            raise TrackingConflict(
                f"run of {rec.trial_key} is already {status} with different content "
                f"(params {sorted(new_params)}, metrics {sorted(new_metrics)}, tags {sorted(new_tags)})"
            )
        with _mlflow_errors(f"record {rec.trial_key}"):
            if new_datasets:
                self.client.log_inputs(run_id, datasets=[self._dataset_input(d) for d in new_datasets])
            if rec.signature is not None and TAG_SIGNATURE in new_tags:
                # the artifact first, its digest tag after: a crash in between only repeats the upload
                self.client.log_dict(run_id, rec.signature, SIGNATURE_ARTIFACT)
            self._log_batch(run_id, new_params, new_metrics, new_tags)
            if rec.status in TERMINAL_RUN:
                self.client.set_terminated(run_id, rec.status)
        return self.get_run(run_id)

    @staticmethod
    def _dataset_input(d: DatasetRef) -> DatasetInput:
        # mlflow limits dataset digests to 36 chars: it shows a 32-hex prefix, the full digest is a tag
        ds = Dataset(
            name=d.name,
            digest=d.digest.removeprefix("sha256:")[:32],
            source_type="factory",
            source=d.source,
            schema=None,
            profile=None,
        )
        return DatasetInput(
            ds, tags=[InputTag(INPUT_TAG_CONTEXT, d.context), InputTag(INPUT_TAG_DIGEST, d.digest)]
        )

    def _log_batch(
        self, run_id: str, params: Mapping[str, str], metrics: Mapping[str, float], tags: Mapping[str, str]
    ) -> None:
        ts = int(time.time() * 1000)
        p = [Param(k, v) for k, v in params.items()]
        m = [Metric(k, float(v), ts, 0) for k, v in metrics.items()]
        t = [RunTag(k, v) for k, v in tags.items()]
        while p or m or t:
            self.client.log_batch(
                run_id,
                metrics=m[: _BATCH["metrics"]],
                params=p[: _BATCH["params"]],
                tags=t[: _BATCH["tags"]],
            )
            p, m, t = p[_BATCH["params"] :], m[_BATCH["metrics"] :], t[_BATCH["tags"] :]

    # ------------------------------------------------------------------ registry

    def ensure_registered_model(self, name: str) -> None:
        _check(_NAME, name, "model name")
        with _mlflow_errors(f"registered model {name}"):
            try:
                self.client.create_registered_model(name)
            except MlflowException as exc:  # exists already, or our earlier response was lost
                if exc.error_code != "RESOURCE_ALREADY_EXISTS":
                    raise

    def _versions_for(self, name: str, candidate_key: str) -> list[ModelVersion]:
        out: list[ModelVersion] = []
        token: str | None = None
        with _mlflow_errors(f"search versions of {name}"):
            while True:
                page = self.client.search_model_versions(
                    f"name = '{name}' and tags.`{TAG_CANDIDATE}` = '{candidate_key}'",
                    max_results=1000,
                    page_token=token,
                )
                out.extend(page)
                token = page.token
                if not token:
                    break
        return sorted(
            (v for v in out if TAG_DUPLICATE_OF not in (v.tags or {})), key=lambda v: int(v.version)
        )

    def ensure_model_version(
        self,
        name: str,
        run_id: str,
        source: str,
        candidate_key: str,
        *,
        tags: Mapping[str, str] | None = None,
    ) -> ModelVersionInfo:
        """The single registry version of `candidate_key` (numeric). Re-sends and lost responses
        return the existing version; the same key with another run or source is a conflict."""
        _check(_NAME, name, "model name")
        _check(_VALUE, candidate_key, "candidate key")
        extra = dict(tags or {})
        reserved = [k for k in extra if k in (TAG_CANDIDATE, TAG_DUPLICATE_OF) or k.startswith("mlflow.")]
        if reserved:
            raise ValueError(f"version tags {reserved} are reserved")
        run = self._raw_run(run_id)
        if run.info.status != "FINISHED":
            raise TrackingConflict(
                f"run {run_id} is {run.info.status}; only a FINISHED run can be registered"
            )
        if not source.startswith(str(run.info.artifact_uri).rstrip("/") + "/"):
            raise TrackingConflict(f"source {source!r} is not an artifact of run {run_id}")
        with self._lock("version", f"{name}\n{candidate_key}"):
            found = self._versions_for(name, candidate_key)
            if not found:
                self.ensure_registered_model(name)
                with _mlflow_errors(f"create version of {name} for {candidate_key}"):
                    self.client.create_model_version(
                        name, source, run_id=run_id, tags={**extra, TAG_CANDIDATE: candidate_key}
                    )
                found = self._versions_for(name, candidate_key)
                if not found:
                    raise TrackingError(
                        f"version of {name} for {candidate_key} was created but cannot be found"
                    )
            canonical = found[0]
            if len(found) > 1:
                with _mlflow_errors("converge duplicate versions"):
                    for dup in found[1:]:
                        self.client.set_model_version_tag(
                            name, dup.version, TAG_DUPLICATE_OF, str(canonical.version)
                        )
        info = self._mv_info(canonical)
        if info.run_id != run_id or info.source != source:
            raise TrackingConflict(
                f"candidate {candidate_key} is already version {info.version} of {name} "
                f"(run {info.run_id}, source {info.source})"
            )
        return info

    def set_alias(self, name: str, alias: str, version: int) -> None:
        """Move a mutable alias. Pinned numeric versions are not affected."""
        _check(_KEY, alias, "alias")
        self.get_model_version(name, version)  # must exist; raises TrackingNotFound
        with _mlflow_errors(f"alias {name}@{alias}"):
            self.client.set_registered_model_alias(name, alias, str(version))

    # ------------------------------------------------------------------ UI links

    def ui_run_url(self, run_id: str) -> str:
        if not self.is_http:
            raise ValueError("UI links need the tracking server")
        run = self._raw_run(run_id)
        return f"{self.tracking_uri}/#/experiments/{run.info.experiment_id}/runs/{run_id}"

    def ui_model_version_url(self, name: str, version: int) -> str:
        if not self.is_http:
            raise ValueError("UI links need the tracking server")
        return f"{self.tracking_uri}/#/models/{name}/versions/{int(version)}"

    # ------------------------------------------------------------------ reconciliation

    def reconcile(
        self,
        ledger: Ledger,
        *,
        actor: str = "tracking.reconcile",
        operations: Collection[str] | None = None,
    ) -> ReconcileReport:
        """Bring MLflow in line with the control ledger after an outage or a lost response.

        1. replay queued `TrialRecord`s (outbox `tracking.record`) - idempotent;
        2. attach the run id to every job with a trial key and no `external_run_id` (exactly once);
        3. close runs left RUNNING by failed/cancelled jobs (FAILED/KILLED + failure class).
        A succeeded job whose run never got its result is reported `incomplete`, never marked
        FINISHED without evidence. Stops early (report.unavailable) if MLflow is still down.
        """
        rep = ReconcileReport()
        try:
            self._replay_outbox(ledger, actor, rep)
            self._attach_missing(ledger, actor, operations, rep)
            self._close_dangling(ledger, actor, operations, rep)
        except TrackingUnavailable:
            rep.unavailable = True
        return rep

    def _replay_outbox(self, ledger: Ledger, actor: str, rep: ReconcileReport) -> None:
        for item in ledger.outbox_pending(OUTBOX_KIND):
            rec = TrialRecord.model_validate(item["payload"])
            try:
                run = self.record(rec)
                if rec.job_id is not None and attach_run(ledger, rec.job_id, run.run_id, actor=actor):
                    rep.attached[rec.job_id] = run.run_id
            except TrackingConflict as exc:
                ledger.outbox_done(item["id"], "failed")
                ledger.record(
                    "trial",
                    rec.trial_key,
                    "tracking_conflict",
                    actor,
                    outbox=item["entity_id"],
                    reason=str(exc),
                )
                rep.conflicts.append(f"{item['entity_id']}: {exc}")
                continue
            ledger.outbox_done(item["id"])
            rep.replayed.append(str(item["entity_id"]))

    def _attach_missing(
        self, ledger: Ledger, actor: str, operations: Collection[str] | None, rep: ReconcileReport
    ) -> None:
        for job in ledger.jobs():
            if job.trial_key is None or job.external_run_id is not None:
                continue
            if operations is not None and job.operation not in operations:
                continue
            runs = self._find(TAG_TRIAL, job.trial_key)
            if not runs:
                rep.missing.append(job.job_id)
                continue
            if len(runs) > 1:
                with self._lock("run", job.trial_key):
                    run = self._converge_runs(self._find(TAG_TRIAL, job.trial_key))
            else:
                run = runs[0]
            try:
                if attach_run(ledger, job.job_id, run.info.run_id, actor=actor):
                    rep.attached[job.job_id] = run.info.run_id
            except TrackingConflict as exc:
                rep.conflicts.append(f"{job.job_id}: {exc}")

    def _close_dangling(
        self, ledger: Ledger, actor: str, operations: Collection[str] | None, rep: ReconcileReport
    ) -> None:
        jobs = {
            j.external_run_id: j
            for j in ledger.jobs(JOB_TO_RUN_STATUS)
            if j.external_run_id and (operations is None or j.operation in operations)
        }
        if not jobs:
            return
        for run in self._search_runs("attributes.status = 'RUNNING'"):
            job = jobs.get(run.info.run_id)
            if job is None or TAG_TRIAL not in run.data.tags:
                continue
            status = JOB_TO_RUN_STATUS[job.state]
            if status == "FINISHED":
                rep.incomplete.append(job.job_id)
                continue
            with _mlflow_errors(f"close run {run.info.run_id}"):
                self.client.set_tag(run.info.run_id, TAG_FAILURE, job.failure_class or "lost")
                self.client.set_terminated(run.info.run_id, status)
            rep.terminated[run.info.run_id] = status
            ledger.record("job", job.job_id, "tracking_closed", actor, run_id=run.info.run_id, status=status)


# ---------------------------------------------------------------------- ledger helpers


def attach_run(ledger: Ledger, job_id: str, run_id: str, *, actor: str) -> bool:
    """Record the MLflow run id on the job once (CAS). True if this call recorded it."""
    for _ in range(10):
        job = ledger.get_job(job_id)
        if job.external_run_id == run_id:
            return False
        if job.external_run_id is not None:
            raise TrackingConflict(f"{job_id} is already attached to run {job.external_run_id}, not {run_id}")
        try:
            ledger.update_fields(job_id, expected_version=job.version, actor=actor, external_run_id=run_id)
            return True
        except StaleVersion:
            continue
    raise StaleVersion(f"{job_id}: could not attach run {run_id} under contention")


def queue_record(ledger: Ledger, rec: TrialRecord, *, actor: str) -> str:
    """Keep a record that could not be sent in the ledger outbox (same record twice: one entry)."""
    payload = rec.model_dump(mode="json")
    entity = f"{rec.trial_key}@{digest_json(payload).removeprefix('sha256:')[:16]}"
    with write_tx(ledger.conn):
        exists = ledger.conn.execute(
            "SELECT 1 FROM outbox WHERE kind=? AND entity_id=?", (OUTBOX_KIND, entity)
        ).fetchone()
        if exists is None:
            ledger.outbox_put(OUTBOX_KIND, entity, payload)
    if exists is None:
        ledger.record(
            "trial",
            rec.trial_key,
            "tracking_queued",
            actor,
            outbox=entity,
            status=rec.status,
            job_id=rec.job_id,
        )
    return entity


def record_or_queue(store: MlflowTracking, ledger: Ledger, rec: TrialRecord, *, actor: str) -> RunInfo | None:
    """Send a record now; if MLflow is unavailable, queue it for `reconcile` and return None.
    The job's facts stay in the ledger either way (MLflow is a projection, not the source of truth)."""
    try:
        run = store.record(rec)
    except TrackingUnavailable:
        queue_record(ledger, rec, actor=actor)
        return None
    if rec.job_id is not None:
        attach_run(ledger, rec.job_id, run.run_id, actor=actor)
    return run
