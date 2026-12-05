"""The composition root: the one place that builds adapters (design 19 §2, ADR-0079, P04).

Nothing else in the product imports `mlops_factory.adapters`; a caller asks this module for a port and gets
the adapter typed as the port. Today every port is built from the project's `FactoryPaths` with the local
adapters, at today's locations:

| port | adapter | over |
|---|---|---|
| ObjectStore | `LocalObjectStore` | `objects.py`, `FactoryPaths.objects` (`.factory/objects/sha256`) |
| ObjectStore (`kind: s3`) | `S3ObjectStore` | an S3-compatible bucket, by the operator's settings (V07) |
| DataSource | `LocalDataSource` | `data.fetch.fetch_asset`, `assets/assets.yaml` and its lock |
| SecretProvider | `LocalSecretProvider` | `FactoryPaths.operator / "secrets"` |
| ComputeRunner | `LocalComputeRunner` | `control/executor.py`, the ledger, `operations.registry` (P06) |
| ComputeRunner (`kind: remote`) | `RemoteComputeRunner` | a remote HTTP JSON service, by the settings (V12) |
| ComputeRunner (`kind: container`) | `ContainerComputeRunner` | this Mac's Docker, a pinned image (V09) |
| ExperimentTracker | `LocalExperimentTracker` | `tracking/mlflow_adapter.py`, `FactoryPaths.mlflow` (P07) |
| ModelRegistry | `LocalModelRegistry` | the MLflow registry of `tracking/mlflow_adapter.py` (P07) |
| Orchestrator | `LocalOrchestrator` | the case pipeline workflow on the project's Temporal dev server (P08) |
| ServingTarget | `LocalServingTarget` | `release/slots.py` (ports 8101, 8102), `runtime/router.py` (P08) |

The tracker and the registry reach MLflow as today's callers do: the factory MLflow server when it is running,
else its SQLite file `.factory/mlflow/mlflow.db` (`server=True`, the default; the case pipelines'
`open_tracking`), the SQLite file only (`server=False`; quick modeling), or an explicit loopback server
(`tracking_uri`). The store is opened at the first call, so building them imports no MLflow.

The orchestrator finds the supervised Temporal dev server (`factory temporal start`) at each call, and the
serving target makes today's `ProcessLauncher` at its first call: building them imports no Temporal module and
no router, and starts nothing.

Vendor adapters (M16) are chosen here too, by configuration. The ObjectStore may be an S3-compatible bucket
(`adapters.s3.object_store.S3ObjectStore`, V07) when the operator's settings file
`.factory/operator/object_store.yaml` (or an explicit `settings` document) says `kind: s3`; without it, or
with `kind: local`, it is today's `LocalObjectStore` (no change). The file is in the operator area because
it decides where the factory's objects (and so its models and data) are copied: a person writes it, the
agent's file tools are refused under `.factory/`, and it holds secret *names* only (the values come from the
SecretProvider at each operation, purpose `object_store`). The S3 module is imported only when it is chosen.

The ComputeRunner may be a remote HTTP JSON service (`adapters.remote.compute.RemoteComputeRunner`, V12) when
the operator's settings file `.factory/operator/compute_runner.yaml` (or an explicit `settings` document) says
`kind: remote`; without it, or with `kind: local`, it is today's `LocalComputeRunner` (no change). The remote
is an executor only: the ledger, the budget, the kill switch and the permits stay local, and only the
operations the settings list run there. Its bearer token is read by secret name (purpose `remote_compute`).
The remote module is imported only when it is chosen.
"""

from __future__ import annotations

import errno
import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import yaml
from pydantic import ValidationError

from mlops_factory.adapters.local import (
    LocalComputeRunner,
    LocalDataSource,
    LocalExperimentTracker,
    LocalModelRegistry,
    LocalObjectStore,
    LocalOrchestrator,
    LocalSecretProvider,
    LocalServingTarget,
    MlflowStore,
)
from mlops_factory.adapters.local.secrets import SECRETS_DIR
from mlops_factory.control.operations import registry
from mlops_factory.paths import FactoryPaths
from mlops_factory.ports.compute import ComputeRunner
from mlops_factory.ports.data_source import DataSource
from mlops_factory.ports.object_store import ObjectStore
from mlops_factory.ports.orchestrator import Orchestrator
from mlops_factory.ports.registry import ModelRegistry
from mlops_factory.ports.secrets import SecretProvider
from mlops_factory.ports.serving import ServingTarget
from mlops_factory.ports.tracking import ExperimentTracker

if TYPE_CHECKING:
    from mlops_factory.adapters.remote.transport import Transport as RemoteTransport
    from mlops_factory.adapters.s3.object_store import Transport

OBJECT_STORE_SETTINGS = "object_store.yaml"  # below FactoryPaths.operator
OBJECT_STORE_SCHEMA = "factory.object-store/v1"
COMPUTE_RUNNER_SETTINGS = "compute_runner.yaml"  # below FactoryPaths.operator
COMPUTE_RUNNER_SCHEMA = "factory.compute-runner/v1"
_MAX_SETTINGS_BYTES = 64 * 1024


def _object_store_settings(paths: FactoryPaths) -> Mapping[str, Any] | None:
    """The operator's object store settings (it chooses where objects are copied), or None."""
    return _operator_settings(paths, OBJECT_STORE_SETTINGS, "object store")


def _compute_runner_settings(paths: FactoryPaths) -> Mapping[str, Any] | None:
    """The operator's compute runner settings (it chooses where jobs run), or None."""
    return _operator_settings(paths, COMPUTE_RUNNER_SETTINGS, "compute runner")


def _operator_settings(paths: FactoryPaths, name: str, what: str) -> Mapping[str, Any] | None:
    """An operator's settings document, or None when there is none. The file must be a regular file, the
    user's own, and not writable by group or others."""
    path = paths.operator / name
    refused = (
        f"{path}: the {what} settings must be a regular file of the user's own (not a link), not "
        "writable by group or others"
    )
    try:  # opened without following a link, and checked on the opened file (no swap between check and read)
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno == errno.ELOOP:  # a symbolic link
            raise ValueError(refused) from None
        raise
    with os.fdopen(fd, "rb") as handle:
        st = os.fstat(handle.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o022:
            raise ValueError(refused)
        raw = handle.read(_MAX_SETTINGS_BYTES + 1)
    if len(raw) > _MAX_SETTINGS_BYTES:
        raise ValueError(f"{path}: the {what} settings are larger than {_MAX_SETTINGS_BYTES} bytes")
    doc: object = None
    parsed = True
    try:
        doc = yaml.safe_load(raw)
    except yaml.YAMLError:  # its message may quote the file: not chained, not kept as the context
        parsed = False
    del raw
    if not parsed:
        raise ValueError(f"{path}: the {what} settings are not YAML")
    if not isinstance(doc, Mapping):
        raise ValueError(f"{path}: the {what} settings are not a mapping")
    return doc


def _settings_problem(exc: ValidationError) -> str:
    """The fields that failed and why, without the values given (a value pasted by mistake may be a
    secret). A `value_error` is the settings' own rule (S3, remote compute), whose message names the field,
    never the value."""
    out = []
    for e in exc.errors():
        where = ".".join(str(p) for p in e["loc"])
        what = str(e["msg"]).removeprefix("Value error, ") if e["type"] == "value_error" else e["type"]
        out.append(f"{where}: {what}" if where else what)
    return "; ".join(out)


def _container_runner(paths: FactoryPaths, doc: Mapping[str, Any]) -> ComputeRunner:
    """`kind: container` (V09): the listed registered operations run in containers of the pinned image on this
    Mac's Docker (linux/arm64); the ledger, the budget and the kill switch stay local, as for `local`."""
    from mlops_factory.adapters.container.compute import ContainerComputeRunner, ContainerSettings

    problem: str | None = None
    container: ContainerSettings | None = None
    try:
        container = ContainerSettings.model_validate(dict(doc))
    except ValidationError as exc:
        problem = _settings_problem(exc)
    # raised outside the handler: the validation error (which quotes the input) is neither chained nor kept
    if problem is not None or container is None:
        raise ValueError(f"compute runner settings: {problem}")
    operations = registry()
    unknown = [name for name in container.operations if name not in operations]
    if unknown:
        raise ValueError(
            f"compute runner settings: operations: {len(unknown)} name(s) are not registered operations"
        )
    return ContainerComputeRunner.from_settings(
        paths, container, {n: operations[n] for n in container.operations}
    )


def object_store(
    paths: FactoryPaths,
    settings: Mapping[str, Any] | None = None,
    *,
    transport: Transport | None = None,
) -> ObjectStore:
    """The project's object store: `settings` (the document), else the operator's
    `.factory/operator/object_store.yaml`, else today's `.factory/objects/sha256` (`LocalObjectStore`).

    `kind: local` is today's store. `kind: s3` is an `S3ObjectStore` whose credentials are read through
    `secret_provider(paths)` at each operation; `transport` replaces the real HTTP transport (tests pass an
    in-memory one; the product passes none)."""
    doc = settings if settings is not None else _object_store_settings(paths)
    if doc is None:
        return LocalObjectStore(paths.objects)
    kind = doc.get("kind")
    if doc.get("schema_version") != OBJECT_STORE_SCHEMA:
        raise ValueError(f"object store settings: schema_version must be {OBJECT_STORE_SCHEMA}")
    if kind == "local":
        if set(doc) - {"schema_version", "kind"}:
            raise ValueError("object store settings: kind local takes no other field")
        return LocalObjectStore(paths.objects)
    if kind != "s3":
        raise ValueError("object store settings: kind must be local or s3")
    from mlops_factory.adapters.s3.object_store import S3ObjectStore, S3Settings, secret_credentials

    problem = None
    s3: S3Settings | None = None
    try:
        s3 = S3Settings.model_validate(dict(doc))
    except ValidationError as exc:
        problem = _settings_problem(exc)
    # raised outside the handler: the validation error (which quotes the input) is neither chained nor kept
    # as the context
    if problem is not None or s3 is None:
        raise ValueError(f"object store settings: {problem}")
    return S3ObjectStore(
        bucket=s3.bucket,
        prefix=s3.prefix,
        region=s3.region,
        endpoint=s3.endpoint,
        addressing=s3.addressing,
        credentials=secret_credentials(
            secret_provider(paths),
            access_key_id=s3.credentials.access_key_id,
            secret_access_key=s3.credentials.secret_access_key,
            session_token=s3.credentials.session_token,
        ),
        transport=transport,
    )


def data_source(paths: FactoryPaths) -> DataSource:
    """The project's registered public assets (`assets/assets.yaml`), fetched as `factory fetch` does."""
    return LocalDataSource(paths.root)


def secret_provider(paths: FactoryPaths) -> SecretProvider:
    """The operator's secrets for adapters (`.factory/operator/secrets`). Only adapters use it."""
    return LocalSecretProvider(paths.operator / SECRETS_DIR)


def compute_runner(
    paths: FactoryPaths,
    settings: Mapping[str, Any] | None = None,
    *,
    transport: RemoteTransport | None = None,
) -> ComputeRunner:
    """The project's runner of ledger jobs: `settings` (the document), else the operator's
    `.factory/operator/compute_runner.yaml`, else today's local runner.

    `kind: local` is today's `Executor` (process group, limits, token, ledger transitions), the ledger's kill
    switch, and the registered production operations. `kind: remote` is a `RemoteComputeRunner` that sends the
    listed registered operations to a remote HTTP JSON service; the ledger, the budget, the kill switch and
    the permits stay local, and its bearer token is read through `secret_provider(paths)` at each operation.
    `kind: container` (V09) runs the listed registered operations in containers of the pinned image on this
    Mac's Docker, with the ledger, the budget and the kill switch local.
    `transport` replaces the real HTTP transport (tests pass an in-memory one; the product passes none)."""
    doc = settings if settings is not None else _compute_runner_settings(paths)
    if doc is None:
        return LocalComputeRunner(paths, registry())
    kind = doc.get("kind")
    if doc.get("schema_version") != COMPUTE_RUNNER_SCHEMA:
        raise ValueError(f"compute runner settings: schema_version must be {COMPUTE_RUNNER_SCHEMA}")
    if kind == "local":
        if set(doc) - {"schema_version", "kind"}:
            raise ValueError("compute runner settings: kind local takes no other field")
        return LocalComputeRunner(paths, registry())
    if kind == "container":
        return _container_runner(paths, doc)
    if kind != "remote":
        raise ValueError("compute runner settings: kind must be local, container or remote")
    from mlops_factory.adapters.remote.compute import RemoteComputeRunner, RemoteSettings, secret_token

    problem = None
    remote: RemoteSettings | None = None
    try:
        remote = RemoteSettings.model_validate(dict(doc))
    except ValidationError as exc:
        problem = _settings_problem(exc)
    # raised outside the handler: the validation error (which quotes the input) is neither chained nor kept
    # as the context
    if problem is not None or remote is None:
        raise ValueError(f"compute runner settings: {problem}")
    operations = registry()
    unknown = [name for name in remote.operations if name not in operations]
    if unknown:
        raise ValueError(
            f"compute runner settings: operations: {len(unknown)} name(s) are not registered operations"
        )
    return RemoteComputeRunner.from_settings(
        paths,
        remote,
        {name: operations[name] for name in remote.operations},
        secret_token(secret_provider(paths), remote.credentials.token),
        transport=transport,
    )


def mlflow_store(paths: FactoryPaths, *, server: bool = True, tracking_uri: str | None = None) -> MlflowStore:
    """Where the project's MLflow store is: `tracking_uri` (a loopback server) if given, else the factory
    server when `server` and it is running, else the SQLite file under `.factory/mlflow`."""
    return MlflowStore(
        mlflow_dir=paths.mlflow,
        lock_dir=paths.locks / "tracking",
        tracking_uri=tracking_uri,
        use_running_server=server,
    )


def experiment_tracker(
    paths: FactoryPaths, *, server: bool = True, tracking_uri: str | None = None
) -> ExperimentTracker:
    """The project's experiments and runs (today's `MlflowTracking`; see `mlflow_store`)."""
    return LocalExperimentTracker(mlflow_store(paths, server=server, tracking_uri=tracking_uri))


def model_registry(
    paths: FactoryPaths, *, server: bool = True, tracking_uri: str | None = None
) -> ModelRegistry:
    """The project's model versions and aliases (the MLflow registry; see `mlflow_store`)."""
    return LocalModelRegistry(mlflow_store(paths, server=server, tracking_uri=tracking_uri))


def orchestrator(paths: FactoryPaths) -> Orchestrator:
    """The project's pipeline runs: `CasePipelineWorkflow` on the supervised Temporal dev server (plans made
    with `adapters.local.pipeline_plan`, as `start_pipeline` starts them)."""
    return LocalOrchestrator(paths)


def serving_target(paths: FactoryPaths) -> ServingTarget:
    """The project's Blue and Green slots (today's `ProcessLauncher`, ports 8101 and 8102) and route
    documents."""
    return LocalServingTarget(paths)


@dataclass(frozen=True)
class Ports:
    """The ports built for one project."""

    objects: ObjectStore
    data: DataSource
    secrets: SecretProvider
    compute: ComputeRunner
    tracker: ExperimentTracker
    registry: ModelRegistry
    orchestrator: Orchestrator
    serving: ServingTarget


def build(paths: FactoryPaths) -> Ports:
    """Every port of the project, built once."""
    return Ports(
        objects=object_store(paths),
        data=data_source(paths),
        secrets=secret_provider(paths),
        compute=compute_runner(paths),
        tracker=experiment_tracker(paths),
        registry=model_registry(paths),
        orchestrator=orchestrator(paths),
        serving=serving_target(paths),
    )
