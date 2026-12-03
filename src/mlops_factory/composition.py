"""The composition root: the one place that builds adapters (design 19 §2, ADR-0079, P04).

Nothing else in the product imports `mlops_factory.adapters`; a caller asks this module for a port and gets
the adapter typed as the port. Today every port is built from the project's `FactoryPaths` with the local
adapters, at today's locations:

| port | adapter | over |
|---|---|---|
| ObjectStore | `LocalObjectStore` | `objects.py`, `FactoryPaths.objects` (`.factory/objects/sha256`) |
| DataSource | `LocalDataSource` | `data.fetch.fetch_asset`, `assets/assets.yaml` and its lock |
| SecretProvider | `LocalSecretProvider` | `FactoryPaths.operator / "secrets"` |
| ComputeRunner | `LocalComputeRunner` | `control/executor.py`, the ledger, `operations.registry` (P06) |
| ExperimentTracker | `LocalExperimentTracker` | `tracking/mlflow_adapter.py`, `FactoryPaths.mlflow` (P07) |
| ModelRegistry | `LocalModelRegistry` | the MLflow registry of `tracking/mlflow_adapter.py` (P07) |

The tracker and the registry reach MLflow as today's callers do: the factory MLflow server when it is running,
else its SQLite file `.factory/mlflow/mlflow.db` (`server=True`, the default; the case pipelines'
`open_tracking`), the SQLite file only (`server=False`; quick modeling), or an explicit loopback server
(`tracking_uri`). The store is opened at the first call, so building them imports no MLflow.

Vendor adapters (M16) are chosen here too, by configuration; none exists yet.
"""

from __future__ import annotations

from dataclasses import dataclass

from mlops_factory.adapters.local import (
    LocalComputeRunner,
    LocalDataSource,
    LocalExperimentTracker,
    LocalModelRegistry,
    LocalObjectStore,
    LocalSecretProvider,
    MlflowStore,
)
from mlops_factory.adapters.local.secrets import SECRETS_DIR
from mlops_factory.control.operations import registry
from mlops_factory.paths import FactoryPaths
from mlops_factory.ports.compute import ComputeRunner
from mlops_factory.ports.data_source import DataSource
from mlops_factory.ports.object_store import ObjectStore
from mlops_factory.ports.registry import ModelRegistry
from mlops_factory.ports.secrets import SecretProvider
from mlops_factory.ports.tracking import ExperimentTracker


def object_store(paths: FactoryPaths) -> ObjectStore:
    """The project's object store (today's `.factory/objects/sha256`)."""
    return LocalObjectStore(paths.objects)


def data_source(paths: FactoryPaths) -> DataSource:
    """The project's registered public assets (`assets/assets.yaml`), fetched as `factory fetch` does."""
    return LocalDataSource(paths.root)


def secret_provider(paths: FactoryPaths) -> SecretProvider:
    """The operator's secrets for adapters (`.factory/operator/secrets`). Only adapters use it."""
    return LocalSecretProvider(paths.operator / SECRETS_DIR)


def compute_runner(paths: FactoryPaths) -> ComputeRunner:
    """The project's local runner of ledger jobs: today's `Executor` (process group, limits, token, ledger
    transitions), the ledger's kill switch, and the registered production operations."""
    return LocalComputeRunner(paths, registry())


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


@dataclass(frozen=True)
class Ports:
    """The ports built for one project."""

    objects: ObjectStore
    data: DataSource
    secrets: SecretProvider
    compute: ComputeRunner
    tracker: ExperimentTracker
    registry: ModelRegistry


def build(paths: FactoryPaths) -> Ports:
    """Every port of the project, built once."""
    return Ports(
        objects=object_store(paths),
        data=data_source(paths),
        secrets=secret_provider(paths),
        compute=compute_runner(paths),
        tracker=experiment_tracker(paths),
        registry=model_registry(paths),
    )
