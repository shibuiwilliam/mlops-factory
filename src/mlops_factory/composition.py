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

Vendor adapters (M16) are chosen here too, by configuration; none exists yet.
"""

from __future__ import annotations

from dataclasses import dataclass

from mlops_factory.adapters.local import (
    LocalComputeRunner,
    LocalDataSource,
    LocalObjectStore,
    LocalSecretProvider,
)
from mlops_factory.adapters.local.secrets import SECRETS_DIR
from mlops_factory.control.operations import registry
from mlops_factory.paths import FactoryPaths
from mlops_factory.ports.compute import ComputeRunner
from mlops_factory.ports.data_source import DataSource
from mlops_factory.ports.object_store import ObjectStore
from mlops_factory.ports.secrets import SecretProvider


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


@dataclass(frozen=True)
class Ports:
    """The ports built for one project."""

    objects: ObjectStore
    data: DataSource
    secrets: SecretProvider
    compute: ComputeRunner


def build(paths: FactoryPaths) -> Ports:
    """Every port of the project, built once."""
    return Ports(
        objects=object_store(paths),
        data=data_source(paths),
        secrets=secret_provider(paths),
        compute=compute_runner(paths),
    )
