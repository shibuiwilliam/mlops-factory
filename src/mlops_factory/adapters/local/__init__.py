"""Local adapters: the ports over today's code on this Mac (design 19 §3, P04).

- `LocalObjectStore` (ObjectStore) wraps `objects.py`: the same digest scheme and the same on-disk layout.
- `LocalDataSource` (DataSource) wraps `data.fetch.fetch_asset`: the same files, lock and manifest.
- `LocalSecretProvider` (SecretProvider) reads the operator's secret files under `.factory/operator/secrets/`.
- `LocalComputeRunner` (ComputeRunner, P06) wraps `control/executor.py` unchanged: the same process groups,
  limits, tokens and ledger transitions.

Each runs the wrapped call through `BoundedCalls`, which bounds the caller's wait by `timeout_s`.
"""

from mlops_factory.adapters.local._calls import BoundedCalls
from mlops_factory.adapters.local.compute import LocalComputeRunner
from mlops_factory.adapters.local.data_source import LocalDataSource
from mlops_factory.adapters.local.object_store import LocalObjectStore
from mlops_factory.adapters.local.secrets import LocalSecretProvider

__all__ = [
    "BoundedCalls",
    "LocalComputeRunner",
    "LocalDataSource",
    "LocalObjectStore",
    "LocalSecretProvider",
]
