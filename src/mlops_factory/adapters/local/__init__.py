"""Local adapters: the ports over today's code on this Mac (design 19 §3, P04).

- `LocalObjectStore` (ObjectStore) wraps `objects.py`: the same digest scheme and the same on-disk layout.
- `LocalDataSource` (DataSource) wraps `data.fetch.fetch_asset`: the same files, lock and manifest.
- `LocalSecretProvider` (SecretProvider) reads the operator's secret files under `.factory/operator/secrets/`.
- `LocalComputeRunner` (ComputeRunner, P06) wraps `control/executor.py` unchanged: the same process groups,
  limits, tokens and ledger transitions.
- `LocalExperimentTracker` (ExperimentTracker, P07) and `LocalModelRegistry` (ModelRegistry, P07) wrap
  `tracking/mlflow_adapter.py` unchanged: the same runs, versions and aliases, found by the same keys.
- `LocalOrchestrator` (Orchestrator, P08) runs a plan as one workflow on the project's Temporal dev server;
  its `PipelineBinding` starts the case pipeline as `orchestration.workflows.start_pipeline` does.
- `LocalServingTarget` (ServingTarget, P08) wraps `release/slots.py` and `runtime/router.py` unchanged: the
  same slot records, workers and route documents as the release controller.

Each runs the wrapped call through `BoundedCalls`, which bounds the caller's wait by `timeout_s`.
"""

from mlops_factory.adapters.local._calls import BoundedCalls
from mlops_factory.adapters.local.compute import LocalComputeRunner
from mlops_factory.adapters.local.data_source import LocalDataSource
from mlops_factory.adapters.local.object_store import LocalObjectStore
from mlops_factory.adapters.local.orchestrator import LocalOrchestrator, PipelineBinding, pipeline_plan
from mlops_factory.adapters.local.secrets import LocalSecretProvider
from mlops_factory.adapters.local.serving import LocalServingTarget
from mlops_factory.adapters.local.tracking import LocalExperimentTracker, LocalModelRegistry, MlflowStore

__all__ = [
    "BoundedCalls",
    "LocalComputeRunner",
    "LocalDataSource",
    "LocalExperimentTracker",
    "LocalModelRegistry",
    "LocalObjectStore",
    "LocalOrchestrator",
    "LocalSecretProvider",
    "LocalServingTarget",
    "MlflowStore",
    "PipelineBinding",
    "pipeline_plan",
]
