"""Same imports WITHOUT passthrough (measures the sandbox re-import cost; scratch only)."""
from __future__ import annotations

from temporalio import workflow

import mlops_factory.contracts.manifests as _manifests


@workflow.defn
class ImporterNoPass:
    @workflow.run
    async def run(self) -> str:
        return _manifests.__name__
