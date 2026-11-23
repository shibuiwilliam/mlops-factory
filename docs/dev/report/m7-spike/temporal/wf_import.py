"""Workflow module that imports factory modules under imports_passed_through (scratch only)."""
from __future__ import annotations

from temporalio import workflow

with workflow.unsafe.imports_passed_through():
    import mlops_factory.contracts.manifests as _manifests
    import mlops_factory.pipelines.stage as _stage


@workflow.defn
class Importer:
    @workflow.run
    async def run(self) -> str:
        return f"{_manifests.__name__}|{_stage.__name__}"
