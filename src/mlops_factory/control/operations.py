"""The production operation registry (W02). Operations are added by the tasks
that implement them (P01 pipeline stages, U01+ training); nothing else can be
started by the executor."""

from __future__ import annotations

from mlops_factory.control.executor import Operation


def registry() -> dict[str, Operation]:
    return {
        # P01: run one case pipeline through DVC inside the exclusive workspace
        "pipeline.repro": Operation(
            "mlops_factory.pipelines.repro_job",
            frozenset({"case", "profile"}),
            needs_heartbeat=False,
            result_manifest=True,
        ),
    }
