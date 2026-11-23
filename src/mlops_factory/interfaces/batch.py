"""Batch inference interface shared by S03 (implementation), S04 (supervisor/demo) and O02 (drift).

Fixed by the orchestrator before S03, S04 and O02 were developed in parallel (ADR-0014). Batch
inference uses the same verified Predictor as online serving (`serving.loader.load_predictor`):
nothing is re-fitted, and the output of one record equals the online output for the same record.

Input: a Parquet table with a unique string `row_id` and the case's input columns.
Output (published only when the job completed): a Parquet table with `row_id` and the predictor's
output fields, plus a JSON manifest that names the candidate, release, input digest, output digest,
row counts and the failed-rows manifest. A failed job publishes nothing as complete.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from mlops_factory.paths import FactoryPaths

BatchState = Literal["completed", "failed", "tolerance_exceeded", "cancelled"]

# "module:function" with signature run_batch(paths: FactoryPaths, request: BatchRequest) -> BatchResult.
BATCH_RUNNER = "mlops_factory.batch.run:run_batch"


@dataclass(frozen=True)
class BatchRequest:
    case: str
    candidate: str  # frozen candidate digest "sha256:..." (never an alias)
    input_path: Path  # Parquet with `row_id` + input columns
    release_id: str | None = None  # the release the job is attributed to (S05); None = candidate only
    chunk_rows: int = 1000


@dataclass(frozen=True)
class BatchResult:
    job_key: str  # deterministic from (input digest, candidate, config): a rerun resumes the same job
    state: BatchState
    rows: int
    failed_rows: int
    output_manifest: Path | None  # set only when state == "completed"
    failed_manifest: Path | None  # rows that could not be scored, with error codes (no raw values)
    resumed: bool = False  # True when the call continued a job left unfinished by a crash


def resolve_runner() -> Callable[[FactoryPaths, BatchRequest], BatchResult]:
    module, _, fn = BATCH_RUNNER.partition(":")
    runner: Callable[[FactoryPaths, BatchRequest], BatchResult] = getattr(importlib.import_module(module), fn)
    return runner
