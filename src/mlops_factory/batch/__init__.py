"""Batch inference with chunk checkpoints and atomic publishing (S03, docs/dev/adr/0028-batch-inference.md).

`batch.run.run_batch(paths, BatchRequest) -> BatchResult` implements the shared interface
`interfaces/batch.py`; `batch.job` holds the job key, the input checks and the ledger of jobs and
chunks; `batch.cli` is `factory batch run | status | cancel | submit`.

J05 (batch inference as a Temporal workflow, docs/design/16 section 4): `batch.steps` cuts the same runner
into calls that each do one thing (`open`, `next_chunk`, `finish`, `release`); `batch.workflow` is the
workflow and its payloads (imported inside the Temporal sandbox); `batch.limits` holds the profile limits;
the activities, the request builder and the worker registration are in `orchestration/batch.py`.
"""
