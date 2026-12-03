"""ComputeRunner: runs the registered operation of one StateStore job (design 19 §3; today
`control/executor.py`, which is not edited; P06 wraps it).

The work is named by its ledger job: the caller submits a job it has `reserved`, and the job id is the
idempotency key (it is durable in the StateStore, so a re-send after a restart is recognised). As today,
the runner makes the ownership token itself and writes it into the job before it spawns anything; the
caller never chooses a token. Inputs and outputs cross the port as digests; the bytes are in the
ObjectStore (or the job's output directory) and the runner re-verifies what it returns.
"""

from __future__ import annotations

from typing import Literal, Protocol, runtime_checkable

from mlops_factory.contracts.base import Digest, FactoryModel, PosFloat, PosInt
from mlops_factory.contracts.manifests import FailureClass

ComputeState = Literal["reserved", "running", "succeeded", "failed", "cancelled", "lost"]


class ComputeLimits(FactoryModel):
    """The limits the runner enforces on the work (today's `executor.Limits`); a breach ends it `failed`
    (`timeout` or `compute_resource`)."""

    wall_seconds: PosFloat
    rss_bytes: PosInt
    log_bytes: PosInt = 5 * 1024 * 1024
    output_bytes: PosInt = 1024**3
    heartbeat_timeout_s: PosFloat | None = None
    grace_seconds: PosFloat = 5.0


class ComputeRequest(FactoryModel):
    """What to run. `args` and `positional` are the job payload's (today `payload["args"]` and
    `payload["positional"]`, checked by `Operation.argv`); `env_digest` is set only for runs outside the
    local machine (P06: it joins the stage cache key there only)."""

    job_id: str
    operation: str
    args: dict[str, str | int | float] = {}
    positional: tuple[str, ...] = ()
    inputs: dict[str, Digest] = {}
    env_digest: Digest | None = None
    limits: ComputeLimits


class ComputeStatus(FactoryModel):
    job_id: str
    state: ComputeState
    exit_code: int | None = None
    failure_class: FailureClass | None = None


class ComputeOutput(FactoryModel):
    """The verified outputs of succeeded work (member name -> digest; today `out/result.json`)."""

    job_id: str
    outputs: dict[str, Digest]


@runtime_checkable
class ComputeRunner(Protocol):
    """Promises:

    - `timeout`: every operation honours `timeout_s` (`PortTimeout`); `collect` waits at most `timeout_s`
      for the work to end. The work's own wall-time limit is `limits.wall_seconds`.
    - `duplicate`: `submit` starts only a job in `reserved` (as `Executor.start`); for a job that already
      started it returns the job's status and starts nothing - also after the runner was restarted, since
      the state is the ledger's. A request whose operation, args or positional differ from the job's raises
      `IdempotencyConflict`; a job still `planned` raises `IllegalTransition`; the kill switch raises
      `Refused`.
    - `lost_response`: submit again (one launch), or read with `poll`.
    - `cancel`: `cancel` writes the cancel request first and then stops the work (after `grace_s`, by
      force), as `Executor.stop_job`. It returns `cancelled`, or `lost` when the process cannot be proven to
      be the runner's own (it is then not signalled). It is idempotent; ended work is returned unchanged; a
      late exit after the cancel is not adopted and `collect` raises `Cancelled` (or `WorkFailed` for lost).
    - `corrupt`: success requires a result manifest whose digests verify (`verify_result`); a mismatch at
      the end makes the job `failed` (`implementation_bug`), and `collect` re-hashes the outputs and raises
      `CorruptData` if they changed since.

    `collect` raises `WorkFailed` for failed or lost work. `reap` marks `lost` the running work whose owner
    is gone and returns its job ids (today W04's reconciliation). Unknown job ids raise `NotFound`.
    """

    def submit(self, request: ComputeRequest, *, timeout_s: float) -> ComputeStatus: ...

    def poll(self, job_id: str, *, timeout_s: float) -> ComputeStatus: ...

    def cancel(self, job_id: str, *, grace_s: float, timeout_s: float) -> ComputeStatus: ...

    def collect(self, job_id: str, *, timeout_s: float) -> ComputeOutput: ...

    def reap(self, *, timeout_s: float) -> list[str]: ...
