"""ExperimentTracker: experiments and runs, one run per trial (design 19 §3; today
`tracking/mlflow_adapter.py` on MLflow).

The tracker is a projection of ledger facts; the StateStore stays the source of truth for jobs. One logical
trial is one run, keyed by its trial key. The tracker holds metadata only (no data, no artifacts' bytes).
`TrialUpdate` carries the fields of today's `TrialRecord` (a test keeps the two field sets equal).
"""

from __future__ import annotations

from typing import Annotated, Literal, Protocol, runtime_checkable

from pydantic import Field, JsonValue, StringConstraints

from mlops_factory.contracts.base import Digest, FactoryModel
from mlops_factory.contracts.manifests import FailureClass, Resources
from mlops_factory.ports.common import IdempotencyKey

TrackedStatus = Literal["RUNNING", "FINISHED", "FAILED", "KILLED"]
TERMINAL_TRACKED: frozenset[TrackedStatus] = frozenset({"FINISHED", "FAILED", "KILLED"})
FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]
TRIAL_KEY_TAG = "factory.trial_key"  # the run tag that carries the trial key (as today)
RESERVED_TAG_PREFIXES: tuple[str, ...] = ("factory.", "mlflow.")
RESOURCE_METRICS: tuple[str, ...] = ("resource.wall_seconds", "resource.cpu_seconds", "resource.peak_rss_mib")


class TrackedRun(FactoryModel):
    run_id: str
    experiment: str
    trial_key: IdempotencyKey
    status: TrackedStatus
    tags: dict[str, str] = {}
    params: dict[str, str] = {}
    metrics: dict[str, FiniteFloat] = {}


class DatasetRef(FactoryModel):
    """A reference to a dataset by manifest and digest; never the data itself."""

    name: Annotated[str, StringConstraints(pattern=r"^[a-z0-9][a-z0-9_.\-/]{0,99}$")]
    digest: Digest
    context: Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,31}$")]
    source: str


class TrialUpdate(FactoryModel):
    """What a trial reports. Applied as a difference, so re-sending it is a no-op.

    Rules (today's `TrialRecord` validator; a violation is `Refused`): RUNNING and FINISHED carry no
    `failure_class`, FAILED and KILLED need one (KILLED: `cancelled`); `tags` may not use the prefixes
    `RESERVED_TAG_PREFIXES`; `metrics` may not use the names `RESOURCE_METRICS`; `signature` is an MLflow
    `ModelSignature.to_dict()` (keys `inputs`, `outputs`, `params`). Params are recorded as strings
    (bool as `true`/`false`, float by `repr`)."""

    trial_key: IdempotencyKey
    experiment: str
    status: TrackedStatus = "RUNNING"
    job_id: str | None = None
    case_id: str | None = None
    request_id: str | None = None
    baseline: bool = False
    params: dict[str, str | int | float | bool] = {}
    metrics: dict[str, FiniteFloat] = {}
    datasets: list[DatasetRef] = []
    resources: Resources | None = None
    failure_class: FailureClass | None = None
    signature: dict[str, JsonValue] | None = None
    tags: dict[str, str] = {}


@runtime_checkable
class ExperimentTracker(Protocol):
    """Promises:

    - `timeout`: every operation honours `timeout_s` (`PortTimeout`).
    - `duplicate`: `ensure_experiment` and `ensure_run` search before they create (the run under a lock per
      trial key): the same name or trial key returns the existing experiment or run, also after a restart
      (the trial key is a tag in the tracker). `record` applies an update as a difference; re-sending it
      writes nothing. A recorded param is immutable: another value raises `Conflict`.
    - `lost_response`: re-send (`ensure_run` and `record` are idempotent), or read with `find_runs` by
      `TRIAL_KEY_TAG`.
    - `cancel`: not applicable; no operation starts long-running work. A cancelled job's run is recorded
      as `KILLED` through `record`.
    - `corrupt`: not applicable; the tracker holds no bytes. Datasets and models are referred to by digest
      and their bytes are checked by the ObjectStore.

    A run that ended (`TERMINAL_TRACKED`) is frozen, as today's `_apply`: a `RUNNING` update for it is a
    stale progress snapshot and returns the run unchanged (no error); another terminal status, or the same
    status with other content, raises `Conflict`. `ensure_run` (and `record`) for a trial key whose run is
    in another experiment raises `Conflict`, and so does a deleted experiment of that name. An invalid name
    or key raises `Refused`; an unknown run id `NotFound`. (`TrackingConflict` -> `Conflict`,
    `TrackingNotFound` -> `NotFound`, `TrackingUnavailable` -> `PortUnavailable`, `ValueError` and a
    `TrialRecord` validation error -> `Refused`.)
    """

    def ensure_experiment(self, name: str, *, timeout_s: float) -> str:
        """The id of the experiment called `name`, created if missing."""
        ...

    def ensure_run(
        self, trial_key: IdempotencyKey, experiment: str, *, tags: dict[str, str], timeout_s: float
    ) -> TrackedRun: ...

    def record(self, update: TrialUpdate, *, timeout_s: float) -> TrackedRun: ...

    def get_run(self, run_id: str, *, timeout_s: float) -> TrackedRun: ...

    def find_runs(self, tag: str, value: str, *, timeout_s: float) -> list[TrackedRun]:
        """Active runs whose tag `tag` is `value`, oldest first; the trial key is `TRIAL_KEY_TAG`."""
        ...
