"""Profile limits of the batch workflow (J05, docs/design/02-mac-runtime.md, 15, 16).

Stdlib and `profiles` only, so the workflow module (which runs inside the Temporal sandbox) can import it.

What is limited, and by what
- `max_chunk_rows`: rows per checkpointed chunk, per profile. A chunk is the unit that is read, scored and
  written in one piece, so it bounds the working set and the time an interrupted chunk is lost.
- `parallel_chunks`: chunks scored at the same time. It is the profile's `max_concurrent_training`
  (1 for every profile): the batch workflow scores one chunk at a time, on the one activity slot of the
  worker, which a training stage uses too, so a batch chunk and a training never run together. The compute
  lease (`runtime.exclusive`, training and load tests are mutually exclusive) is taken around every chunk
  as well: a live `training` or load-test holder defers the chunk (`max_deferrals`, `defer_seconds`).

These numbers are DESIGN CAPS, not measurements: the row caps keep a chunk small against the profile's RSS
target (docs/design/02-mac-runtime.md) and nobody measured the memory of a chunk of any case. A measured
value belongs in a new ADR. `factory batch run` (the existing CLI) is not limited by them: its own cap
(`job.MAX_CHUNK_ROWS`) and its behaviour are unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

from mlops_factory.profiles import PROFILES, get_profile

# design caps (see the module docstring): rows per chunk
MAX_CHUNK_ROWS_BY_PROFILE: dict[str, int] = {"lite": 5_000, "standard": 20_000, "extended": 50_000}
# A workflow history is bounded by Temporal at 51,200 events. One chunk costs about 12.5 events (measured:
# the chunk activity, the kill-switch read and the workflow tasks between them), a deferral about as much, so
# MAX_CHUNKS chunks plus MAX_DEFERRALS deferrals stay far below the limit WITHOUT continue-as-new.
MAX_CHUNKS = 1_000
HISTORY_EVENT_LIMIT = 51_200
EVENTS_PER_CHUNK_BUDGET = 14  # an upper bound over the measured ~12.5; the integration test re-measures it
DEFER_SECONDS = 30
MAX_DEFERRALS = 120  # 30 s x 120 = one hour of waiting for a training or a load test to end
MAX_HEARTBEAT_SECONDS = 600
MIN_HEARTBEAT_SECONDS = 2
DEFAULT_HEARTBEAT_SECONDS = 60


class BatchLimitError(ValueError):
    """A request is above a profile limit (nothing was started)."""

    code = "chunks_too_big"


@dataclass(frozen=True)
class BatchLimits:
    profile: str
    max_chunk_rows: int
    parallel_chunks: int
    max_chunk_minutes: int  # wall time of one chunk activity (the profile's trial limit)
    max_chunks: int = MAX_CHUNKS  # chunks per job: bounds the workflow history
    max_deferrals: int = MAX_DEFERRALS
    defer_seconds: int = DEFER_SECONDS

    def check_chunk_rows(self, chunk_rows: int) -> None:
        if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows < 1:
            raise BatchLimitError("chunk_rows must be a positive integer")
        if chunk_rows > self.max_chunk_rows:
            raise BatchLimitError(
                f"chunk_rows {chunk_rows} is above the {self.profile} profile limit of {self.max_chunk_rows}"
            )

    def check_chunk_count(self, n_chunks: int) -> None:
        """At most `max_chunks` chunks: a smaller chunk size for a larger input is refused, never clamped."""
        if n_chunks > self.max_chunks:
            raise BatchLimitError(
                f"{n_chunks} chunks is above the limit of {self.max_chunks} per job (a larger chunk size "
                f"keeps the workflow history bounded)"
            )


def history_events_bound(n_chunks: int, deferrals: int = MAX_DEFERRALS) -> int:
    """An upper bound of the events of one run of `n_chunks` chunks (with up to `deferrals` waits)."""
    return (n_chunks + deferrals) * EVENTS_PER_CHUNK_BUDGET + 50


def limits_for(profile_name: str) -> BatchLimits:
    """The limits of a profile. An unknown profile name raises (never a default)."""
    if profile_name not in PROFILES:
        raise BatchLimitError(f"unknown profile {profile_name!r}")
    profile = get_profile(profile_name)
    return BatchLimits(
        profile=profile.name,
        max_chunk_rows=MAX_CHUNK_ROWS_BY_PROFILE[profile.name],
        parallel_chunks=min(1, profile.max_concurrent_training),
        max_chunk_minutes=profile.max_trial_minutes,
    )
