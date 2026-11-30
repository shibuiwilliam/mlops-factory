"""Response models of the Activity time series and of the two Overview counts (Y37, ADR-0077, design 17
section 8.7).

One row per recorded run: its time, its kind, its state (closed words), its case when the record names one,
and the id of the detail screen it links to. **No model has a field for an argument, a path, a value, a
reason, a digest of an input or an event detail.**
"""

from __future__ import annotations

import datetime as dt
from typing import Annotated, Literal

from pydantic import Field

from mlops_factory.contracts.base import CASES

from ..schemas import ConsoleResponse
from .models import CaseName, Header, Measure, Paged, SourceId

ActivityKind = Literal[
    "quick", "pipeline", "tuning", "experiment_loop", "batch", "async_job", "case_run", "acceptance"
]
# where the rows come from (`experiment_loops` gives the two kinds `tuning` and `experiment_loop`)
ActivityOrigin = Literal[
    "quick", "pipeline", "experiment_loops", "batch", "async_job", "case_run", "acceptance"
]
# the writers' own state words; `unknown`: the records cannot say; `unreadable`: the row cannot be read
ActivityState = Literal[
    "planned",
    "reserved",
    "queued",
    "admitted",
    "running",
    "observing",
    "proposing",
    "checking",
    "comparing",
    "waiting_human",
    "unfinished",
    "succeeded",
    "completed",
    "frozen",
    "kept",
    "failed",
    "tolerance_exceeded",
    "refused",
    "stopped",
    "halted",
    "cancelled",
    "lost",
    "expired",
    "deleted",
    "unknown",
    "unreadable",
]
ActivityIntegrity = Literal["ok", "unreadable"]
ActivityLink = Literal["quick", "workflow", "loop", "job", "evaluation"]
ActivityStore = Literal["present", "missing", "refused", "unreadable"]
ActivityProblem = Literal[
    "symlink_in_path",
    "not_a_directory",
    "not_a_file",
    "linked_file",
    "unreadable",
    "not_a_database",
    "missing_column",
    "missing_table",
    "locked",
    "needs_recovery",
    "changed_during_read",
]
_UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
_CASES = "|".join(CASES)
ActivityRef = Annotated[
    str,
    Field(
        pattern=(
            rf"^(?:[0-9]{{8}}-{_UUID}"
            rf"|pipeline-(?:{_CASES})-[0-9]{{10}}-[0-9]{{10}}-[0-9]{{9}}"
            r"|exploop-[a-z0-9]+(?:-[a-z0-9]+){0,7}-[0-9]{1,4}"
            r"|job-[0-9a-f]{16}|ij-[0-9]{10}-[0-9]{10}-[0-9]{9}|bj-[0-9a-f]{16}"
            r"|eval-[0-9a-f]{16}|sha256:[0-9a-f]{64}"
            r"|text-sha256:[0-9a-f]{16})$"
        ),
        max_length=100,
    ),
]


class ActivityItem(ConsoleResponse):
    """One run. `time` is when the run was created, started or admitted (see `kind`); null when no usable time
    can be read (`time_state`), never an invented one. `link` names the kind of the detail screen that `ref`
    opens; null when there is none (`ref` is then shown as text). `integrity` `unreadable`: the record cannot
    be read as a whole."""

    kind: ActivityKind
    run_state: ActivityState
    integrity: ActivityIntegrity = "ok"
    time: dt.datetime | None = None
    time_state: Literal["usable", "not_usable"]
    case: CaseName | None = None
    ref: ActivityRef
    link: ActivityLink | None = None
    # false: whether this experiment loop searches parameters cannot be read, so it may be a tuning run
    search_established: bool = True
    source_ids: Annotated[list[SourceId], Field(min_length=1, max_length=4)]


class ActivityStoreItem(ConsoleResponse):
    """What was read of one source. `run_count` is the exact number of runs the source records (not measured
    when it cannot be read, or when its runs cannot be counted). `listed_count` are in the time series;
    `cut_count` are recorded and not listed because only the newest are read (`bound`); `unreadable_count`
    are listed rows that cannot be read. The three are null when the source was not read; `cut_count` is also
    null when the runs cannot be counted."""

    origin: ActivityOrigin
    store: ActivityStore
    problem: ActivityProblem | None = None
    bound: int
    run_count: Measure
    listed_count: int | None = None
    cut_count: int | None = None
    unreadable_count: int | None = None


class ActivityKindCount(ConsoleResponse):
    """The number of recorded runs of one kind; not measured when its source was not read completely enough to
    say (a part not listed, or loops whose kind cannot be told)."""

    kind: ActivityKind
    run_count: Measure


class ActivityResponse(Header, Paged):
    """All recorded runs as one time series, newest first; runs without a usable time come last. `total` is
    the number of recorded runs, measured only when every source was read completely (`complete`);
    `listed_count` is the length of the series the pages walk through. `items` is null when no source could be
    read."""

    items: list[ActivityItem] | None
    listed_count: int
    untimed_count: int
    complete: bool
    stores: list[ActivityStoreItem]
    kinds: list[ActivityKindCount]


class ActivityRecentResponse(Header):
    """The two counts of the Overview. Each is measured only when it can be established; `window_days` is what
    "recent" means (quick runs created in that many days before now)."""

    window_days: Literal[7] = 7
    quick_store: ActivityStore
    recent_quick: Measure
    tracking_store: ActivityStore
    tracking_experiments: Measure


__all__ = [
    "ActivityItem",
    "ActivityKind",
    "ActivityKindCount",
    "ActivityOrigin",
    "ActivityRecentResponse",
    "ActivityResponse",
    "ActivityState",
    "ActivityStoreItem",
]
