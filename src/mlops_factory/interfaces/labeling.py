"""Review-queue interface between the operations loop (L02) and the human review queue (F02).

Fixed by the orchestrator before L02 and F02 were developed in parallel (ADR-0048, ADR-0014).

The operations loop never labels anything itself. When a diagnosis needs human labels (label
shortage, a check that needs an unbiased audit sample), it asks the review queue to consider a set
of predictions. The queue decides which of them become review items, with which selection
probability, and records why; it may skip predictions whose input cannot be shown to a reviewer
(no referenceable input), that are already queued, or that already have a usable label. The loop
learns only counts and the request id, never inputs or labels.

Queue kinds (F02): `uncertainty` and `high_risk` are selected samples; `random_audit` is the
probability sample whose labels may estimate population quality (with inverse-probability
weights). A request names the kind it needs; a label shortage asks for `random_audit`.

`open_review_queue(paths)` resolves the F02 implementation lazily (`mlops_factory.labeling`). Until
it exists the call raises `ReviewQueueUnavailable`, which the caller must treat as "review not
possible", never as success.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Protocol

from mlops_factory.paths import FactoryPaths

Clock = Callable[[], datetime]
QueueKind = Literal["uncertainty", "high_risk", "random_audit"]
QUEUE_KINDS: tuple[QueueKind, ...] = ("uncertainty", "high_risk", "random_audit")


class ReviewQueueUnavailable(RuntimeError):
    """The review queue is not installed or cannot be opened (never a successful request)."""


class ReviewRequestRefused(ValueError):
    """The request itself is invalid (unknown case or kind, empty set, malformed id)."""


@dataclass(frozen=True)
class ReviewRequest:
    case: str
    kind: QueueKind
    # Candidate predictions (canonical prediction ids, F01 format); the queue selects among them.
    prediction_ids: tuple[str, ...]
    # Machine-readable reason code (e.g. `label_shortage`, `concept_check`), never free text from data.
    reason: str
    # Who asks (a component, e.g. `ops-loop`) and the incident it belongs to, for the audit trail.
    requested_by: str
    incident_id: str | None = None
    # Idempotency: the same key with the same content returns the same result; other content is refused.
    request_key: str | None = None


@dataclass(frozen=True)
class ReviewRequestResult:
    request_id: str
    enqueued: int
    # reason -> count of predictions not enqueued (e.g. `input_not_referenceable`, `already_queued`,
    # `already_labelled`, `not_selected`)
    skipped: Mapping[str, int] = field(default_factory=dict)
    replayed: bool = False


class ReviewQueue(Protocol):
    def request(self, req: ReviewRequest) -> ReviewRequestResult:
        """Consider `req.prediction_ids` for review; durable before it returns."""
        ...

    def open_items(self, case: str, kind: QueueKind | None = None) -> int:
        """Items waiting for a reviewer (not labelled, held items included)."""
        ...

    def close(self) -> None: ...


IMPLEMENTATION = "mlops_factory.labeling:open_queue"


def open_review_queue(paths: FactoryPaths, *, clock: Clock | None = None) -> ReviewQueue:
    """The project's review queue (F02), opened lazily.

    `clock` (default: real time) is the queue's notion of now - input retention and request times
    are judged against it, so a replay on a virtual clock passes that clock (added 2026-11-17, F02
    report: real time made every replayed prediction look past retention)."""
    module, _, name = IMPLEMENTATION.partition(":")
    try:
        mod = importlib.import_module(module)
    except ModuleNotFoundError as exc:
        # only the missing package itself means "not installed"; a broken import inside it is a bug
        # and propagates (the M3 lesson of `interfaces.predictor.resolve_loader`)
        if exc.name not in (module, module.rpartition(".")[0]):
            raise
        raise ReviewQueueUnavailable(f"review queue not available ({IMPLEMENTATION}): {exc}") from exc
    opener = getattr(mod, name, None)
    if opener is None:
        raise ReviewQueueUnavailable(f"review queue not available: {IMPLEMENTATION} is not defined")
    queue: ReviewQueue = opener(paths) if clock is None else opener(paths, clock=clock)
    return queue
