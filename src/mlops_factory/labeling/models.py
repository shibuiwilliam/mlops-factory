"""Values of the review queue (F02): the sampling design, items, selections, decisions, refusals.

Closed sets only: queue kinds, item states, reviewer actions and their reason codes are fixed lists
(no free text from a reviewer or a client is stored or shown back). A refusal (`ReviewRefused`)
carries a status, a code and reasons written here; a reason never contains an input, a label or a
body value.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr

from mlops_factory.canonical import digest_json
from mlops_factory.contracts.base import Identifier
from mlops_factory.feedback.models import WireLabel
from mlops_factory.interfaces.labeling import QUEUE_KINDS, QueueKind

__all__ = ["QUEUE_KINDS", "QueueKind"]

ItemState = Literal["open", "held", "labelled", "confirmed", "disputed", "rejected"]
ITEM_STATES: tuple[ItemState, ...] = ("open", "held", "labelled", "confirmed", "disputed", "rejected")
# waiting for a reviewer: never decided, held, or two reviews disagree (needs an adjudication)
WAITING: tuple[ItemState, ...] = ("open", "held", "disputed")
Action = Literal["label", "hold", "reject", "second_review", "correct"]
ACTIONS: tuple[Action, ...] = ("label", "hold", "reject", "second_review", "correct")
# the states each action may start from
ALLOWED_FROM: dict[str, tuple[ItemState, ...]] = {
    "label": ("open", "held"),
    "hold": ("open", "held"),
    "reject": ("open", "held"),
    # on an open / held item only when its prediction already carries another source's label
    "second_review": ("open", "held", "labelled"),
    "correct": ("open", "held", "labelled", "confirmed", "disputed"),
}
# closed reason codes per action (None: no reason)
REASONS: dict[str, tuple[str, ...]] = {
    "hold": ("needs_context", "unsure", "escalate"),
    "reject": ("input_insufficient", "input_unavailable", "out_of_scope", "duplicate"),
    "correct": ("mislabel", "adjudication"),
}
# actions that need the input to have been shown to this reviewer (a judgement from the input)
NEEDS_INPUT: tuple[str, ...] = ("label", "second_review", "correct")
# skip reasons of a review request (counts are returned to the caller; details stay in the frame)
SKIP_REASONS: tuple[str, ...] = (
    "unknown_prediction",
    "other_case",
    "prediction_not_ok",
    "already_labelled",
    "already_rejected",
    "already_queued",
    "already_sampled",
    "input_not_referenceable",
    "no_signal",
    "not_selected",
)
Channel = Literal["api", "cli", "library"]


class ReviewRefused(RuntimeError):
    """A reviewer operation that was not carried out (nothing changed but an audit entry)."""

    def __init__(self, status: int, code: str, reasons: list[str]) -> None:
        super().__init__(f"{code}: {'; '.join(reasons)}")
        self.status, self.code, self.reasons = status, code, reasons


@dataclass(frozen=True)
class QueueDesign:
    """The queue's sampling design (a versioned value recorded with every request).

    - `random_audit`: Poisson sampling. Every eligible candidate of a request (the frame, size N) is
      included independently with probability `min(1, audit_target / N)`; its uniform draw comes from
      SHA-256 of (request id, prediction id), so the sample is reproducible from the record.
    - `uncertainty`: the `uncertainty_fraction` (at least one) of the frame's candidates with the
      smallest margin (case rule, `signals.uncertainty`), probability 1 (a selected sample).
    - `high_risk`: the candidates the case's risk rule flags (`signals.risk`); forecast: the
      `high_risk_fraction` (at least one) with the highest predicted demand. Probability 1.
    - estimates: `min_estimate_labels` labelled audit items and a response rate of at least
      `min_response_rate` among the sampled ones, otherwise `inconclusive`; audit frames without a
      resolved item are excluded and reported, and above `max_excluded_share` of the audited
      predictions in such frames the estimate is `inconclusive`.

    The default values are this implementation's fixed design for the local factory, not a user's
    decision; a test may pass another design (it is recorded with each request).
    """

    version: str = "review-design/1"
    audit_target: int = 20
    uncertainty_fraction: float = 0.2
    high_risk_fraction: float = 0.1
    vision_confidence: float = 0.5
    max_candidates: int = 10_000
    min_estimate_labels: int = 10
    min_response_rate: float = 0.8
    max_excluded_share: float = 0.1

    def __post_init__(self) -> None:
        if self.audit_target < 1 or self.max_candidates < 1 or self.min_estimate_labels < 1:
            raise ValueError("audit_target, max_candidates and min_estimate_labels must be >= 1")
        for name in (
            "uncertainty_fraction",
            "high_risk_fraction",
            "vision_confidence",
            "min_response_rate",
            "max_excluded_share",
        ):
            value = getattr(self, name)
            if not (math.isfinite(value) and 0.0 < value <= 1.0):
                raise ValueError(f"{name} must be in (0, 1]")

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def digest(self) -> str:
        return digest_json(self.as_dict())


@dataclass(frozen=True)
class Selection:
    """Why and with which probability an item is in one queue kind."""

    kind: str
    request_id: str
    probability: float
    design: Literal["poisson", "deterministic"]
    reason: str
    draw: float | None
    selected_at: str


@dataclass(frozen=True)
class InputPosition:
    """Where the item's input can be read again (never the input itself)."""

    split: str
    row_id: str
    split_manifest: str
    input_digest: str  # the prediction's keyed record digest (S07)


@dataclass(frozen=True)
class Decision:
    revision: int
    decision_key: str
    action: str
    state_after: str
    reason_code: str | None
    label: Any = field(repr=False)  # stored form (kept in the ledger; never printed)
    label_digest: str | None
    feedback_id: str | None
    feedback_version: int | None
    feedback_event_digest: str | None
    ai_output_digest: str
    ai_agrees: bool | None
    reviewer_id: str
    reviewer_role: str
    channel: str
    decided_at: str

    def public(self) -> dict[str, Any]:
        """Identifiers and outcomes (no label value)."""
        return {
            "revision": self.revision,
            "action": self.action,
            "state": self.state_after,
            "reason": self.reason_code,
            "label_digest": self.label_digest,
            "feedback_id": self.feedback_id,
            "feedback_version": self.feedback_version,
            "feedback_event_digest": self.feedback_event_digest,
            "ai_output_digest": self.ai_output_digest,
            "ai_agrees": self.ai_agrees,
            "reviewer": self.reviewer_id,
            "reviewer_role": self.reviewer_role,
            "decided_at": self.decided_at,
        }


@dataclass(frozen=True)
class Item:
    item_id: str
    case: str
    prediction_id: str
    candidate: str
    release_id: str | None
    prediction_at: str
    position: InputPosition
    ai_output_digest: str
    created_at: str
    selections: tuple[Selection, ...]
    decisions: tuple[Decision, ...]

    @property
    def revision(self) -> int:
        return len(self.decisions)

    @property
    def state(self) -> str:
        return self.decisions[-1].state_after if self.decisions else "open"

    @property
    def kinds(self) -> tuple[str, ...]:
        return tuple(s.kind for s in self.selections)

    def selection(self, kind: str) -> Selection | None:
        return next((s for s in self.selections if s.kind == kind), None)

    def public(self) -> dict[str, Any]:
        """The item without any input or label value (positions and digests only)."""
        return {
            "item_id": self.item_id,
            "case": self.case,
            "prediction_id": self.prediction_id,
            "candidate": self.candidate,
            "release_id": self.release_id,
            "prediction_at": self.prediction_at,
            "input": asdict(self.position),
            "ai_output_digest": self.ai_output_digest,
            "created_at": self.created_at,
            "state": self.state,
            "revision": self.revision,
            "selections": [asdict(s) for s in self.selections],
            "decisions": [d.public() for d in self.decisions],
        }


class DecisionRequest(BaseModel):
    """One reviewer decision on one item. `expected_revision` is the revision the reviewer saw
    (compare-and-set); `decision_key` makes a resend return the stored result."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    decision_key: Identifier
    expected_revision: StrictInt = Field(ge=0, le=10_000)
    action: Action
    label: WireLabel = None
    reason: StrictStr | None = Field(default=None, max_length=40)


@dataclass(frozen=True)
class DecisionResult:
    item_id: str
    case: str
    decision: Decision
    replayed: bool

    @property
    def status(self) -> int:
        return 200 if self.replayed else 201

    def body(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "case": self.case,
            "replayed": self.replayed,
            **self.decision.public(),
        }
