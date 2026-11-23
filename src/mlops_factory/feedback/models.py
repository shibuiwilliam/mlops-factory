"""What a feedback client sends, and what the intake answers (F01).

`FeedbackSubmission` is the body of a label (or of a declared unobserved label) for one recorded
prediction. It is an API body, not a lineage document: the ledger turns an accepted submission into
the contract's `FeedbackEvent` (`factory.feedback/v1`). A basket label (recommendation) is a list of
item codes here and the canonical JSON text of the sorted distinct codes in the event, whose `label`
is a scalar.

Errors (`FeedbackRefused`) carry a status, a code and reasons written by the intake; a reason never
contains a label, a body value or an unknown field name.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    model_validator,
)

from mlops_factory.contracts.base import Identifier, PosInt, Role, UtcDateTime

Source = Literal["original", "synthetic_truth", "review", "human"]
UnobservedReason = Literal["never_arrives", "not_observable", "source_unavailable", "withdrawn"]
UNOBSERVED_REASONS: tuple[str, ...] = ("never_arrives", "not_observable", "source_unavailable", "withdrawn")
Channel = Literal["api", "cli", "replay", "library"]
HUMAN_SOURCES = ("review", "human")
HUMAN_ROLES = (Role.reviewer, Role.data_owner)
# what a label may look like on the wire (the case rule decides what it may be)
FiniteFloat = Annotated[float, Field(strict=True, allow_inf_nan=False)]
BoundedStr = Annotated[str, Field(strict=True, max_length=256)]
WireLabel = (
    StrictInt | FiniteFloat | BoundedStr | StrictBool | list[Annotated[str, Field(max_length=64)]] | None
)
SUBMISSION_FIELDS = (
    "feedback_id",
    "prediction_id",
    "label",
    "unobserved_reason",
    "source",
    "observed_at",
    "version",
    "corrects",
)


class FeedbackSubmission(BaseModel):
    """One label version for one prediction. `version` 1 has no `corrects`; a correction names the
    feedback id it supersedes and its own version (the previous one + 1). Exactly one of `label` and
    `unobserved_reason` is given: an unobserved label is a declared fact, never a negative."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    feedback_id: Identifier
    prediction_id: Identifier
    label: WireLabel = None
    unobserved_reason: UnobservedReason | None = None
    source: Source
    observed_at: UtcDateTime
    version: PosInt = 1
    corrects: Identifier | None = None

    @model_validator(mode="after")
    def _shape(self) -> FeedbackSubmission:
        if (self.label is None) == (self.unobserved_reason is None):
            raise ValueError("give exactly one of label and unobserved_reason")
        if (self.version == 1) != (self.corrects is None):
            raise ValueError("version 1 has no corrects; a correction (version > 1) names what it corrects")
        if self.corrects is not None and self.corrects == self.feedback_id:
            raise ValueError("a feedback version cannot correct itself")
        return self


@dataclass(frozen=True)
class Actor:
    """Who submitted (authenticated by the caller): recorded with every version."""

    actor_id: str
    role: Role


REPLAY_ACTOR = Actor("replay-driver", Role.service)


class FeedbackRefused(RuntimeError):
    """A submission that was not stored (only a refusal row with its code and identifiers)."""

    def __init__(self, status: int, code: str, reasons: list[str]) -> None:
        super().__init__(f"{code}: {'; '.join(reasons)}")
        self.status, self.code, self.reasons = status, code, reasons


@dataclass(frozen=True)
class AppendResult:
    """`recorded` (a new version), `quarantined` (kept, never used) or the same result again for an
    identical resend (`replayed`)."""

    outcome: Literal["recorded", "quarantined"]
    feedback_id: str
    prediction_id: str
    case: str | None
    replayed: bool
    version: int | None = None
    maturity: str | None = None
    reason: str | None = None
    event_digest: str | None = None
    recorded_at: str | None = None
    input_expired: bool = False  # recorded after the input retention: kept, never in a snapshot

    @property
    def status(self) -> int:
        if self.replayed:
            return 200
        return 201 if self.outcome == "recorded" else 202

    def body(self) -> dict[str, Any]:
        """The answer: identifiers, outcome and reason only (never the label)."""
        out: dict[str, Any] = {
            "outcome": self.outcome,
            "replayed": self.replayed,
            "feedback_id": self.feedback_id,
            "prediction_id": self.prediction_id,
            "case": self.case,
        }
        if self.outcome == "recorded":
            out |= {
                "version": self.version,
                "maturity": self.maturity,
                "event_digest": self.event_digest,
                "recorded_at": self.recorded_at,
                "input_expired": self.input_expired,
            }
        else:
            out |= {"reason": self.reason, "recorded_at": self.recorded_at}
        return out


def validation_reasons(exc: Exception) -> list[str]:
    """Reasons of a pydantic ValidationError naming only known fields and pydantic's message (which
    states the expected form; the offending value is in `input`, never used here). Unknown fields
    are counted, never named: a client could put anything into a key."""
    errors = getattr(exc, "errors", None)
    if not callable(errors):
        return ["the submission is invalid"]
    out: list[str] = []
    unknown = 0
    for e in errors(include_url=False, include_input=False, include_context=False):
        loc = e.get("loc", ())
        field = str(loc[0]) if loc else "body"
        if e.get("type") == "extra_forbidden" or (loc and field not in SUBMISSION_FIELDS):
            unknown += 1
            continue
        reason = f"{field}: {e.get('msg', 'invalid')}"
        if reason not in out:
            out.append(reason)
    if unknown:
        out.append(f"{unknown} unexpected field(s); allowed: {', '.join(SUBMISSION_FIELDS)}")
    return out[:20] or ["the submission is invalid"]
