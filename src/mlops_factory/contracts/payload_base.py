"""The base types of every workflow and activity payload (J02, ADR-0068 decision 7; moved here by P05).

`orchestration.payloads` is the payload contract: the guard, the Temporal converters and the pipeline's
payload models. The pieces below are what a workflow module needs to DECLARE its payloads, and nothing
else: the `PayloadModel` base, the id, note and profile types and the word-token rule behind them. They
live in the kernel (pydantic and `re` only, no Temporal) so that `batch.workflow` can declare its payloads
without importing `orchestration` (an import-time cycle between `batch` and `orchestration`, ADR-0079).
`orchestration.payloads` re-exports the SAME objects, so `isinstance(x, PayloadModel)` in the guard and
every existing import keep working.

Nothing here is a contract document: no schema version, not in the registry, not exported as a JSON Schema.
"""

from __future__ import annotations

import re
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, StringConstraints

MAX_VALUE_TOKENS = 3
MAX_NOTE = 40
NOTE_PATTERN = re.compile(r"^[a-z0-9_.:\-]*$")
SEPARATORS = re.compile(r"[^A-Za-z0-9]+")

ProfileName = Literal["lite", "standard", "extended"]


def word_tokens(text: str) -> list[str]:
    """The word-like tokens of an identifier: separator-delimited, purely alphabetic, length >= 3."""
    return [t for t in SEPARATORS.split(text) if t.isalpha() and len(t) >= 3]


def not_wordlike(value: str) -> str:
    if len(word_tokens(value)) > MAX_VALUE_TOKENS:
        raise ValueError("identifier has word-like structure")
    return value


class PayloadModel(BaseModel):
    """Base of everything that crosses the workflow/activity boundary."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)


SafeId = Annotated[
    str,
    StringConstraints(pattern=r"^[a-z0-9]+(-[a-z0-9]+){0,7}$", max_length=64),
    AfterValidator(not_wordlike),
]
"""Job, request and stage ids: `[a-z0-9]+(-[a-z0-9]+){0,7}`, at most 64 characters."""
CaseSafeId = Annotated[
    str,
    StringConstraints(pattern=r"^[a-z0-9]+(_[a-z0-9]+){0,3}$", max_length=64),
    AfterValidator(not_wordlike),
]
"""A case id in a payload: `[a-z0-9]+(_[a-z0-9]+){0,3}`, at most 64 characters (`<case>_demo`, V16)."""
WorkflowSafeId = Annotated[
    str,
    StringConstraints(pattern=r"^[a-z0-9]+([-_][a-z0-9]+){0,7}$", max_length=64),
    AfterValidator(not_wordlike),
]
"""A workflow id: a `SafeId` that may also hold `_`, because it embeds the case id
(`pipeline-<case>-<digits>`, V16)."""
Note = Annotated[str, StringConstraints(pattern=NOTE_PATTERN.pattern, max_length=MAX_NOTE)]

__all__ = [
    "MAX_NOTE",
    "MAX_VALUE_TOKENS",
    "NOTE_PATTERN",
    "SEPARATORS",
    "CaseSafeId",
    "Note",
    "PayloadModel",
    "ProfileName",
    "SafeId",
    "WorkflowSafeId",
    "not_wordlike",
    "word_tokens",
]
