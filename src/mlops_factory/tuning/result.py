"""The sealed value of one trial (N01): what `TuningStudy.tell` accepts.

`DevOnlyObjective` mints an `ObjectiveResult` only after the evaluator recomputed the dev primary metric
from stored dev predictions. The result carries the digests of the predictions and of the dev split it
came from, and a seal (an HMAC under a key that exists only in this process) over every field. The study
verifies the seal, so a raw float, a hand-built result or a result whose value was edited afterwards is
refused. The seal prevents accidental and casual misuse; it is not a security boundary inside one
process (code that can import `_mint` can mint). A result minted in one process cannot be told in another
by design: the value is told right after it is computed.
"""

from __future__ import annotations

import hmac
import secrets
from typing import Any, Literal

from mlops_factory.canonical import canonical_bytes
from mlops_factory.contracts.base import Digest, FactoryModel, RecordCaseId

_KEY = secrets.token_bytes(32)


class ObjectiveResult(FactoryModel):
    """The value of one trial: the dev primary metric, recomputed by the evaluator."""

    source: Literal["evaluator_recomputation"] = "evaluator_recomputation"
    split: Literal["dev_validation"] = "dev_validation"
    case: RecordCaseId
    metric: str
    direction: Literal["maximize", "minimize"]
    value: float
    ci_low: float | None = None
    ci_high: float | None = None
    rows: int
    prediction_digest: Digest
    split_digest: Digest
    space_digest: Digest
    seal: str = ""


def _mac(fields: dict[str, Any]) -> str:
    body = {k: v for k, v in fields.items() if k != "seal"}
    return hmac.new(_KEY, canonical_bytes(body), "sha256").hexdigest()


def _mint(**fields: Any) -> ObjectiveResult:
    """Build a sealed result (used by `DevOnlyObjective` after the evaluator's recomputation)."""
    unsealed = ObjectiveResult(**fields)
    return unsealed.model_copy(update={"seal": _mac(unsealed.model_dump(mode="json"))})


def is_sealed(result: ObjectiveResult) -> bool:
    try:
        return bool(result.seal) and hmac.compare_digest(result.seal, _mac(result.model_dump(mode="json")))
    except (ValueError, TypeError):  # a non-finite value cannot be canonicalised: it was never sealed
        return False
