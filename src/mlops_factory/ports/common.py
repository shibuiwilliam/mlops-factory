"""Value types and constants shared by the ports (design 19 §3, P03).

The promises every port keeps (the conformance kit in `mlops_factory.testing.kits.ports` checks each):

- `timeout`: every operation takes a keyword-only `timeout_s` (> 0) and returns or raises within it plus
  a small margin; it never blocks without limit. On expiry it raises `PortTimeout` (the request may have
  been applied: re-send it), unless the port's docstring names another bounded answer.
- `duplicate`: a mutating operation is named by an idempotency key, by the record it acts on, or by its
  content. Re-sending the same request returns the first result and applies nothing again, also after the
  adapter was restarted (the name is kept in durable state, never only in memory); the same name with a
  different request raises `IdempotencyConflict` or `Conflict`.
- `lost_response`: when the response is lost (`OutcomeUnknown`), re-sending returns what was applied,
  exactly once. A port names its read operation for confirming as well.
- `cancel`: a port that starts long-running work has a cancel operation; cancelling is idempotent, a
  cancelled piece of work stays cancelled (or is reported `lost` when it cannot be proven to be the port's
  own), and its late result is never accepted.
- `corrupt`: bytes are checked against their digest whenever they cross the port; a mismatch raises
  `CorruptData` (or ends the work `failed`, as the port's docstring says) and nothing corrupt is returned,
  published, served or used.

A promise that does not apply to a port says so in the port's docstring ("`<promise>`: not applicable")
with the reason. Values are closed types (frozen pydantic models that forbid unknown fields, or
`Literal`s); a port never returns a vendor object.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, StringConstraints

# an idempotency key chosen by the caller: the same key names the same request everywhere
IdempotencyKey = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:@+=/\-]{0,199}$")]
# a time limit in seconds; every port operation takes one
TimeoutSeconds = Annotated[float, Field(gt=0, allow_inf_nan=False)]

Promise = Literal["timeout", "duplicate", "lost_response", "cancel", "corrupt"]
PROMISES: tuple[Promise, ...] = ("timeout", "duplicate", "lost_response", "cancel", "corrupt")
