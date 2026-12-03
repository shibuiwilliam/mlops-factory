"""The exceptions every port raises (design 19 §3, P03).

An adapter converts every vendor exception (SDK, HTTP, SQLite, subprocess, and today's own error classes
such as `ObjectError`, `FetchError`, `TrackingConflict`, `BudgetDenied`) into one of these before it leaves
the adapter; a caller of a port never catches a vendor exception. Each port's docstring says which of
today's errors maps to which exception. The hierarchy answers the one question a caller has after a
failure: *may the request have been applied?*

- `OutcomeUnknown` (and its subclasses `PortTimeout`, `PortUnavailable`): perhaps. The caller confirms by
  re-sending the same request (same idempotency key or the same content), or by the port's read operation
  named in the port's docstring; a port promises that a re-send never applies the request twice.
- every other `PortError`: no. The request was refused before it changed anything.
"""

from __future__ import annotations


class PortError(Exception):
    """Base of every port exception."""


class OutcomeUnknown(PortError):
    """The request may or may not have been applied (a lost response looks the same as a lost request).
    Confirm by re-sending it."""


class PortTimeout(OutcomeUnknown):
    """The operation did not answer within its `timeout_s`. Work it had started may have been applied or
    may still finish, so the outcome is unknown."""


class PortUnavailable(OutcomeUnknown):
    """The backing service could not be reached, or the connection broke before a response arrived."""


class NotFound(PortError):
    """The named object, job, run, version, alias, asset, secret, slot or call does not exist."""


class Conflict(PortError):
    """The request contradicts what the store already holds (a frozen run, a key or name bound to something
    else, a precondition on stored state). Nothing was applied."""


class IdempotencyConflict(Conflict):
    """The same idempotency key was used before for a different request (HTTP 409 semantics). Nothing was
    applied."""


class StaleVersion(PortError):
    """A compare-and-swap failed: the record is no longer at the expected version or generation. Nothing
    was applied; read the current state before deciding again."""


class IllegalTransition(PortError):
    """The requested state change is not allowed from the current state. Nothing was applied."""


class CorruptData(PortError):
    """Bytes do not match their digest (or a hash chain is broken). The port refuses to return, publish or
    use them; nothing corrupt leaves the port."""


class Cancelled(PortError):
    """The work was cancelled before it produced a result; its result is never accepted afterwards."""


class WorkFailed(PortError):
    """The work ran and failed (or was lost); the port reports the failure class, not a result."""


class Refused(PortError):
    """The request is outside what the port permits (budget, kill switch, policy, an invalid name).
    Nothing was applied."""


class Unsupported(Refused):
    """The adapter does not offer this operation or capability (it says so in its capabilities). Nothing
    was applied."""
