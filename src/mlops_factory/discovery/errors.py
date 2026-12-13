"""Reason codes of `factory discover` (ADR-0088). A refusal carries a reason code, an exit code and a safe
detail (field names, counts); a value the user typed or a cell of a table never goes into it."""

from __future__ import annotations

import re
from enum import StrEnum

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_ROOT = 3
EXIT_USAGE = 64

_KEY = re.compile(r"^[a-z][a-z0-9_]{0,40}$")
_SAFE_VALUE = re.compile(r"^[A-Za-z0-9_.\- ]{1,80}$")


class Reason(StrEnum):
    invalid_argument = "invalid_argument"  # a value or an option the command refuses (exit 64)
    discovery_not_found = "discovery_not_found"  # the id has no directory (exit 64)
    goal_invalid = "goal_invalid"  # goal.json does not validate or its digest differs (exit 1)
    ledger_unavailable = "ledger_unavailable"  # the audit event could not be written (exit 1)
    internal_error = "internal_error"  # anything unexpected; only the class name leaves (exit 1)


DEFAULT_EXIT: dict[Reason, int] = {
    Reason.invalid_argument: EXIT_USAGE,
    Reason.discovery_not_found: EXIT_USAGE,
    Reason.goal_invalid: EXIT_FAIL,
    Reason.ledger_unavailable: EXIT_FAIL,
    Reason.internal_error: EXIT_FAIL,
}


def _safe(value: object) -> object:
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, str):
        return value if _SAFE_VALUE.fullmatch(value) else "<redacted>"
    if isinstance(value, list | tuple):
        return [_safe(v) for v in value[:50]]
    return "<redacted>"


_CLASS_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,60}$")


def class_name(exc: BaseException) -> str:
    """The class name of an unexpected exception, the only thing of it that leaves (its message can quote a
    cell or a word of the goal)."""
    name = type(exc).__name__
    return name if _CLASS_NAME.fullmatch(name) else "Exception"


class DiscoveryError(Exception):
    """A refusal with a reason code. `reason` is a `Reason` or the code of a refusal that the quick intake
    raised (kept as it is: it is a fixed lower-case code)."""

    def __init__(self, reason: Reason | str, exit_code: int | None = None, **detail: object) -> None:
        self.reason: str = reason.value if isinstance(reason, Reason) else str(reason)
        if exit_code is None:
            try:
                exit_code = DEFAULT_EXIT[Reason(reason)]
            except ValueError:  # a code of the quick intake: its exit code is passed with it
                exit_code = EXIT_FAIL
        self.exit_code: int = exit_code
        self.detail: dict[str, object] = {k: _safe(v) for k, v in detail.items() if _KEY.fullmatch(k)}
        super().__init__(self.reason)
