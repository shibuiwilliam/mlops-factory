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
    # stage 3 and 4 (A09): the options of a discovery and the person's decision
    options_invalid = "options_invalid"  # the options file the caller gave does not validate (exit 64)
    assertive_claim = "assertive_claim"  # a text asserts that the KPI will improve (exit 64)
    chain_not_unverified = "chain_not_unverified"  # an assumption link is marked anything but unverified (64)
    options_missing = "options_missing"  # no options.json: propose first (exit 1)
    options_corrupt = "options_corrupt"  # options.json does not load or its digest differs (exit 1)
    profile_missing = "profile_missing"  # no profile.json: profile first (exit 1)
    profile_corrupt = "profile_corrupt"  # profile.json does not load or its digest differs (exit 1)
    digest_changed = (
        "digest_changed"  # goal, profile or options differ from what options.json was made on (1)
    )
    option_not_found = "option_not_found"  # `--option` names no option (exit 64)
    already_decided = "already_decided"  # a decision that still matches exists (exit 1)
    decision_missing = "decision_missing"  # no decision.json: a person decides first (exit 1)
    decision_invalid = "decision_invalid"  # decision.json does not load or its digest differs (exit 1)
    options_digest_required = "options_digest_required"  # decide without --options-digest (exit 64)
    decision_stale = "decision_stale"  # the decision was made on other goal, profile or options (exit 1)


DEFAULT_EXIT: dict[Reason, int] = {
    Reason.invalid_argument: EXIT_USAGE,
    Reason.discovery_not_found: EXIT_USAGE,
    Reason.goal_invalid: EXIT_FAIL,
    Reason.ledger_unavailable: EXIT_FAIL,
    Reason.internal_error: EXIT_FAIL,
    Reason.options_invalid: EXIT_USAGE,
    Reason.assertive_claim: EXIT_USAGE,
    Reason.chain_not_unverified: EXIT_USAGE,
    Reason.options_missing: EXIT_FAIL,
    Reason.options_corrupt: EXIT_FAIL,
    Reason.profile_missing: EXIT_FAIL,
    Reason.profile_corrupt: EXIT_FAIL,
    Reason.digest_changed: EXIT_FAIL,
    Reason.option_not_found: EXIT_USAGE,
    Reason.already_decided: EXIT_FAIL,
    Reason.decision_missing: EXIT_FAIL,
    Reason.decision_invalid: EXIT_FAIL,
    Reason.decision_stale: EXIT_FAIL,
    Reason.options_digest_required: EXIT_USAGE,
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
