"""What each field of an experiment loop's events must be for the console to read it (Y34, design 17 section
8.4). A field that is absent (or null) is simply not recorded; a field that is present and is not what its
owner (`loops.experiment.controller`, `tuning.study`) writes is `unreadable`: it is named here, so that the
screen can say so and count the event, and so that nothing is read from it as "not recorded" or "none". A
hypothesis is the proposer's content, recorded as it was given: a part of it that a hypothesis may not hold is
`invalid` (`hypothesis_invalid`), not unreadable.

`flaws(kind, detail)` returns the dotted names of the unreadable fields of one event. It judges types, shapes
and closed words only. Whether a proposed value lies inside the bounds of a tunable parameter is not a flaw:
the record is faithful and the console withholds the value visibly.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any

from mlops_factory.caseids import ACTIVE_CASES as CASES

from .wf_common import as_int, as_number

MAX_NUMBER = 1e15  # a metric value beyond this is not a value the console shows
MAX_COUNT = 10**6  # a trial, proposal or range number beyond this is not one
MAX_ROWS = 10**12
MAX_SEED_STORED = 2**63
DIRECTIONS = ("maximize", "minimize")
EFFECT_DIRECTIONS = ("increase", "decrease")
VERDICTS = ("supported", "refuted", "inconclusive")
TRIAL_STATES = ("complete", "failed", "cancelled", "pruned", "running")
KINDS = ("int", "float", "choice")
WORKFLOW_RX = re.compile(r"pipeline-(?:" + "|".join(CASES) + r")-[0-9]{10}-[0-9]{10}-[0-9]{9}")
DIGEST_RX = re.compile(r"sha256:[0-9a-f]{64}")

Check = Callable[[object], bool]
Spec = Mapping[str, Any]  # field -> a check, or the spec of a nested object


def _text(v: object) -> bool:
    return isinstance(v, str)


def _bool(v: object) -> bool:
    return isinstance(v, bool)


def _dict(v: object) -> bool:
    return isinstance(v, dict)


def _word(*words: str) -> Check:
    return lambda v: isinstance(v, str) and v in words


def _whole(low: int = 0, high: int = MAX_COUNT) -> Check:
    return lambda v: as_int(v, low, high) is not None


def number(v: object) -> bool:
    """A finite number (never a bool) within what the console shows."""
    n = as_number(v)
    return n is not None and -MAX_NUMBER <= n <= MAX_NUMBER


def _positive(v: object) -> bool:
    n = as_number(v)  # (its size is the console's display bound, not a flaw of the record)
    return n is not None and n > 0


def _shape(rx: re.Pattern[str]) -> Check:
    return lambda v: isinstance(v, str) and rx.fullmatch(v) is not None


def _texts(v: object) -> bool:
    return isinstance(v, list) and all(isinstance(x, str) for x in v)


def _ranges(v: object) -> bool:
    return isinstance(v, dict) and all(isinstance(x, dict) for x in v.values())


def _refusals(v: object) -> bool:
    return isinstance(v, list) and all(isinstance(x, dict) and isinstance(x.get("code"), str) for x in v)


def _scalar(v: object) -> bool:
    return v is None or isinstance(v, str | int | float | bool)


def _scalars(v: object) -> bool:
    return isinstance(v, dict) and all(_scalar(x) for x in v.values())


def dimension_ok(v: object) -> bool:
    """One searched parameter as `range_admitted` records it."""
    if not isinstance(v, dict) or not isinstance(v.get("path"), str) or v.get("kind") not in KINDS:
        return False
    if any(v.get(k) is not None and not number(v.get(k)) for k in ("low", "high")):
        return False
    choices = v.get("choices")
    if choices is not None and not (isinstance(choices, list) and all(_scalar(c) for c in choices)):
        return False
    return v.get("log") is None or isinstance(v.get("log"), bool)


def _dimensions(v: object) -> bool:
    return isinstance(v, list) and all(dimension_ok(x) for x in v)


_INTERVAL: Spec = {"value": number, "low": number, "high": number}

SPECS: dict[str, Spec] = {
    "created": {
        "case": _word(*CASES),
        "model": _text,
        "proposer": _text,
        "primary_metric": _text,
        "metric_direction": _word(*DIRECTIONS),
        "tuning": {
            "enabled": _bool,
            "sampler": _word("tpe"),
            "seed": _whole(0, MAX_SEED_STORED),
            "trials_per_range": _whole(1, 10**4),
        },
    },
    "transition": {"reason": _text, "outcome": _text, "best_trial": _whole()},
    "observed": {"metric": {"name": _text, **_INTERVAL, "rows": _whole(0, MAX_ROWS)}},
    "proposal": {
        # what the controller writes; the hypothesis is the proposer's claim (`HYPOTHESIS`)
        "source": _text,
        "action": _text,
        "reason": _text,
        "tuning": {"range": _whole(), "trial_number": _whole()},
    },
    "proposal_refused": {"refusals": _refusals},
    "trial_result": {"ok": _bool},
    "trial_failed": {"failure_class": _text},
    "decision": {
        "verdict": _word(*VERDICTS),
        "metric": {"name": _text, **_INTERVAL},
        "incumbent_metric": {"value": number},
        "delta": _INTERVAL,
        "threshold": number,
        "incumbent_trial": _whole(),
    },
    "range_admitted": {
        "space_digest": _shape(DIGEST_RX),
        "trials_per_range": _whole(1, 10**4),
        "dimensions": _dimensions,
    },
    "tuning_trial": {
        "trial": _whole(),
        "record": {
            "state": _word(*TRIAL_STATES),
            "value": number,
            "params": _scalars,
            "outcome_reason": _text,
            "tuning": {"trial_number": _whole(), "direction": _word(*DIRECTIONS)},
        },
        "workflow": {"workflow_id": _shape(WORKFLOW_RX)},
    },
}


# what a hypothesis may hold. A value that does not fit is `invalid`: the record was read, and the controller
# refuses such a proposal; it is not unreadable and counts no event
HYPOTHESIS: Spec = {
    "observation": _text,
    "change": _text,
    "mechanism": _text,
    "refute_if": _text,
    "model": _text,
    "expected": {"metric": _text, "direction": _word(*EFFECT_DIRECTIONS), "min_effect": _positive},
    "scope": {"params": _dict, "ranges": _ranges, "paths": _texts},
}


def _check(doc: object, spec: Spec, prefix: str) -> set[str]:
    if not isinstance(doc, dict):
        return {prefix}
    out: set[str] = set()
    for key, rule in spec.items():
        value = doc.get(key)
        if value is None:  # not recorded
            continue
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(rule, Mapping):
            out |= _check(value, rule, name)
        elif not rule(value):
            out.add(name)
    return out


def flaws(kind: str, detail: Mapping[str, Any]) -> frozenset[str]:
    """The unreadable fields of an event of `kind` (empty for a kind with nothing to check)."""
    spec = SPECS.get(kind)
    return frozenset() if spec is None else frozenset(_check(dict(detail), spec, ""))


def hypothesis_invalid(raw: Mapping[str, Any]) -> frozenset[str]:
    """The dotted names of the parts of a hypothesis that are not what a hypothesis may hold."""
    return frozenset(_check(dict(raw), HYPOTHESIS, ""))


def trial_flaws(event: Mapping[str, Any]) -> frozenset[str]:
    """What of a `tuning_trial` event cannot be read that refuses the trial: its record, its state, value or
    numbers. A parameter that cannot be read is withheld alone, and a workflow link that cannot be read is
    only left out."""
    found = flaws("tuning_trial", event)
    if not isinstance(event.get("record"), dict):
        found = found | {"record"}
    return frozenset(f for f in found if not f.startswith(("workflow", "record.params")))


def under(found: frozenset[str], *names: str) -> bool:
    """Whether any of `names`, a part of one of them, or a parent object of one of them is unreadable."""
    for name in names:
        parts = name.split(".")
        parents = {".".join(parts[: i + 1]) for i in range(len(parts))}
        if any(f in parents or f.startswith(name + ".") for f in found):
            return True
    return False


__all__ = [
    "HYPOTHESIS",
    "MAX_NUMBER",
    "SPECS",
    "TRIAL_STATES",
    "WORKFLOW_RX",
    "dimension_ok",
    "flaws",
    "hypothesis_invalid",
    "trial_flaws",
    "under",
]
