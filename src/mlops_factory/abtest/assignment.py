"""Stable assignment of subjects to arms (S06, ADR-0049).

`bucket(experiment_id, salt, subject_id)` is the uniform number in [0, 1) of the first 53 bits of

    SHA-256( "mlops-factory/abtest/assignment/v1\\n" + experiment_id + "\\x1f" + salt + "\\x1f" + subject_id )

(UTF-8). `experiment_id` and `salt` are identifiers (no `\\x1f`), so the byte layout is unambiguous. The
arm is the first arm (in the plan's order) whose cumulative probability exceeds the bucket. Nothing else
enters: the result is the same in every process, after every restart and in any order of requests, and
a new salt (a new plan version) draws a fresh, independent assignment.

A subject id is stripped of surrounding whitespace; a missing or empty id is an unknown subject and is
handled by the plan's `unknown_subject` policy (`control_excluded`: served by control and not part of the
experiment; `refuse`: no answer from the experiment). An unknown subject is never assigned by request id,
which would put one person in both arms.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, overload

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from mlops_factory.abtest.plan import ABPlan
    from mlops_factory.contracts.manifests import Assignment

ASSIGNMENT_LABEL = "mlops-factory/abtest/assignment/v1"
SEPARATOR = "\x1f"
_BITS = 53
_SCALE = float(1 << _BITS)
MAX_SUBJECT_CHARS = 256


class UnknownSubject(ValueError):
    """A request without a subject id under a plan whose policy is `refuse`."""


def _prefix(experiment_id: str, salt: str) -> hashlib._Hash:
    if SEPARATOR in experiment_id or SEPARATOR in salt:
        raise ValueError("experiment id and salt must not contain the unit separator")
    return hashlib.sha256(f"{ASSIGNMENT_LABEL}\n{experiment_id}{SEPARATOR}{salt}{SEPARATOR}".encode())


def normalize_subject(subject_id: str | None) -> str | None:
    """The subject key, or None for an unknown subject (missing, empty or blank)."""
    if subject_id is None:
        return None
    key = subject_id.strip()
    if not key:
        return None
    if len(key) > MAX_SUBJECT_CHARS:
        raise ValueError(f"subject id longer than {MAX_SUBJECT_CHARS} characters")
    return key


def _bucket_of(prefix: hashlib._Hash, subject: str) -> float:
    h = prefix.copy()
    h.update(subject.encode("utf-8"))
    return (int.from_bytes(h.digest()[:8], "big") >> (64 - _BITS)) / _SCALE


def bucket(experiment_id: str, salt: str, subject_id: str) -> float:
    """The subject's uniform bucket in [0, 1)."""
    key = normalize_subject(subject_id)
    if key is None:
        raise UnknownSubject("an unknown subject has no bucket")
    return _bucket_of(_prefix(experiment_id, salt), key)


def buckets(experiment_id: str, salt: str, subject_ids: Iterable[str]) -> NDArray[np.float64]:
    """Buckets of many subjects (same values as `bucket`, one array)."""
    prefix = _prefix(experiment_id, salt)
    out: list[float] = []
    for s in subject_ids:
        key = normalize_subject(s)
        if key is None:
            raise UnknownSubject("an unknown subject has no bucket")
        out.append(_bucket_of(prefix, key))
    return np.asarray(out, dtype=np.float64)


@overload
def arm_index(probabilities: Sequence[float], u: float) -> int: ...
@overload
def arm_index(probabilities: Sequence[float], u: NDArray[np.float64]) -> NDArray[np.intp]: ...
def arm_index(probabilities: Sequence[float], u: float | NDArray[np.float64]) -> int | NDArray[np.intp]:
    """Index of the arm whose cumulative-probability interval holds the bucket `u`."""
    cum = np.cumsum(np.asarray(probabilities, dtype=np.float64))
    idx = np.minimum(np.searchsorted(cum, u, side="right"), len(cum) - 1)
    if isinstance(u, float):
        return int(idx)
    return np.asarray(idx, dtype=np.intp)


@dataclass(frozen=True)
class AssignmentDecision:
    """The arm of one request's subject under one plan."""

    experiment_id: str
    plan_digest: str
    subject_id: str | None  # None: unknown subject
    arm: str
    probability: float
    bucket: float | None
    in_experiment: bool  # False: an unknown subject served by control and excluded from the analysis

    def to_contract(self) -> Assignment:
        """The `Assignment` a prediction record carries (S09)."""
        from mlops_factory.contracts.manifests import Assignment

        return Assignment(
            experiment_id=self.experiment_id,
            subject_id=self.subject_id,
            arm=self.arm,
            probability=self.probability if self.in_experiment else None,
        )


def assign(plan: ABPlan, subject_id: str | None, *, digest: str | None = None) -> AssignmentDecision:
    """The plan's arm for a subject (pure: no record is written; `ABStore.assign` records it).
    `digest` may pass the plan's digest when the caller already has it (it is not recomputed)."""
    key = normalize_subject(subject_id)
    digest = digest or plan.digest()
    if key is None:
        if plan.unknown_subject == "refuse":
            raise UnknownSubject("the plan refuses requests without a subject id")
        control = plan.control
        return AssignmentDecision(
            plan.experiment_id, digest, None, control.name, control.probability, None, False
        )
    u = _bucket_of(_prefix(plan.experiment_id, plan.salt), key)
    arm = plan.arms[arm_index(plan.probabilities, u)]
    return AssignmentDecision(plan.experiment_id, digest, key, arm.name, arm.probability, u, True)
