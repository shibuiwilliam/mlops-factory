"""Per-case label rules: when a label is due, how labels look, how long inputs are kept (F01).

The data contracts state the label delay as text (`label.delay`); the rule below is the reading of
that text, bound to it: `rule_for` refuses (`RuleUnavailable`) when the contract's text is not the
text the rule was written for, or is `unknown`, so a changed contract never keeps an old delay
silently. Cohorts of such a case stay `unknown` (never mature).

Per case: the contract text (abridged, in English; the exact texts are the `_Reading` entries below),
the delay and its basis.

- fraud: "disclosed after 7 days by default; some labels do not arrive, corrections are injected";
  7 days; contract.
- forecast: "the demand of [t,t+1h) is final at t+1h"; 1 hour after the interval start; contract.
- recommendation: "final at the time of purchase"; 0 (the purchase is the label); contract.
- anomaly: "disclosed late on the virtual clock during replay (F01)"; 1 day; replay assumption (F01).
- vision: "disclosed late during replay (F01)"; 2 hours; replay assumption (F01).
- nlp: "disclosed late during replay (F01)"; 6 hours; replay assumption (F01).

The three replay delays are F01's fixed replay values, not a measured or a user's delay.

The cohort window (1 day) and the input retention (the contract's `retention_days`) complete the
rule. The minimum label coverage of a mature cohort is *not* here: it is a human decision
(`CoveragePolicy`, given explicitly by the caller; there is no default).
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

from mlops_factory.canonical import canonical_bytes
from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.caseids import CaseTable
from mlops_factory.contracts.base import Unknown

LabelKind = Literal["binary", "count", "class", "text_class", "basket"]
Basis = Literal["contract", "replay_assumption"]

DAY = timedelta(days=1)
STOCK_CODE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._ \-]{0,31}")
MAX_BASKET = 1000
# Upper bound of a count label (forecast: rentals per hour). Neither the data contract nor the data
# gives a range; this is F01's range check (two orders of magnitude above the public data's hourly
# maximum, far inside int64), not a claim about demand.
MAX_COUNT = 100_000


class RuleUnavailable(LookupError):
    """No label rule can be applied for the case (unknown case, unknown or changed contract text)."""


class InvalidLabel(ValueError):
    """The label does not have the case's form. The message names the expected form, never the value."""


@dataclass(frozen=True)
class LabelRule:
    case: str
    delay: timedelta
    basis: Basis
    contract_delay: str  # the data contract's label.delay text this rule reads
    kind: LabelKind
    source: str  # the contract's label.source (what a replay discloses as)
    window: timedelta = DAY  # cohort width (cohorts start at UTC midnight multiples)
    retention: timedelta | None = None  # input retention (contract retention_days); None: not limited
    classes: tuple[Any, ...] = ()  # binary / class / text_class domains
    positive: Any = None  # the positive value of a binary / text label

    def describe(self) -> str:
        return f"{self.case}: delay {self.delay} ({self.basis}), cohort window {self.window}"

    # ------------------------------------------------------------------ labels

    def expected(self) -> str:
        if self.kind == "basket":
            return f"a list of 1..{MAX_BASKET} item codes"
        if self.kind == "count":
            return f"an integer in 0..{MAX_COUNT}"
        return "one of " + ", ".join(repr(c) for c in self.classes)

    def normalize(self, label: Any) -> Any:
        """The label in its stored form (a Scalar). InvalidLabel when it has another form."""
        bad = InvalidLabel(f"the label is not a valid {self.case} label (expected {self.expected()})")
        if self.kind == "basket":
            if not isinstance(label, list) or not 1 <= len(label) <= MAX_BASKET:
                raise bad
            if not all(isinstance(x, str) and STOCK_CODE.fullmatch(x) for x in label):
                raise bad
            return canonical_bytes(sorted(set(label))).decode()
        if isinstance(label, bool) or label is None:
            raise bad
        if self.kind == "count":
            if not isinstance(label, int) or not 0 <= label <= MAX_COUNT:
                raise bad
            return int(label)
        if self.kind in ("binary", "class"):
            if not isinstance(label, int) or label not in self.classes:
                raise bad
            return int(label)
        if not isinstance(label, str) or label not in self.classes:
            raise bad
        return label

    def decode(self, stored: Any) -> Any:
        """A stored label back in its native form (a basket is a list again)."""
        if self.kind == "basket" and isinstance(stored, str):
            from mlops_factory.canonical import loads_strict

            value = loads_strict(stored)
            return list(value) if isinstance(value, list) else value
        return stored

    def numeric(self, stored: Any) -> Any:
        """The label as the evaluator's truth value (text classes -> 1 for the positive class)."""
        value = self.decode(stored)
        if self.kind == "text_class":
            return 1 if value == self.positive else 0
        return value


@dataclass(frozen=True)
class _Reading:
    text: str
    delay: timedelta
    basis: Basis
    kind: LabelKind
    classes: tuple[Any, ...] = ()
    positive: Any = None


# the contract text each rule reads (exact text of contracts/cases/<case>/data.yaml label.delay)
_READINGS_ROWS: dict[str, _Reading] = {
    "fraud_demo": _Reading(
        "既定7日後に開示。一部は未到着、訂正も注入", timedelta(days=7), "contract", "binary", (0, 1), 1
    ),
    "forecast_demo": _Reading(
        "[t,t+1h)の需要はt+1hに確定する（再生上の仮定）", timedelta(hours=1), "contract", "count"
    ),
    "recommendation_demo": _Reading("購入時点で確定（履歴再生）", timedelta(0), "contract", "basket"),
    "anomaly_demo": _Reading(
        "再生時に仮想時計で遅延開示（F01）", timedelta(days=1), "replay_assumption", "binary", (0, 1), 1
    ),
    "vision_demo": _Reading(
        "再生時に遅延開示（F01）", timedelta(hours=2), "replay_assumption", "class", tuple(range(10))
    ),
    "nlp_demo": _Reading(
        "再生時に遅延開示（F01）",
        timedelta(hours=6),
        "replay_assumption",
        "text_class",
        ("ham", "spam"),
        "spam",
    ),
}
# the other name of a built-in case answers too (V16, `caseids.CaseTable`)
READINGS: dict[str, _Reading] = CaseTable(_READINGS_ROWS)


def rule_from_contract(contract: Any) -> LabelRule:
    """The rule of a loaded `DataContract`; RuleUnavailable if its delay text is unknown or changed."""
    case = str(contract.case)
    reading = READINGS.get(case)
    if reading is None:
        raise RuleUnavailable(f"no label rule for case {case!r}")
    delay = contract.label.delay
    if isinstance(delay, Unknown):
        raise RuleUnavailable(f"{case}: the contract's label delay is unknown (owner {delay.owner.value})")
    if delay != reading.text:
        raise RuleUnavailable(
            f"{case}: the contract's label delay text changed since this rule was written; "
            "a new rule (and a new ADR) is needed before cohorts can mature"
        )
    retention = None
    if contract.retention_days is not None:
        retention = timedelta(days=int(contract.retention_days))
    return LabelRule(
        case=case,
        delay=reading.delay,
        basis=reading.basis,
        contract_delay=reading.text,
        kind=reading.kind,
        source=str(contract.label.source),
        retention=retention,
        classes=reading.classes,
        positive=reading.positive,
    )


def rule_for(root: Path, case: str) -> LabelRule:
    """The rule of `case` from the project's data contract (`contracts/cases/<case>/data.yaml`)."""
    from mlops_factory.contracts.contracts import DataContract
    from mlops_factory.contracts.registry import DocumentError, load_document

    if case not in CASES:
        raise RuleUnavailable(f"unknown case {case!r}")
    try:
        doc = load_document(Path(root) / "contracts" / "cases" / case / "data.yaml", expect=DataContract)
    except (OSError, DocumentError) as exc:
        raise RuleUnavailable(f"{case}: the data contract cannot be read ({type(exc).__name__})") from None
    return rule_from_contract(doc)


@dataclass(frozen=True)
class CoveragePolicy:
    """When a due cohort is mature: at least `min_coverage` of its predictions carry an observed
    label, and at least `min_labels` of them. A human decision (data / evaluation owner); callers
    pass it explicitly. Values used in replays and tests are synthetic, not a user's assumption."""

    min_coverage: float
    min_labels: int = 1

    def __post_init__(self) -> None:
        if not (math.isfinite(self.min_coverage) and 0.0 < self.min_coverage <= 1.0):
            raise ValueError("min_coverage must be in (0, 1]")
        if self.min_labels < 1:
            raise ValueError("min_labels must be >= 1")


def cases() -> Sequence[str]:
    return tuple(READINGS)
