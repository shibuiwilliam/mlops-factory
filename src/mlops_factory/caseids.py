"""The built-in cases and the one table of their names (M20, V13; ADR-0086).

Today the six built-in cases are called `anomaly`, `fraud`, `forecast`, `recommendation`, `vision` and
`nlp`. ADR-0086 renames them to `<case>_demo` in steps. This module is the single place that knows both
names and the mapping between them, so that the later steps (the evaluator's holdout identity, the new
contracts, the switch of the packages and pipelines, the user surfaces) change one switch instead of
hunting literals.

**Nothing changes yet.** `ACTIVE_NAMING` is `"legacy"`, so every id this module hands out is still the old
name and every lookup built on it returns exactly the value the old literal gave. V16 flips `ACTIVE_NAMING`
to `"demo"`.

Three kinds of name, kept apart:

- the *legacy* name (`fraud`): what records written so far contain, and what the holdout identity of a demo
  case is computed from (ADR-0086 decision 2: the holdout count carries over). Reserved for reading old
  records and for that identity; after the switch it is refused as new input, with a hint naming the new id;
- the *demo* name (`fraud_demo`): the planned id;
- the *active* id: the one of the two that the system uses now (`ACTIVE_NAMING` picks the kind).

Lookups are exact: no trimming, no case folding, no path handling. Anything that is not one of the twelve
names is unknown and raises `CaseIdError` (a `ValueError`); a name is never turned into a path here.

This module imports nothing from the package, so protected code and contracts may import it later.

`ACTIVE_NAMING` is read when a module is imported (for example the explain modules' `CASE` constants and every
tuple built from `active_case_ids()` at import time are frozen then). So only a fresh interpreter honours a
flip, and tests must not monkeypatch it: pass `naming=` to the functions to examine the other naming. A
`naming` argument that is not exactly `"legacy"` or `"demo"` (None means the active one) raises `CaseIdError`.

V16 flip checklist. Changing `ACTIVE_NAMING` alone breaks things on purpose (`tests/unit/test_v13_case_ids.py`
compares the pieces below with this table and fails until they agree). These change together:

- `contracts.base.CASES` and the `CaseId` literal (through the new v2 contracts of V15; v1 stays as written);
- `testing/m3.py`: `MODELS`, `_fraud_acceptance`, `_fraud_dev`, the score-field dicts and `"fraud"` literals;
- the console `CaseName` literal (`console/readmodels/models.py`) and the TypeScript lists of `console/src`;
- the explain data file names (`dd.dev_file(CASE)`) and `require_case`;
- the `case` values of manifests and candidates, and the keys of the per-case dicts (`abtest/plan.py`,
  `monitoring/scenarios`, `data/cases.py`, `data/eda.py`, `labeling`, `pipelines/runner.py`);
- `bench/slo.py` `INITIAL_SLO` keys against the case values of the manifests they judge;
- the directories `cases/<id>`, `contracts/cases/<id>`, `pipelines/<id>` and their registration;
- the callers of `holdout_identity` in `evaluation/intake.py` (`acceptance.py`, `recheck.py`,
  `isolation/evaluate.py`), which must pass `holdout_case(case)` so the holdout keeps its old identity.
"""

from __future__ import annotations

from typing import Final, Literal

__all__ = [
    "ACTIVE_NAMING",
    "DEMO_SUFFIX",
    "CaseIdError",
    "Naming",
    "active",
    "active_case_ids",
    "all_known_names",
    "canonical",
    "default_case",
    "holdout_case",
    "is_legacy_name",
    "known_case_ids",
    "legacy_name",
    "legacy_names",
    "neural_cases",
    "parse_input",
    "rejection_hint",
    "tabular_cases",
]

Naming = Literal["legacy", "demo"]

DEMO_SUFFIX: Final = "_demo"

# Every consumer reads this one constant (through `active`). V16 flips it to "demo".
ACTIVE_NAMING: Final[Naming] = "legacy"

# The six built-in cases in the order of the contract v1 enumeration (`contracts.base.CASES`). These are the
# legacy names; the demo name of each is derived (`<case>_demo`), so the table cannot disagree with itself.
_LEGACY: Final[tuple[str, ...]] = ("anomaly", "fraud", "forecast", "recommendation", "vision", "nlp")
_DEMO: Final[tuple[str, ...]] = tuple(f"{c}{DEMO_SUFFIX}" for c in _LEGACY)
_TO_LEGACY: Final[dict[str, str]] = {**{c: c for c in _LEGACY}, **dict(zip(_DEMO, _LEGACY, strict=True))}

# Groups some code keeps as a literal list (stored as legacy names; read them through the functions below).
_NEURAL: Final[tuple[str, ...]] = (
    "vision",
    "nlp",
)  # served and measured with the heavier (torch) latency budget
_TABULAR: Final[tuple[str, ...]] = tuple(c for c in _LEGACY if c not in _NEURAL)


class CaseIdError(ValueError):
    """The name is not a built-in case id, or it is an old name used as new input (the message says which)."""


def _legacy_of(case_id: object) -> str:
    if not isinstance(case_id, str) or case_id not in _TO_LEGACY:
        raise CaseIdError(f"unknown case id {case_id!r}; the cases are {list(known_case_ids())}")
    return _TO_LEGACY[case_id]


def _naming(naming: object) -> Naming:
    """`naming` (None means the active one), checked: exactly "legacy" or "demo", never anything else."""
    mode = ACTIVE_NAMING if naming is None else naming
    if not isinstance(mode, str) or mode not in ("legacy", "demo"):
        raise CaseIdError(f"naming must be exactly 'legacy' or 'demo', not {mode!r}")
    return mode


def legacy_names() -> tuple[str, ...]:
    """The six old names, in the order of the v1 enumeration."""
    return _LEGACY


def all_known_names() -> frozenset[str]:
    """Every name this module recognizes: the six old names and the six demo names."""
    return frozenset(_TO_LEGACY)


def active(case_id: str, *, naming: Naming | None = None) -> str:
    """The id of the case under the active naming (`naming` overrides it, for tests of the other naming).

    Accepts either name of the case, so a caller that holds an old record's name gets the id used now.
    """
    legacy = _legacy_of(case_id)
    return legacy if _naming(naming) == "legacy" else f"{legacy}{DEMO_SUFFIX}"


def active_case_ids(*, naming: Naming | None = None) -> tuple[str, ...]:
    """The six ids in use, in the order of the v1 enumeration."""
    return tuple(active(c, naming=naming) for c in _LEGACY)


def known_case_ids() -> tuple[str, ...]:
    """The case ids in use now (what a case argument may be). Same as `active_case_ids()`."""
    return active_case_ids()


def canonical(case_id: str) -> str:
    """The planned permanent id (`<case>_demo`) of a case, given either of its names."""
    return f"{_legacy_of(case_id)}{DEMO_SUFFIX}"


def legacy_name(case_id: str) -> str:
    """The old name of a case, given either of its names."""
    return _legacy_of(case_id)


def is_legacy_name(name: object) -> bool:
    """True for exactly the six old names (`fraud`), false for the demo names and anything else."""
    return isinstance(name, str) and name in _LEGACY


def holdout_case(case_id: str) -> str:
    """The case name the holdout identity is computed from: the OLD name, for either name (ADR-0086 D2).

    Renaming a case must not restart the count of candidates accepted on the same holdout, so the demo
    case keeps the name its holdout was identified by. A name that is not one of the twelve built-in
    names (a future user-defined case, a typo) raises `CaseIdError`; the caller decides what such a case
    uses.
    """
    return _legacy_of(case_id)


def rejection_hint(name: str, *, naming: Naming | None = None) -> str | None:
    """A hint naming the new id when `name` is an old name that new input may no longer use, else None.

    Under today's naming (`legacy`) old names are the active ids and nothing is rejected: the result is
    None. Under `demo` an old name is reserved for reading old records: the hint names the `<case>_demo` id.
    """
    if _naming(naming) == "demo" and is_legacy_name(name):
        return f"{name!r} is the old name of this case; use {canonical(name)!r}"
    return None


def parse_input(name: object, *, naming: Naming | None = None) -> str:
    """The active id for a case name given as new input; refuse what the active naming does not accept.

    Under `legacy` the old names are accepted (as today). Under `demo` only the `<case>_demo` names are, and
    an old name is refused with a hint naming the new id. Unknown names (empty, other case, path
    separators, unicode look-alikes) are refused.
    """
    mode = _naming(naming)
    if isinstance(name, str):
        hint = rejection_hint(name, naming=mode)
        if hint is not None:
            raise CaseIdError(hint)
        if mode == "legacy" and name in _DEMO:
            raise CaseIdError(
                f"{name!r} is not in use yet; the cases are {list(active_case_ids(naming=mode))}"
            )
    if not isinstance(name, str) or name not in _TO_LEGACY:
        raise CaseIdError(f"unknown case id {name!r}; the cases are {list(active_case_ids(naming=mode))}")
    return active(name, naming=mode)


def default_case() -> str:
    """The case the CLI uses when none is given (`anomaly` under today's naming)."""
    return active("anomaly")


def tabular_cases(*, naming: Naming | None = None) -> tuple[str, ...]:
    """The cases served under the tabular latency budget, in v1 order."""
    return tuple(active(c, naming=naming) for c in _TABULAR)


def neural_cases(*, naming: Naming | None = None) -> tuple[str, ...]:
    """The cases that need the torch stack and the heavier latency budget (`vision`, `nlp`), in v1 order."""
    return tuple(active(c, naming=naming) for c in _NEURAL)
