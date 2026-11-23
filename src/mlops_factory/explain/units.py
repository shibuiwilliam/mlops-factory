"""Explanation units: named ways to replace part of a request with a reference value (E01).

A unit is defined on the case's *request* (`interfaces/cases.py`), never on a model's internal features,
so every model of a case (baseline and comparison) is explained in the same terms and the explainer
does not depend on the candidate author's code.

Coalitions are integers: bit `i` set means unit `i` keeps the request's own value, bit `i` clear means
unit `i` is replaced by its reference. `full(k) = 2**k - 1` is the request itself, `0` is the request
with every unit replaced.

`UnitSet` is the protocol every case implements (E02 adds the five M3 cases):

- `name`: versioned identifier of the unit definition (`anomaly-inputs/1`); a change is a new version;
- `units(request)`: the unit names present in this request (fixed sets ignore the request; a set such
  as "the words of this text" depends on it);
- `compose(request, present)`: a new request with the units outside `present` replaced;
- `references()`: the reference of every unit, for reports (aggregates or rules only);
- `definition()`: canonical JSON of the whole definition; its digest is the report's `units`.

`TransplantUnits` adds `transplant(request, donor, unit)` (the unit's part taken from another request),
which permutation importance needs. `FieldUnits` implements both for units that are request fields.

`VariableUnits` (E02) is a unit set whose units depend on the request (the words of a text, the latest
baskets of a history). It is used for local explanations only (global methods need one fixed unit
list, `same_units`): `references_for(request)` gives that request's references (positional names such
as `word_03`, never the word itself) and `truncation_note(request)` says when part of the request is
not a unit (e.g. words after the 64th), so the local explanation is marked as truncated.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from mlops_factory.canonical import canonical_bytes, digest_json
from mlops_factory.explain.contracts import UnitReference


class UnitError(ValueError):
    """A unit set is malformed or does not fit a request."""


def full(k: int) -> int:
    return (1 << k) - 1


def request_digest(request: Mapping[str, Any]) -> str:
    """Digest of a (validated) request; explanations record this instead of the payload."""
    return digest_json(dict(request))


@runtime_checkable
class UnitSet(Protocol):
    @property
    def name(self) -> str: ...

    def units(self, request: Mapping[str, Any]) -> tuple[str, ...]: ...

    def compose(self, request: Mapping[str, Any], present: int) -> dict[str, Any]: ...

    def references(self) -> tuple[UnitReference, ...]: ...

    def definition(self) -> dict[str, Any]: ...


@runtime_checkable
class TransplantUnits(UnitSet, Protocol):
    def transplant(
        self, request: Mapping[str, Any], donor: Mapping[str, Any], unit: int
    ) -> dict[str, Any]: ...


@runtime_checkable
class VariableUnits(UnitSet, Protocol):
    def references_for(self, request: Mapping[str, Any]) -> tuple[UnitReference, ...]: ...

    def truncation_note(self, request: Mapping[str, Any]) -> str | None: ...


def references_of(units: UnitSet, request: Mapping[str, Any]) -> tuple[UnitReference, ...]:
    """The references of the units of `request` (fixed sets: `references()`)."""
    if isinstance(units, VariableUnits):
        return units.references_for(request)
    return units.references()


def truncation_of(units: UnitSet, request: Mapping[str, Any]) -> str | None:
    if isinstance(units, VariableUnits):
        return units.truncation_note(request)
    return None


def inert_units(units: UnitSet, request: Mapping[str, Any]) -> frozenset[int]:
    """Units whose replacement leaves this request unchanged (canonical JSON): nothing to replace, e.g. an
    empty history, a token class without words, a patch that is background already, a value equal to its
    reference. The unit sets of the explainer replace disjoint parts of a request, so such a unit changes
    no coalition: its contribution is 0 for every predictor."""
    k = len(units.units(request))
    whole = full(k)
    base = canonical_bytes(units.compose(request, whole))
    return frozenset(i for i in range(k) if canonical_bytes(units.compose(request, whole ^ (1 << i))) == base)


def units_digest(units: UnitSet) -> str:
    return digest_json(units.definition())


@dataclass(frozen=True)
class FieldUnit:
    """One unit made of request fields, each replaced by a fixed reference value."""

    name: str
    fields: tuple[str, ...]
    reference: Mapping[str, Any]
    rule: str
    """How the reference was chosen, e.g. "dev median"."""

    def __post_init__(self) -> None:
        if not self.name or not self.fields:
            raise UnitError("a field unit needs a name and at least one field")
        if set(self.reference) != set(self.fields):
            raise UnitError(f"unit {self.name!r}: the reference must give exactly one value per field")
        canonical_bytes(dict(self.reference))  # finite JSON values only (raises CanonicalError)


@dataclass(frozen=True)
class FieldUnits:
    """Units that are disjoint sets of request fields (anomaly: one unit per input)."""

    set_name: str
    members: tuple[FieldUnit, ...]
    _names: tuple[str, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not self.members:
            raise UnitError("a unit set needs at least one unit")
        names = tuple(u.name for u in self.members)
        if len(set(names)) != len(names):
            raise UnitError(f"duplicate unit names in {self.set_name}")
        seen: set[str] = set()
        for u in self.members:
            overlap = seen & set(u.fields)
            if overlap:
                raise UnitError(f"fields {sorted(overlap)} belong to more than one unit")
            seen |= set(u.fields)
        object.__setattr__(self, "_names", names)

    @property
    def name(self) -> str:
        return self.set_name

    @property
    def names(self) -> tuple[str, ...]:
        return self._names

    def _check(self, request: Mapping[str, Any]) -> None:
        missing = sorted({f for u in self.members for f in u.fields} - set(request))
        if missing:
            raise UnitError(f"request lacks the unit fields {missing}")

    def units(self, request: Mapping[str, Any]) -> tuple[str, ...]:
        self._check(request)
        return self._names

    def compose(self, request: Mapping[str, Any], present: int) -> dict[str, Any]:
        self._check(request)
        out = dict(request)
        for i, u in enumerate(self.members):
            if not (present >> i) & 1:
                out.update(u.reference)
        return out

    def transplant(self, request: Mapping[str, Any], donor: Mapping[str, Any], unit: int) -> dict[str, Any]:
        self._check(request)
        self._check(donor)
        out = dict(request)
        for f in self.members[unit].fields:
            out[f] = donor[f]
        return out

    def reference_request(self) -> dict[str, Any]:
        """The request made of reference values only (field units cover the whole request)."""
        out: dict[str, Any] = {}
        for u in self.members:
            out.update(u.reference)
        return out

    def references(self) -> tuple[UnitReference, ...]:
        return tuple(
            UnitReference(
                unit=u.name,
                rule=u.rule,
                value=u.reference[u.fields[0]] if len(u.fields) == 1 else dict(u.reference),
            )
            for u in self.members
        )

    def definition(self) -> dict[str, Any]:
        return {
            "unit_set": self.set_name,
            "kind": "field_units",
            "units": [
                {"name": u.name, "fields": list(u.fields), "reference": dict(u.reference), "rule": u.rule}
                for u in self.members
            ],
        }


def same_units(units: UnitSet, requests: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    """The unit names shared by every request (global methods need one fixed unit list)."""
    if not requests:
        raise UnitError("no requests")
    names = units.units(requests[0])
    for r in requests[1:]:
        if units.units(r) != names:
            raise UnitError(f"{units.name}: requests have different units; a global method needs fixed units")
    return names
