"""Types shared by the explanation report and the online explanation record (E01, E04; moved here by P05).

`explain.contracts` defines the explanation documents; `serving.explain` defines the audit record of an
online explanation. Both use a finite float and the reference of a method. Those two types live in the
kernel so that `serving.explain` can declare its record without importing `explain` when it is imported
(an import-time cycle between `serving` and `explain`, ADR-0079). `explain.contracts` re-exports the SAME
objects: the schemas, the `factory.explanation.report/v1` model and every existing import are unchanged.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import Field

from mlops_factory.contracts.base import FactoryModel, Identifier, NonEmptyStr

FiniteFloat = Annotated[float, Field(allow_inf_nan=False)]


class MethodRef(FactoryModel):
    """One method used, with the parameters that determine its numbers."""

    name: Identifier
    version: NonEmptyStr
    params: dict[Identifier, int | float | str] = {}


__all__ = ["FiniteFloat", "MethodRef"]
