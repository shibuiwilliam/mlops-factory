"""Builders shared by the read models: measures, rows and the sources they name (Y02).

Two kinds of values reach the API:

* the dashboard's (`obs.dashboard.model.Value`, `Row`, `Source`): converted here, never recomputed.
  The dashboard's state other than `measured` becomes `not_measured` with the dashboard's state as
  the `reason`, so the two never disagree;
* the values this package reads itself (a job, a permit, a candidate document): built with the
  dashboard's own `measured`/`missing` constructors and a `SourceBook`, so that they follow the same
  rule (a value that is not measured has no number) and name their sources the same way.

Every string that leaves this module is checked against a closed vocabulary (`vocab`): a note is one of
a fixed registry of phrases (or the marker of its bytes), a dimension value is a word of that
dimension's vocabulary or an identifier of its known shape, a string value belongs to its metric's
vocabulary. Anything else is replaced by the marker `text-sha256:<16 hex>` of its UTF-8 bytes: a person
or a client can write a sentence, a URL, a token or `spam` into a ledger column, but the console shows
only its marker.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from mlops_factory.obs.dashboard.model import (
    FAMILY,
    TEXT_DIGEST,
    Dashboard,
    Source,
    SourceBook,
    Value,
    measured,
    missing,
)
from mlops_factory.obs.dashboard.model import Row as DashRow

from . import vocab
from .models import (
    LedgerInfo,
    Measure,
    Reason,
    Row,
    SourceItem,
)

_PROBLEM_CODES = ("ledger_missing", "ledger_too_large", "ledger_busy", "ledger_unreadable", "section_failed")
_LEDGER_PROBLEMS = ("ledger_missing", "ledger_too_large", "ledger_busy", "ledger_unreadable")
_UNIT = re.compile(r"[a-z][a-z0-9_]{0,63}")
_TABLE = re.compile(r"[a-z][a-z0-9_]{0,63}")
# dimensions that hold a time of the snapshot: left out of a row's id (the id must not change on refresh)
VOLATILE_DIMENSIONS = frozenset({"watermark"})
_NOTE_SET = frozenset(vocab.NOTE_PHRASES)


def utcnow() -> datetime:
    return datetime.now(UTC)


def marker(text: object) -> str:
    """The marker of a string that is not shown: `text-sha256:<16 hex of its UTF-8 bytes>`."""
    return TEXT_DIGEST + hashlib.sha256(str(text).encode("utf-8", "surrogatepass")).hexdigest()[:16]


# ----------------------------------------------------------------------------- closed vocabularies


def note_of(note: str | None) -> str | None:
    """A note of the fixed registry (a templated dashboard note maps to its fixed phrase), else a marker."""
    if note is None:
        return None
    if note in _NOTE_SET or vocab.TEXT_MARKER.fullmatch(note):
        return note
    for rx, phrase in vocab.NOTE_TEMPLATES:
        if rx.fullmatch(note):
            return phrase
    return marker(note)


def _is(rx_list: Iterable[re.Pattern[str]], text: str) -> bool:
    return any(rx.fullmatch(text) is not None for rx in rx_list)


def dim_value(name: str, raw: object) -> str | None:
    """A dimension value: a word of its vocabulary or an identifier of its shape; else its marker."""
    if raw is None:
        return None
    text = str(raw)
    if vocab.TEXT_MARKER.fullmatch(text):
        return text
    if name in vocab.DIM_ALWAYS_MARKER:
        return marker(text)
    words = vocab.DIM_VOCAB.get(name)
    if words is not None and text in words:
        return text
    shapes = vocab.DIM_SHAPES.get(name)
    if shapes is not None and _is(shapes, text):
        return text
    return marker(text)


def dims_of(dims: Mapping[str, object]) -> dict[str, str | None]:
    """The dimensions of a row: only the names of the registry, each value through its vocabulary."""
    return {k: dim_value(k, v) for k, v in dims.items() if k in vocab.DIM_NAMES}


def value_text(metric: str, raw: str) -> str:
    """The string value of a metric: a word of the metric's vocabulary, a shaped identifier, a model
    name (strict, never secret-shaped); anything else is a marker."""
    if vocab.TEXT_MARKER.fullmatch(raw):
        return raw
    words = vocab.VALUE_VOCAB.get(metric)
    if words is not None:
        return raw if raw in words else marker(raw)
    shapes = vocab.SHAPED_METRICS.get(metric)
    if shapes is not None:
        return raw if _is(shapes, raw) else marker(raw)
    if metric in vocab.NAME_METRICS:
        return raw if vocab.is_name(raw) else marker(raw)
    return marker(raw)


def registered_name(raw: str | None, registered: Iterable[str] | None) -> str | None:
    """An actor id shown only when the actor registry lists it and it is a strict name; else a marker."""
    if raw is None:
        return None
    if registered is not None and raw in set(registered) and vocab.is_name(raw):
        return raw
    return marker(raw)


# ----------------------------------------------------------------------------- sources


class Sources:
    """The sources one response names: the dashboard's (by id) and this package's own."""

    def __init__(self, dash: Dashboard | None = None) -> None:
        self.book = SourceBook()
        self._dash: dict[str, Source] = {s.id: s for s in (dash.sources if dash else [])}
        self._used: dict[str, Source] = {}

    def use(self, ids: Iterable[str]) -> None:
        for sid in ids:
            found = self._dash.get(sid)
            if found is None:
                try:
                    found = self.book.get(sid)
                except KeyError:
                    continue
            self._used.setdefault(sid, found)

    def items(self) -> list[SourceItem]:
        return [source_item(s) for s in self._used.values()]


def dash_source(src: Sources) -> str:
    """The source id that stands for the dashboard read model itself (a list's total, a profile)."""
    sid = src.book.file(
        "obs.dashboard.collect.build", None, kind="document", note="dashboard read model (O01)"
    )
    src.use([sid])
    return sid


def source_item(s: Source) -> SourceItem:
    body = s.body()
    seq = body["seq"]
    where: dict[str, Any] = {}
    for k, v in body["where"].items():
        if k not in vocab.DIM_NAMES:
            continue
        where[str(k)] = dim_value(str(k), v) if isinstance(v, str) else v
    digest = s.digest
    return SourceItem(
        id=s.id,  # type: ignore[arg-type]
        kind=s.kind,
        table=s.table if s.table and _TABLE.fullmatch(s.table) else None,
        where=where,
        seq_first=None if not seq else int(seq[0]),
        seq_last=None if not seq else int(seq[1]),
        row_count=s.rows,
        path=s.path if s.path and vocab.path_ok(s.path) else None,
        digest=None
        if digest is None
        else (
            digest
            if vocab.DIGEST.fullmatch(digest) or vocab.TEXT_MARKER.fullmatch(digest)
            else marker(digest)
        ),
        present=s.present,
        note=note_of(s.note),
    )


# ----------------------------------------------------------------------------- measures


def _unit(unit: str) -> str:
    return unit if _UNIT.fullmatch(unit) else "unit"


def measure_of(v: Value, src: Sources) -> Measure:
    """The API form of a dashboard value (or one built with `measured`/`missing`)."""
    src.use(v.sources)
    d = v.as_dict()
    is_measured = v.state == "measured"
    reason: Reason | None = None
    if not is_measured:
        reason = v.state  # type: ignore[assignment]  # the dashboard's own reason (not_arrived ...)
    value = d["value"]
    if isinstance(value, str):
        value = value_text(v.metric, value)
    return Measure(
        metric=v.metric,  # type: ignore[arg-type]
        state="measured" if is_measured else "not_measured",
        reason=reason,
        value=value,
        unit=_unit(v.unit),
        n=v.n,
        simulated=v.simulated,
        estimated=v.estimated,
        note=note_of(d["note"]),
        source_ids=list(v.sources),
    )


def refused_measure(
    metric: str,
    reason: Reason,
    unit: str,
    source_ids: Sequence[str],
    *,
    note: str | None = None,
    src: Sources | None = None,
) -> Measure:
    """A value the console refuses to show (its evidence does not verify or cannot be read)."""
    if src is not None:
        src.use(source_ids)
    return Measure(
        metric=metric,  # type: ignore[arg-type]
        state="refused",
        reason=reason,
        value=None,
        unit=_unit(unit),
        note=note_of(note),
        source_ids=list(source_ids),
    )


def measured_value(
    metric: str,
    value: float | int | str,
    unit: str,
    source_ids: Sequence[str],
    src: Sources,
    *,
    n: int | None = None,
    note: str | None = None,
) -> Measure:
    return measure_of(measured(metric, value, unit, source_ids, n=n, note=note), src)


def missing_value(
    metric: str,
    reason: Reason,
    unit: str,
    source_ids: Sequence[str],
    src: Sources,
    *,
    n: int | None = None,
    note: str | None = None,
) -> Measure:
    """A value that is not there: `not_measured` with the reason (never 0, never empty)."""
    src.use(source_ids)
    return Measure(
        metric=metric,  # type: ignore[arg-type]
        state="not_measured",
        reason=reason,
        value=None,
        unit=_unit(unit),
        n=n,
        note=note_of(note),
        source_ids=list(source_ids),
    )


def count_measure(
    metric: str, count: int | None, source_ids: Sequence[str], src: Sources, *, reason: Reason = "unavailable"
) -> Measure:
    """A count (also 0, which is a measured fact) or, when the source could not be read, no number."""
    if count is None:
        return missing_value(metric, reason, "count", source_ids, src)
    return measured_value(metric, int(count), "count", source_ids, src)


# ----------------------------------------------------------------------------- rows


def row_id(section: str, provenance: str, dims: Mapping[str, str | None]) -> str:
    """A row id from its section, provenance and dimensions (the volatile ones left out): stable across
    dashboard rebuilds, so it can be an ETag."""
    stable = sorted((k, v) for k, v in dims.items() if k not in VOLATILE_DIMENSIONS)
    body = json.dumps([section, provenance, stable], sort_keys=True)
    return "row-" + hashlib.sha256(body.encode()).hexdigest()[:12]


def own_row(
    section: str,
    family: str,
    dims: Mapping[str, object],
    values: Sequence[Measure],
    *,
    provenance: str = "live",
) -> Row:
    clean = dims_of(dims)
    return Row(
        id=row_id(section, provenance, clean),  # type: ignore[arg-type]
        section=section,  # type: ignore[arg-type]
        family=family,  # type: ignore[arg-type]
        provenance=provenance,  # type: ignore[arg-type]
        dimensions=clean,  # type: ignore[arg-type]
        values=list(values),
    )


def dash_row(r: DashRow, src: Sources) -> Row:
    """The API form of a dashboard row: same section, provenance, labels and values (a stable id)."""
    d = r.as_dict()
    clean = dims_of(d["labels"])
    return Row(
        id=row_id(d["section"], d["provenance"], clean),  # type: ignore[arg-type]
        section=d["section"],
        family=d["family"],
        provenance=d["provenance"],
        dimensions=clean,  # type: ignore[arg-type]
        values=[measure_of(v, src) for v in r.values],
    )


def dash_rows(dash: Dashboard, sections: Sequence[str], src: Sources) -> list[Row]:
    return [dash_row(r, src) for r in dash.rows if r.section in sections]


def family_of(section: str) -> str:
    return FAMILY[section]


# ----------------------------------------------------------------------------- dashboard facts


def problem_codes(problems: Iterable[str]) -> list[str]:
    out: list[str] = []
    for p in problems:
        code = str(p).split(":", 1)[0].strip()
        out.append(code if code in _PROBLEM_CODES else "other")
    return out


def ledger_info(dash: Dashboard) -> LedgerInfo:
    snap = dash.snapshot
    problem = snap.get("problem")
    code: str | None = None
    if problem:
        head = str(problem).split(":", 1)[0].strip()
        code = head if head in _LEDGER_PROBLEMS else "other"
    taken = snap.get("taken_at")
    profile = snap.get("profile")
    return LedgerInfo(
        present=bool(snap.get("present")),
        taken_at=datetime.fromisoformat(str(taken)) if taken else None,
        problem_code=code,  # type: ignore[arg-type]
        size_bytes=snap.get("bytes"),
        profile=profile if profile in ("lite", "standard", "extended") else None,
    )


def parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


__all__ = [
    "Sources",
    "count_measure",
    "dash_row",
    "dash_rows",
    "dash_source",
    "dim_value",
    "dims_of",
    "ledger_info",
    "marker",
    "measure_of",
    "measured",
    "measured_value",
    "missing",
    "missing_value",
    "note_of",
    "own_row",
    "problem_codes",
    "refused_measure",
    "registered_name",
    "row_id",
    "source_item",
    "value_text",
]
