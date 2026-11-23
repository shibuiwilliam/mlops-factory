"""What the dashboard shows: values that say what they are, and the sources they come from (O01).

A `Value` is one displayed number or verdict. Its `state` says whether it was measured and, when it
was not, why - a value that is not `measured` has no number, so an unknown or missing value can never
be shown as 0 or as a healthy reading:

| state | meaning |
|---|---|
| `measured` | computed from the named sources (with `n`, the observations behind it) |
| `not_measured` | the source exists but holds nothing to measure (no request, no report, no job) |
| `not_arrived` | the predictions exist but their labels (or outcomes) have not arrived |
| `immature` | labels are not due yet (the cohort's label delay has not passed) |
| `insufficient` | due, but the label coverage is below the coverage policy |
| `unknown` | recorded as unknown (an unknown cost, no label rule, an undefined metric, no decision) |
| `unavailable` | the source is missing or unreadable (a table an older ledger lacks, a missing file) |

Rows have a provenance: `live`, `simulated` (a positive replay or simulation marker) or `mixed` (a
label cohort holding both). Only a positive marker makes a record simulated; everything else is live.

Every value names at least one `Source` (a ledger table with its filter and seq range, a ledger
event with its hash, a stored document or file with its digest); a source that was looked for and not
found is listed too (`present=False`). Values derived from replayed or synthetic records are marked
`simulated` and are kept in their own rows, never merged into live figures; estimates (Claude cost)
are marked `estimated`.

Strings shown or exported are identifiers, codes, digests, paths and generated phrases. Anything
read from a record that does not look like an identifier (free text a person or client wrote) is
replaced by `text-sha256:<16 hex>` (`safe_text`); labels, inputs, outputs, subject ids and
outcome values are never read into a value.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

SCHEMA = "factory.obs.dashboard/v1"
TRACE_SCHEMA = "factory.obs.trace/v1"

State = Literal[
    "measured", "not_measured", "not_arrived", "immature", "insufficient", "unknown", "unavailable"
]
STATES: tuple[State, ...] = (
    "measured",
    "not_measured",
    "not_arrived",
    "immature",
    "insufficient",
    "unknown",
    "unavailable",
)
STATE_LABELS: dict[str, str] = {
    "measured": "計測値",
    "not_measured": "未計測 (not measured)",
    "not_arrived": "未到着 (not arrived)",
    "immature": "未成熟 (immature)",
    "insufficient": "被覆不足 (insufficient coverage)",
    "unknown": "不明 (unknown)",
    "unavailable": "取得不能 (unavailable)",
}
Provenance = Literal["live", "simulated", "mixed"]
PROVENANCES: tuple[str, ...] = ("live", "simulated", "mixed")
SourceKind = Literal["ledger_rows", "ledger_event", "ledger_table", "file", "document", "directory"]

_IDENT = re.compile(r"[A-Za-z0-9._][A-Za-z0-9._:/@+\-]{0,255}")
_SECRETISH = re.compile(r"(?i)(secret|passw|api[_-]?key|bearer|private[_-]?key)")
TEXT_DIGEST = "text-sha256:"


def safe_text(value: object) -> str | None:
    """An identifier-shaped string as is; anything else (free text, whitespace, markup, a secret-looking
    word) as `text-sha256:<16 hex>` of its UTF-8 bytes. None stays None."""
    if value is None:
        return None
    text = str(value)
    if _IDENT.fullmatch(text) and not _SECRETISH.search(text):
        return text
    return TEXT_DIGEST + hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:16]


def _scalar(v: object) -> str | int | float | bool | None:
    if v is None or isinstance(v, bool | int):
        return v  # type: ignore[return-value]
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    return safe_text(v)


@dataclass(frozen=True)
class Source:
    """Where a value comes from. `id` is derived from the content, so the same source is listed once."""

    kind: SourceKind
    table: str | None = None
    where: tuple[tuple[str, str | int | float | bool | None], ...] = ()
    seq: tuple[int, int] | None = None
    rows: int | None = None
    path: str | None = None
    digest: str | None = None
    present: bool = True
    note: str | None = None

    @property
    def id(self) -> str:
        body = json.dumps(self.body(), sort_keys=True, separators=(",", ":"))
        return "src-" + hashlib.sha256(body.encode()).hexdigest()[:12]

    def body(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "table": self.table,
            "where": {k: _scalar(v) for k, v in self.where},
            "seq": list(self.seq) if self.seq else None,
            "rows": self.rows,
            "path": self.path,
            "digest": self.digest,
            "present": self.present,
            "note": self.note,
        }

    def as_dict(self) -> dict[str, Any]:
        return {"id": self.id, **self.body()}


class SourceBook:
    """The sources of one dashboard, in first-use order."""

    def __init__(self) -> None:
        self._by_id: dict[str, Source] = {}

    def add(self, src: Source) -> str:
        sid = src.id
        self._by_id.setdefault(sid, src)
        return sid

    def rows(
        self,
        table: str,
        where: Mapping[str, str | int | float | bool | None] | None = None,
        *,
        seq: tuple[int, int] | None = None,
        rows: int | None = None,
        note: str | None = None,
    ) -> str:
        items = tuple(sorted((k, _scalar(v)) for k, v in (where or {}).items()))
        return self.add(Source("ledger_rows", table=table, where=items, seq=seq, rows=rows, note=note))

    def table(self, table: str, *, present: bool, note: str | None = None) -> str:
        return self.add(Source("ledger_table", table=table, present=present, note=note))

    def event(self, seq: int, digest: str | None, *, note: str | None = None) -> str:
        return self.add(Source("ledger_event", table="events", seq=(seq, seq), digest=digest, note=note))

    def file(
        self,
        path: str,
        digest: str | None,
        *,
        present: bool = True,
        note: str | None = None,
        kind: SourceKind = "file",
    ) -> str:
        return self.add(Source(kind, path=path, digest=digest, present=present, note=note))

    def get(self, sid: str) -> Source:
        return self._by_id[sid]

    def all(self) -> list[Source]:
        return list(self._by_id.values())


@dataclass(frozen=True)
class Value:
    """One displayed value (see the module docstring). `value` is set only when `state` is `measured`."""

    metric: str
    state: State
    value: float | int | str | None
    unit: str
    sources: tuple[str, ...]
    n: int | None = None
    simulated: bool = False
    estimated: bool = False
    note: str | None = None

    def __post_init__(self) -> None:
        if self.state not in STATES:
            raise ValueError(f"unknown state {self.state!r}")
        if (self.state == "measured") != (self.value is not None):
            raise ValueError(f"{self.metric}: a value is given exactly when it is measured")
        if isinstance(self.value, float) and not math.isfinite(self.value):
            raise ValueError(f"{self.metric}: a measured value is finite")
        if not self.sources:
            raise ValueError(f"{self.metric}: every value names its sources")

    def as_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "state": self.state,
            "value": self.value if not isinstance(self.value, str) else safe_text(self.value),
            "unit": self.unit,
            "n": self.n,
            "simulated": self.simulated,
            "estimated": self.estimated,
            "note": safe_note(self.note),
            "sources": list(self.sources),
        }


def measured(
    metric: str,
    value: float | int | str,
    unit: str,
    sources: Iterable[str],
    *,
    n: int | None = None,
    simulated: bool = False,
    estimated: bool = False,
    note: str | None = None,
) -> Value:
    if isinstance(value, str):
        value = safe_text(value) or ""
    return Value(metric, "measured", value, unit, tuple(sources), n, simulated, estimated, note)


def missing(
    metric: str,
    state: State,
    unit: str,
    sources: Iterable[str],
    *,
    n: int | None = None,
    simulated: bool = False,
    estimated: bool = False,
    note: str | None = None,
) -> Value:
    if state == "measured":
        raise ValueError("use measured() for a measured value")
    return Value(metric, state, None, unit, tuple(sources), n, simulated, estimated, note)


_NOTE = re.compile(r"[A-Za-z0-9 ._:/@+=<>()%,;'\-\[\]　-ヿ一-鿿＀-￯]{0,300}")


def safe_note(note: str | None) -> str | None:
    """Notes are generated by this package (codes and short phrases); anything else is digested."""
    if note is None:
        return None
    return note if _NOTE.fullmatch(note) else safe_text(note)


Section = Literal[
    "errors",
    "latency",
    "records",
    "releases",
    "labels",
    "quality",
    "drift",
    "experiments",
    "review",
    "operations",
    "queues",
    "budget",
]
SECTIONS: tuple[Section, ...] = (
    "errors",
    "latency",
    "records",
    "releases",
    "labels",
    "quality",
    "drift",
    "experiments",
    "review",
    "operations",
    "queues",
    "budget",
)
# what kind of signal a section shows: operational errors are never shown as model quality and back
FAMILY: dict[str, str] = {
    "errors": "operational",
    "latency": "operational",
    "records": "operational",
    "queues": "operational",
    "releases": "release",
    "labels": "quality",
    "quality": "quality",
    "drift": "quality",
    "experiments": "experiment",
    "review": "human",
    "operations": "human",
    "budget": "budget",
}
HEADINGS: dict[str, str] = {
    "errors": "運用エラー（5xx・推論エラー・timeout・拒否）",
    "latency": "レイテンシ（p50・p95、nearest-rank）",
    "records": "推論記録とexport",
    "releases": "release・候補・評価の分離範囲",
    "labels": "ラベルの被覆と成熟（cohort）",
    "quality": "ケース別品質（成熟cohortのみ、候補ごと）",
    "drift": "ドリフト（診断のみ、再学習・昇格しない）",
    "experiments": "A/B実験（割付・露出・fallback・結果）",
    "review": "人手レビュー（queue待ち・監査推定）",
    "operations": "運用loop（incident・改善案件）",
    "queues": "ジョブのqueue待ちとtimeout",
    "budget": "quota・予算・Claude費用（推定）",
}


@dataclass(frozen=True)
class Row:
    section: Section
    labels: tuple[tuple[str, str | None], ...]
    values: tuple[Value, ...]
    provenance: Provenance = "live"

    def label(self, key: str) -> str | None:
        return dict(self.labels).get(key)

    @property
    def id(self) -> str:
        body = json.dumps([self.section, self.provenance, list(self.labels)], sort_keys=True)
        return "row-" + hashlib.sha256(body.encode()).hexdigest()[:12]

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "section": self.section,
            "family": FAMILY[self.section],
            "provenance": self.provenance,
            "labels": {k: safe_text(v) for k, v in self.labels},
            "values": [v.as_dict() for v in self.values],
        }


def row(
    section: Section,
    values: Iterable[Value],
    *,
    provenance: Provenance = "live",
    **labels: str | int | None,
) -> Row:
    vals = tuple(values)
    if provenance in ("simulated", "mixed") and not all(v.simulated for v in vals):
        vals = tuple(_simulated(v) for v in vals)
    return Row(
        section, tuple((k, None if v is None else str(v)) for k, v in labels.items()), vals, provenance
    )


def _simulated(v: Value) -> Value:
    return Value(v.metric, v.state, v.value, v.unit, v.sources, v.n, True, v.estimated, v.note)


@dataclass
class Dashboard:
    generated_at: str
    as_of: str
    project: str
    snapshot: dict[str, Any]
    guarantees: dict[str, Any]
    replay_project: bool
    rows: list[Row] = field(default_factory=list)
    traces: list[dict[str, Any]] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)

    def section(self, name: str) -> list[Row]:
        return [r for r in self.rows if r.section == name]

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA,
            "generated_at": self.generated_at,
            "as_of": self.as_of,
            "project": safe_text(self.project),
            "snapshot": self.snapshot,
            "guarantees": self.guarantees,
            "replay_project": self.replay_project,
            "states": dict(STATE_LABELS),
            "sections": {s: [r.as_dict() for r in self.section(s)] for s in SECTIONS},
            "traces": self.traces,
            "problems": [safe_note(p) for p in self.problems],
            "sources": [s.as_dict() for s in self.sources],
        }
