"""Ledger tables as DuckDB tables (O01): only the columns the dashboard aggregates.

`load(snapshot, duck)` copies the needed columns of the in-memory ledger copy into DuckDB tables of
fixed types. A table the ledger lacks (an older ledger without a migration) is created empty in
DuckDB so the queries run, and is listed in `missing`: the collectors show its values as
`unavailable`, never as zero. Columns:

- `S` text, `I` integer, `F` real, `T` an RFC 3339 time as epoch seconds (DOUBLE);
- `H` a join key that must not be shown (an idempotency key, an A/B subject id): its SHA-256, so it
  can join two tables but never appears in a value.

The replay marker: F01's `ReplayDriver` reserves every replayed request under the key
`rp-<case>-<20 hex>` (`feedback.replay.ReplayDriver._predict`). That shape is read from the raw key
before it is hashed (`replay_key` 0/1), so a replayed attempt that failed before F01 could bind its
input (only `ok` predictions can be bound) is still known as a replay.

Rows are inserted in chunks of `CHUNK` rows, so the Python lists never hold a whole large table.

What is never loaded: labels (`label_json`), inputs and outputs (event outputs, response bodies,
feature summaries), outcome values, free-text reasons (only their presence or a code is used), and
tokens. Prediction events are parsed for their identifiers, status, error code, latency, times and
assignment only.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterator, Mapping
from datetime import datetime
from typing import Any

import duckdb
import pyarrow as pa

from .snapshot import LedgerSnapshot

CHUNK = 20_000
# The replay marker `rp-<case>-<20 hex>`, recognised by its SHAPE (V10): the case part is any word of the
# shape of a case id (`contracts.base.OPEN_CASE_ID_PATTERN`, copied here and bound by a test; a case id has
# no `-`, so the part is unambiguous). Not by the case registry: registration is per process, and a key must
# be classified the same way in every process that reads the ledger. For the six built-in cases this is the
# classification of the earlier six-name pattern; a key whose word is not a built-in case (`rp-html-...`) now
# counts too (F01's replay driver writes `rp-` keys only for the case it replays; a client's key of this shape
# counted as a replay before as well, for the six words). Not imported from `contracts`: that edge would join
# the package import cycle (P02).
CASE_ID_SHAPE = r"[a-z][a-z0-9_]{0,30}[a-z0-9]"
REPLAY_KEY = re.compile(rf"rp-({CASE_ID_SHAPE})-[0-9a-f]{{20}}")

SPECS: dict[str, dict[str, str]] = {
    "route_requests": {
        "seq": "I",
        "idempotency_key": "H",
        "case_id": "S",
        "epoch": "F",
        "generation": "I",
        "release_id": "S",
        "status": "I",
        "error": "S",
        "prediction_id": "S",
        "latency_ms": "F",
        "replayed": "I",
    },
    "prediction_exports": {"name": "S", "last_seq": "I", "updated_at": "S"},
    "feedback_inputs": {"prediction_id": "S", "case_id": "S", "split": "S", "bound_by": "S"},
    "feedback_events": {
        "seq": "I",
        "prediction_id": "S",
        "case_id": "S",
        "candidate": "S",
        "version": "I",
        "source": "S",
        "channel": "S",
        "recorded_epoch": "F",
    },
    "ab_runs": {"seq": "I", "plan_digest": "S", "state": "S", "at": "T"},
    "ab_assignments": {"plan_digest": "S", "subject_id": "H", "arm": "S", "assigned_at": "T"},
    "ab_unknown_subjects": {"seq": "I", "plan_digest": "S", "action": "S"},
    "ab_predictions": {
        "prediction_id": "S",
        "plan_digest": "S",
        "subject_id": "H",
        "assigned_arm": "S",
        "served_arm": "S",
        "fallback_reason": "S",
    },
    "ab_exposures": {"plan_digest": "S", "prediction_id": "S", "shown": "I", "reason": "S"},
    "ab_outcomes": {"seq": "I", "plan_digest": "S", "subject_id": "H", "content_digest": "S"},
    "ab_analyses": {
        "seq": "I",
        "plan_digest": "S",
        "final": "I",
        "verdict": "S",
        "report_digest": "S",
        "at": "T",
    },
    "ab_online_runs": {"plan_digest": "S", "case_id": "S", "permit_id": "S", "started_at": "T"},
    "ab_online_stops": {"plan_digest": "S", "kind": "S", "at": "T"},
    "review_requests": {
        "request_id": "S",
        "case_id": "S",
        "kind": "S",
        "reason": "S",
        "requested_by": "S",
        "incident_id": "S",
        "received_epoch": "F",
    },
    "review_items": {
        "item_id": "S",
        "case_id": "S",
        "prediction_id": "S",
        "candidate": "S",
        "release_id": "S",
        "created_epoch": "F",
    },
    "review_selections": {"item_id": "S", "kind": "S", "request_id": "S"},
    "review_decisions": {"item_id": "S", "revision": "I", "state_after": "S", "decided_epoch": "F"},
    "jobs": {
        "job_id": "S",
        "operation": "S",
        "case_id": "S",
        "state": "S",
        "failure_class": "S",
        "created_at": "T",
        "ended_at": "T",
    },
    "events": {
        "seq": "I",
        "ts": "T",
        "entity": "S",
        "entity_id": "S",
        "kind": "S",
        "from_state": "S",
        "to_state": "S",
        "hash": "S",
    },
}
# prediction requests: the reservation of each key, with the replay marker of its raw key
REQUEST_SPEC: dict[str, str] = {
    "idempotency_key": "H",
    "replay_key": "I",
    "attempt_id": "S",
    "case_id": "S",
    "release_id": "S",
    "candidate": "S",
    "state": "S",
    "last_status": "S",
    "last_error": "S",
    "latency_ms": "F",
    "reserved_at": "T",
    "ab_plan_digest": "S",
}
# prediction events: derived from `event_json` (see `_events`)
EVENT_SPEC: dict[str, str] = {
    "seq": "I",
    "prediction_id": "S",
    "idempotency_key": "H",
    "replay_key": "I",
    "attempt": "I",
    "record_index": "I",
    "status": "S",
    "case_id": "S",
    "release_id": "S",
    "candidate": "S",
    "route_generation": "I",
    "latency_ms": "F",
    "error": "S",
    "event_at": "T",
    "recorded_at": "T",
    "experiment_id": "S",
    "arm": "S",
}
# A/B plans: the plan's evidence kind and case read from `plan_json`
PLAN_SPEC: dict[str, str] = {
    "plan_digest": "S",
    "experiment_id": "S",
    "version": "I",
    "case_id": "S",
    "evidence": "S",
    "registered_at": "T",
}
DUCK_TYPES = {"S": "VARCHAR", "H": "VARCHAR", "I": "BIGINT", "F": "DOUBLE", "T": "DOUBLE"}
ARROW_TYPES = {"S": pa.string(), "H": pa.string(), "I": pa.int64(), "F": pa.float64(), "T": pa.float64()}


def epoch(text: object) -> float | None:
    """RFC 3339 text (also with `Z`) as epoch seconds; None when absent or not a time."""
    if text is None:
        return None
    if isinstance(text, int | float):
        return float(text)
    try:
        value = datetime.fromisoformat(str(text).replace("Z", "+00:00"))
    except ValueError:
        return None
    if value.tzinfo is None:
        return None
    return value.timestamp()


def hidden(value: object) -> str | None:
    return None if value is None else hashlib.sha256(str(value).encode()).hexdigest()


def _convert(kind: str, value: object) -> object:
    if value is None:
        return None
    if kind == "T":
        return epoch(value)
    if kind == "H":
        return hidden(value)
    if kind == "I":
        try:
            return int(value)  # type: ignore[call-overload]  # ty: ignore[invalid-argument-type]
        except (TypeError, ValueError):
            return None
    if kind == "F":
        try:
            return float(value)  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
        except (TypeError, ValueError):
            return None
    return str(value)


def _create(duck: duckdb.DuckDBPyConnection, name: str, spec: Mapping[str, str]) -> None:
    cols = ", ".join(f'"{c}" {DUCK_TYPES[k]}' for c, k in spec.items())
    duck.execute(f'CREATE OR REPLACE TABLE "{name}" ({cols})')


def _flush(
    duck: duckdb.DuckDBPyConnection, name: str, spec: Mapping[str, str], columns: dict[str, list[object]]
) -> None:
    table = pa.table({c: pa.array(v, type=ARROW_TYPES[spec[c]]) for c, v in columns.items()})
    duck.register("_incoming", table)
    try:
        duck.execute(f'INSERT INTO "{name}" SELECT * FROM _incoming')  # noqa: S608 - our table names
    finally:
        duck.unregister("_incoming")
    for v in columns.values():
        v.clear()


def _insert(
    duck: duckdb.DuckDBPyConnection, name: str, spec: Mapping[str, str], rows: Iterator[Mapping[str, object]]
) -> int:
    columns: dict[str, list[object]] = {c: [] for c in spec}
    n = 0
    for r in rows:
        n += 1
        for c, k in spec.items():
            columns[c].append(_convert(k, r.get(c)))
        if n % CHUNK == 0:
            _flush(duck, name, spec, columns)
    if n % CHUNK:
        _flush(duck, name, spec, columns)
    return n


def _sqlite_rows(snap: LedgerSnapshot, table: str, spec: Mapping[str, str]) -> Iterator[dict[str, object]]:
    have = [c for c in spec if snap.has(table, c)]
    if not have:
        return
    names = ", ".join(f'"{c}"' for c in have)
    sql = f'SELECT {names} FROM "{table}"'  # noqa: S608 - names from SPECS, checked against the schema
    for r in snap.conn.execute(sql):
        yield {c: r[c] for c in have}


def _events(snap: LedgerSnapshot) -> Iterator[dict[str, object]]:
    if not snap.has("prediction_events", "event_json"):
        return
    for r in snap.conn.execute(
        "SELECT seq, prediction_id, idempotency_key, attempt, record_index, status, event_json"
        " FROM prediction_events ORDER BY seq"
    ):
        try:
            ev: dict[str, Any] = json.loads(r["event_json"])
        except (TypeError, ValueError):
            ev = {}
        raw_output, raw_assignment = ev.get("output"), ev.get("assignment")
        output: dict[str, Any] = raw_output if isinstance(raw_output, dict) else {}
        assignment: dict[str, Any] = raw_assignment if isinstance(raw_assignment, dict) else {}
        status = r["status"]
        yield {
            "seq": r["seq"],
            "prediction_id": r["prediction_id"],
            "idempotency_key": r["idempotency_key"],
            "replay_key": 1 if REPLAY_KEY.fullmatch(str(r["idempotency_key"])) else 0,
            "attempt": r["attempt"],
            "record_index": r["record_index"],
            "status": status,
            "case_id": ev.get("case"),
            "release_id": ev.get("release_id"),
            "candidate": ev.get("candidate"),
            "route_generation": ev.get("route_generation"),
            "latency_ms": ev.get("latency_ms"),
            # the error code of a failed attempt (our code, e.g. `timeout`); an ok output is never read
            "error": output.get("error") if status != "ok" else None,
            "event_at": ev.get("event_at"),
            "recorded_at": ev.get("recorded_at"),
            "experiment_id": assignment.get("experiment_id"),
            "arm": assignment.get("arm"),
        }


def _plans(snap: LedgerSnapshot) -> Iterator[dict[str, object]]:
    if not snap.has("ab_plans", "plan_json"):
        return
    for r in snap.conn.execute(
        "SELECT plan_digest, experiment_id, version, case_id, plan_json, registered_at FROM ab_plans"
    ):
        try:
            evidence = json.loads(r["plan_json"]).get("evidence")
        except (TypeError, ValueError, AttributeError):
            evidence = None
        yield {
            "plan_digest": r["plan_digest"],
            "experiment_id": r["experiment_id"],
            "version": r["version"],
            "case_id": r["case_id"],
            "evidence": evidence,
            "registered_at": r["registered_at"],
        }


def _requests(snap: LedgerSnapshot) -> Iterator[dict[str, object]]:
    for r in _sqlite_rows(
        snap, "prediction_requests", {k: v for k, v in REQUEST_SPEC.items() if k != "replay_key"}
    ):
        r["replay_key"] = 1 if REPLAY_KEY.fullmatch(str(r.get("idempotency_key"))) else 0
        yield r


LOADERS: dict[str, tuple[str, dict[str, str], Callable[[LedgerSnapshot], Iterator[dict[str, object]]]]] = {
    "prediction_requests": ("prediction_requests", REQUEST_SPEC, _requests),
    "pred_events": ("prediction_events", EVENT_SPEC, _events),
    "ab_plans": ("ab_plans", PLAN_SPEC, _plans),
}


def load(snap: LedgerSnapshot, duck: duckdb.DuckDBPyConnection) -> tuple[dict[str, int], set[str]]:
    """Copy the needed columns into DuckDB; (rows per table, ledger tables that are missing)."""
    counts: dict[str, int] = {}
    missing: set[str] = set()
    for name, spec in SPECS.items():
        _create(duck, name, spec)
        if name not in snap.tables:
            missing.add(name)
            continue
        counts[name] = _insert(duck, name, spec, _sqlite_rows(snap, name, spec))
    for name, (table, spec, rows) in LOADERS.items():
        _create(duck, name, spec)
        if table not in snap.tables:
            missing.add(table)
            continue
        counts[name] = _insert(duck, name, spec, rows(snap))
    return counts, missing
