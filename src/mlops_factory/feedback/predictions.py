"""The recorded predictions feedback can name (F01).

Two kinds of prediction ids:

- online (S02, ADR-0025): `pa-<32 hex>.<index>`, one `PredictionEvent` per record of an answered
  attempt in `prediction_events`, its request in `prediction_requests`;
- batch (S03, ADR-0028): `<job key>:<row id>` (`bj-<64 hex>:<row id>`), a row of a published job.
  Batch inference writes no PredictionEvent; the published `output.parquet` (re-verified with
  `batch.run.verify_published`) is the record. A row id that is not an Identifier cannot be named
  (the contract's `prediction_id` is an Identifier).

`lookup` answers the state of one id: `ok` (an output was given), `error` / `rejected` (the attempt
or row failed), `expired` (the reservation ended unfinished), `cancelled` (batch), `pending` (in
flight: retry later), or None (never recorded). `case_predictions` lists the `ok` predictions of a
case recorded up to a time (point in time: what was known then).
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

from mlops_factory.paths import FactoryPaths

# canonical forms only: the record index without leading zeros (`.0`, `.12`, never `.00` / `.012`)
ONLINE_ID = re.compile(r"(pa-[0-9a-f]{32})\.(0|[1-9][0-9]{0,5})")
BATCH_ID = re.compile(r"(bj-[0-9a-f]{64}):([a-z0-9][a-z0-9_.:\-]*)")
State = Literal["ok", "error", "rejected", "expired", "cancelled", "pending"]


def parse_time(text: str) -> datetime:
    value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if value.tzinfo is None:
        raise ValueError("a recorded time without a timezone")
    return value.astimezone(UTC)


class PredictionUnverifiable(RuntimeError):
    """The prediction's record exists but cannot be verified (e.g. altered batch outputs)."""


@dataclass(frozen=True)
class PredictionRef:
    prediction_id: str
    kind: Literal["online", "batch"]
    case: str
    state: State
    candidate: str
    release_id: str | None
    event_at: datetime  # when the prediction was made (reservation time / batch completion)
    recorded_at: datetime  # when its record became durable
    output: dict[str, Any] | None = None  # the given output (ok only)
    input_digest: str | None = None  # online: the keyed record digest of the input
    input_uri: str | None = None


def _online_event(conn: sqlite3.Connection, pid: str) -> PredictionRef | None:
    from mlops_factory.contracts.manifests import PredictionEvent

    row = conn.execute(
        "SELECT e.event_json, e.status, r.state FROM prediction_events e JOIN prediction_requests r"
        " ON r.idempotency_key = e.idempotency_key WHERE e.prediction_id=?",
        (pid,),
    ).fetchone()
    if row is None:
        return None
    ev = PredictionEvent.model_validate_json(row["event_json"])
    state: State
    if ev.status == "ok":
        state = "ok"
    elif row["state"] == "expired":
        state = "expired"
    else:
        state = ev.status
    return PredictionRef(
        prediction_id=pid,
        kind="online",
        case=ev.case,
        state=state,
        candidate=ev.candidate,
        release_id=ev.release_id,
        event_at=ev.event_at,
        recorded_at=ev.recorded_at,
        output=dict(ev.output) if state == "ok" else None,
        input_digest=ev.input_ref.digest,
        input_uri=ev.input_ref.uri,
    )


def _online_unanswered(conn: sqlite3.Connection, attempt_id: str, index: int) -> PredictionRef | None:
    """An attempt that wrote no event: in flight (`reserved`), ended unfinished (`expired`) or failed
    without its failure record (`failed`, best effort)."""
    row = conn.execute(
        "SELECT state, n_records, case_id, candidate, release_id, reserved_at, updated_at"
        " FROM prediction_requests WHERE attempt_id=?",
        (attempt_id,),
    ).fetchone()
    if row is None or index >= int(row["n_records"]):
        return None
    states: dict[str, State] = {"reserved": "pending", "expired": "expired", "failed": "error"}
    state = states.get(row["state"])
    if state is None:  # `ok` always has its events: an id without one was never a prediction
        return None
    return PredictionRef(
        prediction_id=f"{attempt_id}.{index}",
        kind="online",
        case=row["case_id"],
        state=state,
        candidate=row["candidate"],
        release_id=row["release_id"],
        event_at=parse_time(row["reserved_at"]),
        recorded_at=parse_time(row["updated_at"]),
    )


@dataclass
class BatchOutputs:
    """Verified published outputs of completed batch jobs (read once per job)."""

    paths: FactoryPaths
    _rows: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)
    _failed: dict[str, frozenset[str]] = field(default_factory=dict)

    def rows(self, job_key: str) -> tuple[dict[str, dict[str, Any]], frozenset[str]]:
        if job_key not in self._rows:
            import pyarrow.parquet as pq

            from mlops_factory.batch.job import load_job
            from mlops_factory.batch.run import FAILED_NAME, published_dir, verify_published
            from mlops_factory.canonical import loads_strict

            job = load_job(self.paths.control_db, job_key)
            if job is None:
                raise LookupError(job_key)
            man = verify_published(self.paths, job)  # BatchIntegrityError: not completed or altered
            pub = published_dir(self.paths, job_key)
            table = pq.read_table(pub / man.output_file)
            records = table.to_pylist()
            self._rows[job_key] = {
                str(r["row_id"]): {k: v for k, v in r.items() if k != "row_id"} for r in records
            }
            failed = loads_strict((pub / FAILED_NAME).read_text(encoding="utf-8"))
            self._failed[job_key] = frozenset(str(e.get("row_id")) for e in failed.get("entries", []))
        return self._rows[job_key], self._failed[job_key]


def _batch(
    conn: sqlite3.Connection, outputs: BatchOutputs, job_key: str, row_id: str
) -> PredictionRef | None:
    try:
        row = conn.execute(
            "SELECT state, case_id, candidate, release_id, created_at, updated_at, ended_at"
            " FROM batch_jobs WHERE job_key=?",
            (job_key,),
        ).fetchone()
    except sqlite3.OperationalError:  # no batch tables
        return None
    if row is None:
        return None
    ended = row["ended_at"] or row["updated_at"]
    base: dict[str, Any] = {
        "prediction_id": f"{job_key}:{row_id}",
        "kind": "batch",
        "case": row["case_id"],
        "candidate": row["candidate"],
        "release_id": row["release_id"],
        "event_at": parse_time(ended),
        "recorded_at": parse_time(ended),
    }
    state = row["state"]
    if state == "cancelled":
        return PredictionRef(state="cancelled", **base)
    if state == "tolerance_exceeded":
        return PredictionRef(state="rejected", **base)
    if state != "completed":
        return PredictionRef(state="pending", **base)
    try:
        rows, failed = outputs.rows(job_key)
    except Exception as exc:
        raise PredictionUnverifiable(f"batch job {job_key}: its published outputs do not verify") from exc
    if row_id in rows:
        return PredictionRef(state="ok", output=rows[row_id], **base)
    if row_id in failed:
        return PredictionRef(state="error", **base)
    return None


def lookup(conn: sqlite3.Connection, outputs: BatchOutputs, prediction_id: str) -> PredictionRef | None:
    """The recorded state of one prediction id (None: never recorded)."""
    m = ONLINE_ID.fullmatch(prediction_id)
    if m is not None:
        found = _online_event(conn, prediction_id)
        return found if found is not None else _online_unanswered(conn, m.group(1), int(m.group(2)))
    b = BATCH_ID.fullmatch(prediction_id)
    if b is not None:
        return _batch(conn, outputs, b.group(1), b.group(2))
    return None


def case_predictions(
    conn: sqlite3.Connection, outputs: BatchOutputs, case: str, as_of: datetime
) -> Iterator[PredictionRef]:
    """The `ok` predictions of `case` whose record was durable at `as_of` (online, then batch)."""
    from mlops_factory.contracts.manifests import PredictionEvent

    rows = conn.execute(
        "SELECT e.prediction_id, e.event_json FROM prediction_events e JOIN prediction_requests r"
        " ON r.idempotency_key = e.idempotency_key WHERE r.case_id=? AND e.status='ok' ORDER BY e.seq",
        (case,),
    ).fetchall()
    for r in rows:
        ev = PredictionEvent.model_validate_json(r["event_json"])
        if ev.recorded_at <= as_of:
            yield PredictionRef(
                prediction_id=ev.prediction_id,
                kind="online",
                case=ev.case,
                state="ok",
                candidate=ev.candidate,
                release_id=ev.release_id,
                event_at=ev.event_at,
                recorded_at=ev.recorded_at,
                output=dict(ev.output),
                input_digest=ev.input_ref.digest,
                input_uri=ev.input_ref.uri,
            )
    try:
        jobs = conn.execute(
            "SELECT job_key, candidate, release_id, ended_at FROM batch_jobs"
            " WHERE case_id=? AND state='completed' ORDER BY created_at, job_key",
            (case,),
        ).fetchall()
    except sqlite3.OperationalError:
        jobs = []
    for j in jobs:
        ended = parse_time(j["ended_at"])
        if ended > as_of:
            continue
        rows_out, _failed = outputs.rows(j["job_key"])
        for row_id, output in rows_out.items():
            pid = f"{j['job_key']}:{row_id}"
            if BATCH_ID.fullmatch(pid) is None:
                continue  # a row id that cannot be named by feedback
            yield PredictionRef(
                prediction_id=pid,
                kind="batch",
                case=case,
                state="ok",
                candidate=j["candidate"],
                release_id=j["release_id"],
                event_at=ended,
                recorded_at=ended,
                output=output,
            )


def key_id_of(uri: str | None) -> str | None:
    """The record-digest key id named at the end of an online input uri (`...:hmac-sha256:<id>`)."""
    if not uri:
        return None
    head, _, key_id = uri.rpartition(":")
    return key_id if head.endswith(":hmac-sha256") and re.fullmatch(r"[0-9a-f]{16}", key_id) else None
