"""Job key, input checks and the ledger of batch jobs and chunks (S03, docs/dev/adr/0028-batch-inference.md).

Job key. `bj-<64 hex>` = SHA-256 of the canonical JSON of the key material (`plan_job`): the
input file digest, the candidate digest, the release id, `chunk_rows`, the predictor's identity
(model id, numeric version, input/output schema digests, preprocess version), the bundle object
digest and the deployment contract (its digest and `batch_max_failed_row_rate`, the tolerance the
job is judged by). The same request therefore always names the same job; a changed input, model,
release, chunking or tolerance names another one.

Input (`read_input`). A Parquet table with a unique, non-empty, non-null string `row_id` and the
case's input columns; at least one row; no duplicate column names. The file is read once and its
digest is computed from the bytes that are parsed. A bad input raises `BatchRequestError` and
starts nothing. Rows keep the file order; chunk `i` holds rows `[i*chunk_rows, (i+1)*chunk_rows)`.

Ledger (`BatchStore`, migration 0007 in `.factory/control.sqlite`). One `batch_jobs` row per key
and one `batch_chunks` row per chunk, created together. Every write is a short IMMEDIATE
transaction; the chunk and job updates of a runner require that it still owns the job
(`owner_token` and `state='running'`), so a runner that was taken over cannot commit anything.

- job: `running` (owned by one process: token, pid, process start time and a lease) ->
  `completed` | `tolerance_exceeded` | `cancelled` (final) or `failed` (resumable).
  A `running` job whose owner died or whose lease ran out, and a `failed` job, are taken over by
  the next run of the same request (attempt + 1, `resumed`). A job whose owner is alive and
  within its lease is refused (`BatchInProgress`).
- cancel (`request_cancel`): an unowned unfinished job is cancelled at once; for a live owner
  `cancel_requested` is set and the job ends `cancelled` at the owner's next chunk or, at the
  latest, in `finish`, which checks the flag in the same transaction that would record
  `completed` / `tolerance_exceeded` / `failed`; a job taken over with the flag set is cancelled
  at the claim. A final job is unchanged ("too late").
- chunk: `pending` -> `written` (the chunk file was written to a temporary name, fsynced and
  renamed, and its digest is recorded) -> `committed` (the file was re-read and matched).
  Only committed chunks are reused on resume, after their digest is checked again.
- `batch_events`: append-only history (created, resumed, chunk started/written/committed/
  discarded, cancel requested, the end state, and file reconciliation by `run.settle`).

The job key includes `code_digest` (`run.code_digest`: the batch modules job.py and run.py, the case
loader's package and the predictor class's module), so chunks scored by other code are never reused.

The ledger keeps row ids of failed rows and error codes, never input values.
"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import time
import uuid
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import psutil
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from pydantic import BaseModel, ConfigDict, Field

from mlops_factory.canonical import canonical_bytes, digest_bytes, digest_json, sha256_hex
from mlops_factory.contracts.base import Digest
from mlops_factory.control.db import connect, migrate
from mlops_factory.interfaces.predictor import PredictorInfo

ROW_ID = "row_id"
KEY_SCHEMA = "factory.batch.job/v1"
JOB_KEY = re.compile(r"bj-[0-9a-f]{64}")
IDENTIFIER = re.compile(r"[a-z0-9][a-z0-9_.:\-]{0,127}")  # contracts.base.Identifier (release ids)
MAX_CHUNK_ROWS = 1_000_000
LEASE_S = 600.0
BUSY_TIMEOUT_S = 15.0
FINAL_STATES = frozenset({"completed", "tolerance_exceeded", "cancelled"})

JobState = Literal["running", "failed", "completed", "tolerance_exceeded", "cancelled"]
ChunkStateName = Literal["pending", "written", "committed"]


class BatchError(RuntimeError):
    """Base class of batch errors."""


class BatchRequestError(BatchError, ValueError):
    """The request or its input cannot be run (nothing was started)."""


class BatchInProgress(BatchError):
    """Another live process owns the job within its lease."""


class BatchIntegrityError(BatchError):
    """The ledger and the files disagree in a way that is not repaired automatically."""


class LostOwnership(BatchError):
    """The job was taken over (or ended) by someone else: this runner must stop without writing."""


# ----------------------------------------------------------------------------- input


@dataclass(frozen=True)
class BatchInput:
    digest: str  # SHA-256 of the file bytes that were parsed
    table: pa.Table
    row_ids: tuple[str, ...]

    @property
    def n_rows(self) -> int:
        return len(self.row_ids)


def read_input(path: Path) -> BatchInput:
    """Read and check a batch input (see the module docstring). Raises BatchRequestError."""
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise BatchRequestError(f"cannot read the input file ({type(exc).__name__})") from exc
    digest = digest_bytes(data)
    try:
        table = pq.read_table(pa.BufferReader(data))
    except (pa.ArrowException, OSError, ValueError) as exc:
        raise BatchRequestError(f"the input is not a readable Parquet table ({type(exc).__name__})") from exc
    names = table.column_names
    if len(set(names)) != len(names):
        raise BatchRequestError("the input has duplicate column names")
    if ROW_ID not in names:
        raise BatchRequestError(f"the input has no {ROW_ID!r} column")
    if table.num_rows == 0:
        raise BatchRequestError("the input has no rows")
    col = table.column(ROW_ID)
    if not (pa.types.is_string(col.type) or pa.types.is_large_string(col.type)):
        raise BatchRequestError(f"{ROW_ID!r} must be a string column, not {col.type}")
    if col.null_count:
        raise BatchRequestError(f"{col.null_count} rows have no {ROW_ID}")
    if pc.min(pc.utf8_length(col)).as_py() == 0:
        raise BatchRequestError(f"{ROW_ID} values must not be empty")
    distinct = pc.count_distinct(col).as_py()
    if distinct != table.num_rows:
        # counts only: row ids may be customer identifiers
        raise BatchRequestError(f"{ROW_ID} is not unique ({table.num_rows - distinct} duplicate rows)")
    return BatchInput(digest=digest, table=table, row_ids=tuple(str(v) for v in col.to_pylist()))


# ----------------------------------------------------------------------------- plan and key


@dataclass(frozen=True)
class ChunkPlan:
    index: int
    first_row: int
    n_rows: int
    row_ids_digest: str


@dataclass(frozen=True)
class JobPlan:
    job_key: str
    key: dict[str, Any]  # the key material (canonical JSON stored as batch_jobs.key_json)
    case: str
    candidate: str
    release_id: str | None
    bundle: str
    input_digest: str
    n_rows: int
    chunk_rows: int
    row_ids_digest: str
    chunks: tuple[ChunkPlan, ...]


def job_key(material: Mapping[str, Any]) -> str:
    return "bj-" + sha256_hex(canonical_bytes(material))


def plan_job(
    *,
    inp: BatchInput,
    info: PredictorInfo,
    bundle: str,
    release_id: str | None,
    chunk_rows: int,
    deployment_contract: str,
    max_failed_row_rate: float,
    code_digest: str,
) -> JobPlan:
    material: dict[str, Any] = {
        "schema_version": KEY_SCHEMA,
        "case": info.case,
        "candidate": info.candidate,
        "release_id": release_id,
        "input_digest": inp.digest,
        "chunk_rows": chunk_rows,
        "predictor": {
            "model_id": info.model_id,
            "model_version": info.model_version,
            "input_schema": info.input_schema,
            "output_schema": info.output_schema,
            "preprocess_version": info.preprocess_version,
        },
        "bundle": bundle,
        "deployment_contract": deployment_contract,
        "batch_max_failed_row_rate": float(max_failed_row_rate),
        "code_digest": code_digest,
    }
    chunks = tuple(
        ChunkPlan(
            index=i,
            first_row=first,
            n_rows=min(chunk_rows, inp.n_rows - first),
            row_ids_digest=digest_json(list(inp.row_ids[first : first + chunk_rows])),
        )
        for i, first in enumerate(range(0, inp.n_rows, chunk_rows))
    )
    return JobPlan(
        job_key=job_key(material),
        key=material,
        case=info.case,
        candidate=info.candidate,
        release_id=release_id,
        bundle=bundle,
        input_digest=inp.digest,
        n_rows=inp.n_rows,
        chunk_rows=chunk_rows,
        row_ids_digest=digest_json(list(inp.row_ids)),
        chunks=chunks,
    )


# ----------------------------------------------------------------------------- published documents


class _Doc(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class BatchModelRef(_Doc):
    name: str
    version: int = Field(ge=1)
    artifact_digest: Digest


class BatchManifest(_Doc):
    """The final manifest of a completed job (`<published dir>/manifest.json`, canonical JSON)."""

    schema_version: Literal["factory.batch.manifest/v1"]
    job_key: str = Field(pattern=r"^bj-[0-9a-f]{64}$")
    state: Literal["completed"]
    case: str
    candidate: Digest
    release_id: str | None
    model_id: str
    model_version: int = Field(ge=1)
    model: BatchModelRef
    bundle: Digest
    preprocess_version: str
    input_schema: Digest
    output_schema: Digest
    input_digest: Digest
    row_ids_digest: Digest
    rows: int = Field(gt=0)
    scored_rows: int = Field(ge=0)
    failed_rows: int = Field(ge=0)
    failed_row_rate: float = Field(ge=0, le=1)
    batch_max_failed_row_rate: float = Field(ge=0, le=1)
    deployment_contract: Digest
    output_file: Literal["output.parquet"]
    output_digest: Digest
    output_columns: list[str]
    failed_rows_file: Literal["failed_rows.json"]
    failed_rows_digest: Digest
    chunk_rows: int = Field(gt=0)
    chunk_digests: list[str]
    code_digest: Digest  # the code that scored and encoded the rows (`run.code_digest`)
    attempts: int = Field(ge=1)
    created_at: str


class FailedRowError(_Doc):
    field: str  # a field the input schema declares, or "*"
    code: str


class FailedRow(_Doc):
    row_id: str
    errors: list[FailedRowError] = Field(min_length=1)


class FailedRowsManifest(_Doc):
    """Rows that could not be scored: row id and error codes, never input values."""

    schema_version: Literal["factory.batch.failed_rows/v1"]
    job_key: str = Field(pattern=r"^bj-[0-9a-f]{64}$")
    state: Literal["completed", "tolerance_exceeded"]
    case: str
    candidate: Digest
    release_id: str | None
    input_digest: Digest
    rows: int = Field(gt=0)
    failed_rows: int = Field(ge=0)
    failed_row_rate: float = Field(ge=0, le=1)
    batch_max_failed_row_rate: float = Field(ge=0, le=1)
    deployment_contract: Digest
    code_digest: Digest
    entries: list[FailedRow]


# ----------------------------------------------------------------------------- ledger records


@dataclass(frozen=True)
class ChunkState:
    index: int
    first_row: int
    n_rows: int
    row_ids_digest: str
    state: str
    attempts: int
    output_file: str | None
    output_digest: str | None
    scored_rows: int | None
    failed_rows: int | None
    failed: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class JobRecord:
    job_key: str
    case: str
    candidate: str
    release_id: str | None
    bundle: str
    input_digest: str
    key: dict[str, Any]
    n_rows: int
    chunk_rows: int
    n_chunks: int
    state: str
    version: int
    attempt: int
    owner_pid: int | None
    cancel_requested: bool
    failed_rows: int | None
    output_digest: str | None
    manifest_path: str | None
    manifest_digest: str | None
    failed_manifest_path: str | None
    failed_manifest_digest: str | None
    last_error: str | None
    created_at: str
    updated_at: str
    ended_at: str | None


@dataclass(frozen=True)
class Claim:
    job: JobRecord
    owned: bool  # this runner owns the job now (False: the job is final)
    resumed: bool  # an unfinished job (crashed or failed) is continued


def _job(row: sqlite3.Row) -> JobRecord:
    return JobRecord(
        job_key=row["job_key"],
        case=row["case_id"],
        candidate=row["candidate"],
        release_id=row["release_id"],
        bundle=row["bundle"],
        input_digest=row["input_digest"],
        key=json.loads(row["key_json"]),
        n_rows=int(row["n_rows"]),
        chunk_rows=int(row["chunk_rows"]),
        n_chunks=int(row["n_chunks"]),
        state=row["state"],
        version=int(row["version"]),
        attempt=int(row["attempt"]),
        owner_pid=row["owner_pid"],
        cancel_requested=bool(row["cancel_requested"]),
        failed_rows=row["failed_rows"],
        output_digest=row["output_digest"],
        manifest_path=row["manifest_path"],
        manifest_digest=row["manifest_digest"],
        failed_manifest_path=row["failed_manifest_path"],
        failed_manifest_digest=row["failed_manifest_digest"],
        last_error=row["last_error"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        ended_at=row["ended_at"],
    )


def _chunk(row: sqlite3.Row) -> ChunkState:
    failed = json.loads(row["failed_json"]) if row["failed_json"] else []
    return ChunkState(
        index=int(row["chunk_index"]),
        first_row=int(row["first_row"]),
        n_rows=int(row["n_rows"]),
        row_ids_digest=row["row_ids_digest"],
        state=row["state"],
        attempts=int(row["attempts"]),
        output_file=row["output_file"],
        output_digest=row["output_digest"],
        scored_rows=row["scored_rows"],
        failed_rows=row["failed_rows"],
        failed=tuple(failed),
    )


def _process_alive(pid: int | None, create_time: float | None) -> bool:
    if pid is None or create_time is None:
        return False
    try:
        p = psutil.Process(pid)
        if p.status() == psutil.STATUS_ZOMBIE:
            return False
        return abs(p.create_time() - create_time) <= 0.05
    except psutil.Error:
        return False


def _migrate(conn: sqlite3.Connection, attempts: int = 3) -> None:
    """`control.db.migrate`, retried: two processes migrating a fresh database at once make the
    slower one re-apply a migration (see `serving.records.migrate_control`)."""
    for attempt in range(attempts):
        try:
            migrate(conn)
            return
        except sqlite3.OperationalError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


class BatchStore:
    """Batch jobs, chunks and their history in `.factory/control.sqlite` (migration 0007)."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        lease_s: float = LEASE_S,
        clock: Callable[[], float] = time.time,
        token: str | None = None,
    ) -> None:
        if not (math.isfinite(lease_s) and lease_s > 0):
            raise ValueError(f"lease_s must be positive, got {lease_s!r}")
        if token is not None and not re.fullmatch(r"[0-9a-f]{32,64}", token):
            raise ValueError("an owner token is 32-64 lowercase hex characters")
        self.conn = conn
        self.lease_s = float(lease_s)
        self.clock = clock
        # One runner = one token. A workflow (J05) runs one job over several activities, each with its own
        # connection: they present the same token (derived from the workflow id), so every one of them is
        # "the owner". The ownership checks below still compare token AND live process.
        self.token = token or uuid.uuid4().hex
        self.pid = os.getpid()
        self.create_time = psutil.Process(self.pid).create_time()

    @classmethod
    def open(cls, path: Path, *, lease_s: float = LEASE_S, token: str | None = None) -> BatchStore:
        conn = connect(path)
        try:
            _migrate(conn)
            return cls(conn, lease_s=lease_s, token=token)
        except BaseException:
            conn.close()
            raise

    def close(self) -> None:
        with suppress(sqlite3.Error):
            self.conn.close()

    def __enter__(self) -> BatchStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ helpers

    def _now(self) -> str:
        return datetime.fromtimestamp(self.clock(), UTC).isoformat().replace("+00:00", "Z")

    @contextmanager
    def _tx(self) -> Generator[sqlite3.Connection]:
        conn = self.conn
        conn.execute("BEGIN IMMEDIATE")
        try:
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                with suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
            raise

    def _event(
        self,
        conn: sqlite3.Connection,
        job_key: str,
        attempt: int,
        kind: str,
        *,
        chunk_index: int | None = None,
        detail: Mapping[str, Any] | None = None,
    ) -> None:
        conn.execute(
            "INSERT INTO batch_events(job_key, attempt, kind, chunk_index, detail_json, at)"
            " VALUES (?,?,?,?,?,?)",
            (job_key, attempt, kind, chunk_index, canonical_bytes(dict(detail or {})).decode(), self._now()),
        )

    def _owned(self, conn: sqlite3.Connection, job_key: str) -> sqlite3.Row:
        row: sqlite3.Row | None = conn.execute(
            "SELECT * FROM batch_jobs WHERE job_key=? AND state='running' AND owner_token=?",
            (job_key, self.token),
        ).fetchone()
        if row is None:
            raise LostOwnership(f"batch job {job_key} is no longer owned by this runner")
        return row

    # ------------------------------------------------------------------ reads

    def job(self, job_key: str) -> JobRecord | None:
        row = self.conn.execute("SELECT * FROM batch_jobs WHERE job_key=?", (job_key,)).fetchone()
        return _job(row) if row is not None else None

    def chunks(self, job_key: str) -> list[ChunkState]:
        rows = self.conn.execute(
            "SELECT * FROM batch_chunks WHERE job_key=? ORDER BY chunk_index", (job_key,)
        ).fetchall()
        return [_chunk(r) for r in rows]

    def events(self, job_key: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT seq, attempt, kind, chunk_index, detail_json, at FROM batch_events WHERE job_key=?"
            " ORDER BY seq",
            (job_key,),
        ).fetchall()
        return [
            {
                "seq": r["seq"],
                "attempt": r["attempt"],
                "kind": r["kind"],
                "chunk_index": r["chunk_index"],
                "detail": json.loads(r["detail_json"]),
                "at": r["at"],
            }
            for r in rows
        ]

    # ------------------------------------------------------------------ claim

    def claim(self, plan: JobPlan) -> Claim:
        """Create the job, return it if final, or take it over to continue it."""
        now, now_s = self._now(), self.clock()
        lease = now_s + self.lease_s
        key_json = canonical_bytes(plan.key).decode()
        with self._tx() as conn:
            row = conn.execute("SELECT * FROM batch_jobs WHERE job_key=?", (plan.job_key,)).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO batch_jobs(job_key, case_id, candidate, release_id, bundle, input_digest,"
                    " key_json, n_rows, chunk_rows, n_chunks, row_ids_digest, state, attempt, owner_token,"
                    " owner_pid, owner_create_time, lease_expires_at, created_at, updated_at)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,'running',1,?,?,?,?,?,?)",
                    (
                        plan.job_key,
                        plan.case,
                        plan.candidate,
                        plan.release_id,
                        plan.bundle,
                        plan.input_digest,
                        key_json,
                        plan.n_rows,
                        plan.chunk_rows,
                        len(plan.chunks),
                        plan.row_ids_digest,
                        self.token,
                        self.pid,
                        self.create_time,
                        lease,
                        now,
                        now,
                    ),
                )
                conn.executemany(
                    "INSERT INTO batch_chunks(job_key, chunk_index, first_row, n_rows, row_ids_digest, state,"
                    " updated_at) VALUES (?,?,?,?,?,'pending',?)",
                    [
                        (plan.job_key, c.index, c.first_row, c.n_rows, c.row_ids_digest, now)
                        for c in plan.chunks
                    ],
                )
                self._event(
                    conn,
                    plan.job_key,
                    1,
                    "created",
                    detail={"rows": plan.n_rows, "chunks": len(plan.chunks), "chunk_rows": plan.chunk_rows},
                )
                created = conn.execute("SELECT * FROM batch_jobs WHERE job_key=?", (plan.job_key,)).fetchone()
                return Claim(_job(created), owned=True, resumed=False)
            if row["key_json"] != key_json:
                raise BatchIntegrityError(f"batch job {plan.job_key} was recorded with other key material")
            if row["state"] in FINAL_STATES:
                return Claim(_job(row), owned=False, resumed=False)
            if row["state"] == "running":
                alive = _process_alive(row["owner_pid"], row["owner_create_time"])
                within = row["lease_expires_at"] is not None and row["lease_expires_at"] > now_s
                if alive and within and row["owner_token"] == self.token and row["owner_pid"] == self.pid:
                    # this very owner (same token, same live process) asks again, e.g. a repeated
                    # delivery of the first activity of a workflow: nothing to take over, no new attempt
                    conn.execute(
                        "UPDATE batch_jobs SET lease_expires_at=?, updated_at=? WHERE job_key=?",
                        (lease, now, plan.job_key),
                    )
                    again = conn.execute(
                        "SELECT * FROM batch_jobs WHERE job_key=?", (plan.job_key,)
                    ).fetchone()
                    return Claim(_job(again), owned=True, resumed=int(row["attempt"]) > 1)
                if alive and within:
                    raise BatchInProgress(
                        f"batch job {plan.job_key} is running in process {row['owner_pid']} (lease until "
                        f"{datetime.fromtimestamp(row['lease_expires_at'], UTC).isoformat()})"
                    )
                reason = "lease_expired" if alive else "owner_gone"
            else:  # failed: the previous attempt ended with an error; continue from its committed chunks
                reason = "after_failure"
            if row["cancel_requested"]:  # an accepted cancel ends the job; it is never resumed
                self._cancel_now(conn, row, reason=reason)
                cancelled = conn.execute(
                    "SELECT * FROM batch_jobs WHERE job_key=?", (plan.job_key,)
                ).fetchone()
                return Claim(_job(cancelled), owned=False, resumed=False)
            attempt = int(row["attempt"]) + 1
            conn.execute(
                "UPDATE batch_jobs SET state='running', attempt=?, owner_token=?, owner_pid=?,"
                " owner_create_time=?, lease_expires_at=?, version=version+1, ended_at=NULL, updated_at=?"
                " WHERE job_key=? AND version=?",
                (attempt, self.token, self.pid, self.create_time, lease, now, plan.job_key, row["version"]),
            )
            self._event(
                conn,
                plan.job_key,
                attempt,
                "resumed",
                detail={"reason": reason, "previous_state": row["state"], "previous_attempt": row["attempt"]},
            )
            taken = conn.execute("SELECT * FROM batch_jobs WHERE job_key=?", (plan.job_key,)).fetchone()
            return Claim(_job(taken), owned=True, resumed=True)

    # ------------------------------------------------------------------ chunk transitions

    def begin_chunk(self, job_key: str, index: int) -> bool:
        """Count an attempt of a pending chunk and renew the lease. False: a cancel was requested."""
        now = self._now()
        with self._tx() as conn:
            job = self._owned(conn, job_key)
            if job["cancel_requested"]:
                return False
            cur = conn.execute(
                "UPDATE batch_chunks SET attempts=attempts+1, updated_at=? WHERE job_key=? AND chunk_index=?"
                " AND state='pending'",
                (now, job_key, index),
            )
            if cur.rowcount != 1:
                raise LostOwnership(f"chunk {index} of {job_key} is not pending")
            conn.execute(
                "UPDATE batch_jobs SET lease_expires_at=?, updated_at=? WHERE job_key=?",
                (self.clock() + self.lease_s, now, job_key),
            )
            self._event(conn, job_key, int(job["attempt"]), "chunk_started", chunk_index=index)
        return True

    def mark_written(
        self,
        job_key: str,
        index: int,
        *,
        output_file: str,
        output_digest: str,
        scored_rows: int,
        failed: Sequence[Mapping[str, Any]],
    ) -> None:
        now = self._now()
        with self._tx() as conn:
            job = self._owned(conn, job_key)
            cur = conn.execute(
                "UPDATE batch_chunks SET state='written', output_file=?, output_digest=?, scored_rows=?,"
                " failed_rows=?, failed_json=?, updated_at=?"
                " WHERE job_key=? AND chunk_index=? AND state='pending'",
                (
                    output_file,
                    output_digest,
                    scored_rows,
                    len(failed),
                    canonical_bytes([dict(f) for f in failed]).decode(),
                    now,
                    job_key,
                    index,
                ),
            )
            if cur.rowcount != 1:
                raise LostOwnership(f"chunk {index} of {job_key} is not pending")
            self._event(
                conn,
                job_key,
                int(job["attempt"]),
                "chunk_written",
                chunk_index=index,
                detail={"digest": output_digest, "scored_rows": scored_rows, "failed_rows": len(failed)},
            )

    def mark_committed(self, job_key: str, index: int) -> None:
        now = self._now()
        with self._tx() as conn:
            job = self._owned(conn, job_key)
            cur = conn.execute(
                "UPDATE batch_chunks SET state='committed', committed_at=?, updated_at=? WHERE job_key=?"
                " AND chunk_index=? AND state='written'",
                (now, now, job_key, index),
            )
            if cur.rowcount != 1:
                raise LostOwnership(f"chunk {index} of {job_key} is not written")
            conn.execute(
                "UPDATE batch_jobs SET lease_expires_at=?, updated_at=? WHERE job_key=?",
                (self.clock() + self.lease_s, now, job_key),
            )
            self._event(conn, job_key, int(job["attempt"]), "chunk_committed", chunk_index=index)

    def discard_chunk(self, job_key: str, index: int, reason: str) -> None:
        """Back to pending (an uncommitted chunk, or a committed one whose file is gone or changed)."""
        now = self._now()
        with self._tx() as conn:
            job = self._owned(conn, job_key)
            prev = conn.execute(
                "SELECT state, output_digest FROM batch_chunks WHERE job_key=? AND chunk_index=?",
                (job_key, index),
            ).fetchone()
            conn.execute(
                "UPDATE batch_chunks SET state='pending', output_file=NULL, output_digest=NULL,"
                " scored_rows=NULL, failed_rows=NULL, failed_json=NULL, committed_at=NULL, updated_at=?"
                " WHERE job_key=? AND chunk_index=?",
                (now, job_key, index),
            )
            self._event(
                conn,
                job_key,
                int(job["attempt"]),
                "chunk_discarded",
                chunk_index=index,
                detail={"reason": reason, "previous_state": prev["state"] if prev else None},
            )

    def note(self, job_key: str, kind: str, detail: Mapping[str, Any] | None = None) -> None:
        with self._tx() as conn:
            job = self._owned(conn, job_key)
            self._event(conn, job_key, int(job["attempt"]), kind, detail=detail)

    # ------------------------------------------------------------------ end of an attempt

    def finish(
        self,
        job_key: str,
        state: JobState,
        *,
        failed_rows: int | None = None,
        output_digest: str | None = None,
        manifest_path: str | None = None,
        manifest_digest: str | None = None,
        failed_manifest_path: str | None = None,
        failed_manifest_digest: str | None = None,
        error: str | None = None,
    ) -> JobRecord:
        """End this runner's attempt with `state` and give up ownership, in one transaction.

        An accepted cancel wins under the same write lock: a job whose `cancel_requested` is set
        ends `cancelled` (no output, no manifest recorded) whatever `state` was asked for, so a
        cancel that `request_cancel` accepted can never be followed by a completion."""
        if state == "running":
            raise ValueError("finish needs an end state")
        now = self._now()
        with self._tx() as conn:
            job = self._owned(conn, job_key)
            requested: str = state
            if job["cancel_requested"] and state != "cancelled":
                state, error = "cancelled", "cancel_requested"
                failed_rows = output_digest = manifest_path = manifest_digest = None
                failed_manifest_path = failed_manifest_digest = None
            conn.execute(
                "UPDATE batch_jobs SET state=?, owner_token=NULL, owner_pid=NULL, owner_create_time=NULL,"
                " lease_expires_at=NULL, failed_rows=?, output_digest=?, manifest_path=?, manifest_digest=?,"
                " failed_manifest_path=?, failed_manifest_digest=?, last_error=?, version=version+1,"
                " updated_at=?, ended_at=? WHERE job_key=?",
                (
                    state,
                    failed_rows,
                    output_digest,
                    manifest_path,
                    manifest_digest,
                    failed_manifest_path,
                    failed_manifest_digest,
                    error,
                    now,
                    now,
                    job_key,
                ),
            )
            detail: dict[str, Any] = {"failed_rows": failed_rows}
            if requested != state:
                detail["instead_of"] = requested
            if error:
                detail["error"] = error
            if output_digest:
                detail["output_digest"] = output_digest
            self._event(conn, job_key, int(job["attempt"]), state, detail=detail)
            ended = conn.execute("SELECT * FROM batch_jobs WHERE job_key=?", (job_key,)).fetchone()
        return _job(ended)

    def request_cancel(self, job_key: str) -> str | None:
        """Cancel a job. Returns:

        - `None`: no such job;
        - `"cancelled"`: cancelled now (an unowned unfinished job: failed, or its owner gone or past
          its lease) or before;
        - `"cancel_requested"`: a live owner runs it; it ends `cancelled` before its next chunk or,
          at the latest, in the transaction that would have completed it (`finish`), and nothing
          is published;
        - `"completed"` / `"tolerance_exceeded"`: too late, the job had already ended (unchanged).
        """
        now, now_s = self._now(), self.clock()
        with self._tx() as conn:
            row = conn.execute("SELECT * FROM batch_jobs WHERE job_key=?", (job_key,)).fetchone()
            if row is None:
                return None
            state: str = row["state"]
            if state in FINAL_STATES:
                return state
            live = (
                state == "running"
                and _process_alive(row["owner_pid"], row["owner_create_time"])
                and (row["lease_expires_at"] or 0) > now_s
            )
            if live and row["cancel_requested"]:
                return "cancel_requested"
            if live:
                conn.execute(
                    "UPDATE batch_jobs SET cancel_requested=1, updated_at=? WHERE job_key=?", (now, job_key)
                )
                self._event(conn, job_key, int(row["attempt"]), "cancel_requested")
                return "cancel_requested"
            self._cancel_now(conn, row, reason="not_running")
            return "cancelled"

    def _cancel_now(self, conn: sqlite3.Connection, row: sqlite3.Row, *, reason: str) -> None:
        now = self._now()
        conn.execute(
            "UPDATE batch_jobs SET state='cancelled', cancel_requested=1, owner_token=NULL,"
            " owner_pid=NULL, owner_create_time=NULL, lease_expires_at=NULL, failed_rows=NULL,"
            " output_digest=NULL, manifest_path=NULL, manifest_digest=NULL, failed_manifest_path=NULL,"
            " failed_manifest_digest=NULL, last_error='cancel_requested', version=version+1,"
            " updated_at=?, ended_at=? WHERE job_key=?",
            (now, now, row["job_key"]),
        )
        self._event(
            conn,
            row["job_key"],
            int(row["attempt"]),
            "cancelled",
            detail={"previous_state": row["state"], "reason": reason},
        )

    # ------------------------------------------------------------------ reconciliation support

    @contextmanager
    def locked(self) -> Generator[sqlite3.Connection]:
        """The ledger write lock (an IMMEDIATE transaction) around a reconciliation: no runner can
        commit a state change of any job meanwhile."""
        with self._tx() as conn:
            yield conn

    def job_in(self, conn: sqlite3.Connection, job_key: str) -> JobRecord | None:
        row = conn.execute("SELECT * FROM batch_jobs WHERE job_key=?", (job_key,)).fetchone()
        return _job(row) if row is not None else None

    def record(
        self, conn: sqlite3.Connection, job: JobRecord, kind: str, detail: Mapping[str, Any] | None = None
    ) -> None:
        """An event inside `locked()` (reconciliation of files, not a state change)."""
        self._event(conn, job.job_key, job.attempt, kind, detail=detail)


def load_job(db_path: Path, job_key: str) -> JobRecord | None:
    """Read one job from the ledger (a plain read: no migration, no write lock)."""
    if not db_path.is_file():
        return None
    conn = sqlite3.connect(db_path, timeout=BUSY_TIMEOUT_S)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("SELECT * FROM batch_jobs WHERE job_key=?", (job_key,)).fetchone()
    except sqlite3.OperationalError:  # no batch tables yet
        return None
    finally:
        conn.close()
    return _job(row) if row is not None else None
