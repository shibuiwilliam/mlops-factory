"""Asynchronous inference jobs: the SQLite state and the HTTP-facing service (V04, ADR-0070 D, 16).

    POST   /v1/jobs        {"records": [...]}  ->  202 {"job_id", "state": "queued", ...}
    GET    /v1/jobs/{id}                       ->  200 the job (and, when it succeeded, its result)
    DELETE /v1/jobs/{id}                       ->  200 the job, now `cancelled` (final)

This module holds the part that does not know Temporal (`orchestration/inference.py` is the workflow, the
activities and the Temporal `JobSubmitter`; `serving/app.py` mounts the routes):

- `JobStore`: the job state in SQLite (`.factory/inference-jobs/jobs.sqlite`, WAL, synchronous=FULL), the
  SOURCE OF TRUTH of every job. Temporal is the execution history. The input of a job and its result live in
  files next to it (directory 0700, files 0600), never in the database, never in a Temporal payload, a log or
  an event: the database and the events hold digests, counts, closed reason codes and file references.
- `JobService`: authentication (the owner), limits, idempotency and the hand-over to the `JobSubmitter`.

States: `queued` -> `running` -> `succeeded` | `failed` | `cancelled` | `expired`. A final state is never
left, except that a `succeeded` job becomes `expired` when its result retention ends (the result file is
removed; the fact that it succeeded stays in the events and in `result_digest`). Every transition is one
compare-and-swap in one IMMEDIATE transaction, so two writers (the API process, the worker's activity)
cannot both win:

- `cancelled` is final: an activity that finishes after the cancel finds the job no longer `running`, its
  result is discarded (the file is removed) and never published. A job already `succeeded`/`failed`/`expired`
  cannot be cancelled (409 `job_final`); cancelling a cancelled job is a no-op that answers the same.
- `DELETE` of a job that SUCCEEDED erases its result at once (the owner's right): the state becomes `deleted`
  (reason `deleted_by_owner`), the file is removed, the row stays as a tombstone with the outcome digest. A
  job that failed or expired has nothing to erase (409 `job_final`).
- `expired` has two reasons: `deadline` (the job did not finish within `deadline_s` of its acceptance) and
  `retention` (the result was kept `result_ttl_s` after it was made). Expiry is applied lazily on every read
  and write and by `sweep()`; a clock that is injected makes it testable.

Limits (explicit refusals, nothing is truncated or queued silently): `max_active_jobs` queued+running jobs in
all (429 `too_many_jobs`), `max_active_per_owner`, `max_records` records and `max_input_bytes` bytes of input
(413), a retention for results (`result_ttl_s`) and a deadline. They are DESIGN CAPS per profile
(`JobLimits.for_profile`), not measurements: nobody measured the memory of a stored job.

Owner and authentication: a job belongs to the actor whose token created it (`approval.tokens`: the existing
actor registry, `Authorization: Bearer fct_...`). Status, result and cancel need the same actor's token; for
anyone else a job does not exist (404, the same answer as for an unknown id, so ids cannot be probed). The job
id is 96 random bits.

Lifetime of an idempotency key: `(owner, Idempotency-Key)` is unique for as long as the job's row exists, that
is until `row_keep_s` (7 days) after the job ended; then the row and its events are pruned and the key is
reusable. A job whose workflow could not be started is taken back at once (503, row and input deleted, nothing
accepted), so its key is reusable immediately. A cancelled, failed or expired job keeps its key until
pruned: a resend answers that job (it is never silently run again); use a new key to run the records again.

Housekeeping: `JobStore.sweep()` expires what is due (queued/running past the deadline, results past
`result_ttl_s`), removes the result and input files that are not needed any more, removes orphan files and
prunes old rows. It runs when the service recovers at start and every `sweep_interval_s` in the app's lifespan
task, so a result file is removed after its retention although nobody reads the job. Any read or write also
applies expiry to the job it touches. `result_digest` is keyed like the input digest.

Limitations: the endpoint lives on the port of each serving worker started with `--jobs on` (the supervisor
does not start workers with it); a job is ONE routed request, so its size is bounded by the predictor's
`max_batch` (use the batch workflow for more); the job's Temporal workflow needs the pipeline worker running.

Idempotency: `(owner, Idempotency-Key)` is unique. The same key with the same input returns the same job; the
same key with another input is 409 `idempotency_key_reused`. The input digest is an HMAC under a key of this
store (`job.key`, 0600): a plain hash of a short text could be reversed with a dictionary.

Nothing from a request reaches a log: only job ids, states, counts and exception class names.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import sqlite3
import stat
import time
import uuid
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Protocol, get_args

from mlops_factory.canonical import canonical_bytes
from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.control.db import connect, write_tx
from mlops_factory.paths import FactoryPaths

log = logging.getLogger("mlops_factory.serving.jobs")

JOBS_DIR = "inference-jobs"
DB_NAME = "jobs.sqlite"
KEY_NAME = "job.key"
INPUTS = "inputs"
RESULTS = "results"
SCHEMA_VERSION = 1
KEY_BYTES = 32
KEY_WAIT_S = 2.0  # how long a short job.key is waited for (a concurrent creator)
ORPHAN_AGE_S = 300.0  # a file without a row is removed once it is this old (a crash between file and row)
DEFAULT_START_TIMEOUT_S = 10.0
DEFAULT_SWEEP_INTERVAL_S = 60.0

JOB_ID = re.compile(r"ij-\d{10}-\d{10}-\d{9}")
IDEMPOTENCY_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:\-]{0,127}")
_CODE = re.compile(r"[a-z0-9_.:\-]{0,64}")
_DIGEST_FORMS = re.compile(r"(sha256|hmac-sha256:[0-9a-f]{16}):[0-9a-f]{64}")

JobState = Literal["queued", "running", "succeeded", "failed", "cancelled", "expired", "deleted"]
STATES: tuple[str, ...] = ("queued", "running", "succeeded", "failed", "cancelled", "expired", "deleted")
ACTIVE: tuple[str, ...] = ("queued", "running")
FINAL: tuple[str, ...] = ("succeeded", "failed", "cancelled", "expired", "deleted")

# A closed vocabulary: every value is at most three word-like tokens (the Temporal payload guard accepts it).
JobReason = Literal[
    "completed",
    "cancelled_by_owner",
    "deleted_by_owner",
    "record_missing",
    "workflow_cancelled",
    "deadline",
    "retention",
    "record_unavailable",
    "invalid_input",
    "too_large",
    "release_mismatch",
    "upstream_refused",
    "upstream_unavailable",
    "predict_failed",
    "bad_answer",
    "candidate_unverified",
    "kill_switch",
    "training_active",
    "input_lost",
    "result_lost",
    "worker_lost",
    "workflow_lost",
    "workflow_ended",
    "workflow_unavailable",
    "activity_failed",
    "timeout",
    "already_final",
]
REASONS: tuple[str, ...] = get_args(JobReason)

# design caps per profile: (max_active_jobs, max_active_per_owner); NOT measurements
_PROFILE_CAPS: dict[str, tuple[int, int]] = {"lite": (4, 2), "standard": (8, 4), "extended": (16, 8)}


class JobRejected(Exception):
    """A request the job API refuses; the app answers it with this status and code."""

    def __init__(self, status: int, code: str, detail: str, *, retry_after: int | None = None) -> None:
        super().__init__(detail)
        self.status = status
        self.code = code
        self.detail = detail
        self.retry_after = retry_after


class JobStoreError(RuntimeError):
    """The job database or its directory cannot be used (the API answers 503, nothing is accepted)."""


class ResultLost(RuntimeError):
    """The stored result of a succeeded job is missing or does not match its digest."""


class ResultUnreadable(RuntimeError):
    """The result file exists but cannot be read now (permissions, I/O): transient, the job is untouched."""


class InputLost(RuntimeError):
    """The stored input of a job that is not final is missing or does not match its digest."""


@dataclass(frozen=True)
class JobLimits:
    max_active_jobs: int = 8
    max_active_per_owner: int = 4
    max_records: int = 256
    max_input_bytes: int = 1 << 20  # the router's default body limit: a bigger job could not be sent
    result_ttl_s: float = 3600.0
    deadline_s: float = 900.0
    row_keep_s: float = 7 * 24 * 3600.0
    max_result_bytes: int = 8 << 20

    def __post_init__(self) -> None:
        for name in ("max_active_jobs", "max_active_per_owner", "max_records", "max_input_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer, got {value!r}")
        for name in ("result_ttl_s", "deadline_s", "row_keep_s", "max_result_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float) or not value > 0:
                raise ValueError(f"{name} must be positive, got {value!r}")
        if self.max_active_per_owner > self.max_active_jobs:
            raise ValueError("max_active_per_owner cannot exceed max_active_jobs")

    @classmethod
    def for_profile(cls, profile: str) -> JobLimits:
        """The profile's design caps (unknown profile: ValueError, never a default)."""
        try:
            jobs, per_owner = _PROFILE_CAPS[profile]
        except KeyError:
            raise ValueError(f"unknown profile {profile!r}") from None
        return cls(max_active_jobs=jobs, max_active_per_owner=per_owner)

    def public(self) -> dict[str, Any]:
        return {
            "max_active_jobs": self.max_active_jobs,
            "max_active_per_owner": self.max_active_per_owner,
            "max_records": self.max_records,
            "max_input_bytes": self.max_input_bytes,
            "result_ttl_s": self.result_ttl_s,
            "deadline_s": self.deadline_s,
        }


# ----------------------------------------------------------------------------- the record


@dataclass(frozen=True)
class JobRecord:
    job_id: str
    owner: str
    idempotency_key: str
    case: str
    state: str
    reason: str | None
    http_status: int | None
    n_records: int
    attempt: int
    workflow_id: str | None
    release_id: str | None
    candidate: str | None
    model_version: int | None
    result_ref: str | None
    result_digest: str | None
    result_bytes: int | None
    result_ttl_s: float
    created_epoch: float
    deadline_epoch: float
    started_epoch: float | None
    finished_epoch: float | None
    expires_epoch: float | None

    @property
    def final(self) -> bool:
        return self.state in FINAL


def _iso(epoch: float | None) -> str | None:
    if epoch is None:
        return None
    return datetime.fromtimestamp(epoch, UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _record(row: sqlite3.Row) -> JobRecord:
    return JobRecord(
        job_id=row["job_id"],
        owner=row["owner"],
        idempotency_key=row["idempotency_key"],
        case=row["case_id"],
        state=row["state"],
        reason=row["reason"],
        http_status=row["http_status"],
        n_records=row["n_records"],
        attempt=row["attempt"],
        workflow_id=row["workflow_id"],
        release_id=row["release_id"],
        candidate=row["candidate"],
        model_version=row["model_version"],
        result_ref=row["result_ref"],
        result_digest=row["result_digest"],
        result_bytes=row["result_bytes"],
        result_ttl_s=row["result_ttl_s"],
        created_epoch=row["created_epoch"],
        deadline_epoch=row["deadline_epoch"],
        started_epoch=row["started_epoch"],
        finished_epoch=row["finished_epoch"],
        expires_epoch=row["expires_epoch"],
    )


def public_view(record: JobRecord, *, result: bytes | None = None) -> dict[str, Any]:
    """The job as the API shows it (no owner, no key, no file name). `result` is the stored response body
    of a succeeded job (the same JSON `POST /v1/predict` answers)."""
    out: dict[str, Any] = {
        "job_id": record.job_id,
        "state": record.state,
        "reason": record.reason,
        "http_status": record.http_status,
        "case": record.case,
        "n_records": record.n_records,
        "attempt": record.attempt,
        "release_id": record.release_id,
        "candidate": record.candidate,
        "model_version": record.model_version,
        "created_at": _iso(record.created_epoch),
        "deadline_at": _iso(record.deadline_epoch),
        "finished_at": _iso(record.finished_epoch),
        "result_expires_at": _iso(record.expires_epoch),
        "result_digest": record.result_digest,
        "status_url": f"/v1/jobs/{record.job_id}",
    }
    if result is not None:
        out["result"] = json.loads(result)
    return out


@dataclass(frozen=True)
class Created:
    record: JobRecord
    replayed: bool


# ----------------------------------------------------------------------------- files


def _write_private(path: Path, data: bytes) -> None:
    """Atomically (temporary file, fsync, rename), mode 0600."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def _remove(path: Path) -> None:
    with contextlib.suppress(FileNotFoundError):
        path.unlink()


def _safe_detail(detail: Mapping[str, Any]) -> str:
    """The detail of an event: ints, bools, closed codes and digests only. Anything else raises: an event
    can never carry request or result text by construction."""
    out: dict[str, Any] = {}
    for key, value in detail.items():
        if not _CODE.fullmatch(key):
            raise ValueError("an event key must be a short code")
        if (
            value is None
            or isinstance(value, bool | int)
            or (isinstance(value, str) and (_CODE.fullmatch(value) or _DIGEST_FORMS.fullmatch(value)))
        ):
            out[key] = value
        else:
            raise ValueError(f"event field {key!r} is not a code, a digest or a number")
    return json.dumps(out, sort_keys=True, separators=(",", ":"))


_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS inference_jobs (
      job_id TEXT PRIMARY KEY,
      owner TEXT NOT NULL,
      idempotency_key TEXT NOT NULL,
      client_key INTEGER NOT NULL,
      case_id TEXT NOT NULL,
      input_digest TEXT NOT NULL,
      input_ref TEXT,
      n_records INTEGER NOT NULL CHECK (n_records > 0),
      state TEXT NOT NULL CHECK (
        state IN ('queued','running','succeeded','failed','cancelled','expired','deleted')),
      reason TEXT,
      http_status INTEGER,
      attempt INTEGER NOT NULL DEFAULT 0,
      workflow_id TEXT,
      release_id TEXT,
      candidate TEXT,
      model_version INTEGER,
      result_ref TEXT,
      result_digest TEXT,
      result_bytes INTEGER,
      result_ttl_s REAL NOT NULL,
      created_epoch REAL NOT NULL,
      deadline_epoch REAL NOT NULL,
      started_epoch REAL,
      finished_epoch REAL,
      expires_epoch REAL,
      version INTEGER NOT NULL DEFAULT 0,
      UNIQUE (owner, idempotency_key),
      CHECK ((state = 'succeeded') = (result_ref IS NOT NULL) OR state IN ('expired','deleted'))
    )
    """,
    "CREATE INDEX IF NOT EXISTS inference_jobs_state ON inference_jobs(state)",
    """
    CREATE TABLE IF NOT EXISTS inference_job_events (
      seq INTEGER PRIMARY KEY AUTOINCREMENT,
      job_id TEXT NOT NULL,
      at_epoch REAL NOT NULL,
      kind TEXT NOT NULL,
      detail_json TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS inference_job_events_job ON inference_job_events(job_id)",
    """
    CREATE TRIGGER IF NOT EXISTS inference_job_events_no_update BEFORE UPDATE ON inference_job_events
    BEGIN
      SELECT RAISE(ABORT, 'job events are append-only');
    END
    """,
)


class JobStore:
    """The job state of one project. Every method opens its own connection (thread-safe, process-safe)."""

    def __init__(
        self,
        directory: Path,
        *,
        limits: JobLimits | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.directory = Path(directory)
        self.limits = limits or JobLimits()
        self._clock = clock
        self.db_path = self.directory / DB_NAME
        try:
            for sub in ("", INPUTS, RESULTS):
                d = self.directory / sub if sub else self.directory
                d.mkdir(parents=True, exist_ok=True)
                os.chmod(d, 0o700)
            self._key = self._load_key()
            self._migrate()
        except (OSError, sqlite3.Error) as exc:
            raise JobStoreError(f"the job store cannot be opened ({type(exc).__name__})") from exc

    @classmethod
    def open(
        cls, paths: FactoryPaths, *, limits: JobLimits | None = None, clock: Callable[[], float] = time.time
    ) -> JobStore:
        return cls(paths.factory / JOBS_DIR, limits=limits, clock=clock)

    # -------------------------------------------------------------- setup

    def _load_key(self) -> bytes:
        """The digest key: created atomically (a private temporary file, fsynced, then hard-linked into place,
        so a concurrent opener never sees a partial file and the first creator wins), then read with the mode
        checked. A short file is waited for briefly (`KEY_WAIT_S`); an empty file that stays empty is refused
        with the remedy (it can only be left by something other than this code)."""
        path = self.directory / KEY_NAME
        if not path.exists():
            tmp = self.directory / f".{KEY_NAME}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                with os.fdopen(fd, "wb") as fh:
                    fh.write(secrets.token_bytes(KEY_BYTES))
                    fh.flush()
                    os.fsync(fh.fileno())
                with contextlib.suppress(FileExistsError):
                    os.link(tmp, path)
            finally:
                with contextlib.suppress(OSError):
                    tmp.unlink()
        deadline = time.monotonic() + KEY_WAIT_S
        while True:
            st = path.lstat()
            if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
                raise JobStoreError("the job digest key is not a private regular file of this user")
            data = path.read_bytes()
            if len(data) == KEY_BYTES:
                return data
            if len(data) > KEY_BYTES or time.monotonic() >= deadline:
                raise JobStoreError(
                    f"the job digest key {path} has {len(data)} bytes, not {KEY_BYTES}; if no job "
                    "matters, remove the file (a new key is made) and open the store again"
                )
            time.sleep(0.05)

    @contextlib.contextmanager
    def _conn(self) -> Generator[sqlite3.Connection]:
        conn = connect(self.db_path)
        try:
            yield conn
        finally:
            conn.close()

    def _migrate(self) -> None:
        with self._conn() as conn:
            version = int(conn.execute("PRAGMA user_version").fetchone()[0])
            if version > SCHEMA_VERSION:
                raise JobStoreError(f"the job database has schema version {version}, newer than this code")
            if version < SCHEMA_VERSION:
                with write_tx(conn):
                    for stmt in _SCHEMA:
                        conn.execute(stmt)
                    conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    # -------------------------------------------------------------- helpers

    def now(self) -> float:
        return float(self._clock())

    def _digest(self, canonical: bytes) -> str:
        key_id = hmac.new(self._key, b"factory.inference.job.key-id", hashlib.sha256).hexdigest()[:16]
        mac = hmac.new(self._key, b"factory.inference.job.input\n" + canonical, hashlib.sha256).hexdigest()
        return f"hmac-sha256:{key_id}:{mac}"

    def _result_digest(self, body: bytes) -> str:
        """Keyed like the input digest: a plain hash of a short result (a label) could be reversed."""
        key_id = hmac.new(self._key, b"factory.inference.job.key-id", hashlib.sha256).hexdigest()[:16]
        mac = hmac.new(self._key, b"factory.inference.job.result\n" + body, hashlib.sha256).hexdigest()
        return f"hmac-sha256:{key_id}:{mac}"

    def _input_path(self, name: str) -> Path:
        return self.directory / INPUTS / name

    def _result_path(self, name: str) -> Path:
        return self.directory / RESULTS / name

    @staticmethod
    def _event(conn: sqlite3.Connection, job_id: str, kind: str, at: float, **detail: Any) -> None:
        conn.execute(
            "INSERT INTO inference_job_events(job_id, at_epoch, kind, detail_json) VALUES (?,?,?,?)",
            (job_id, at, kind, _safe_detail(detail)),
        )

    @staticmethod
    def _row(conn: sqlite3.Connection, job_id: str) -> sqlite3.Row | None:
        row: sqlite3.Row | None = conn.execute(
            "SELECT * FROM inference_jobs WHERE job_id=?", (job_id,)
        ).fetchone()
        return row

    @staticmethod
    def _new_id() -> str:
        n = secrets.randbits(96)
        digits = str(n).zfill(29)
        return f"ij-{digits[:10]}-{digits[10:20]}-{digits[20:]}"

    # -------------------------------------------------------------- create

    def create(
        self,
        *,
        owner: str,
        case: str,
        records: Sequence[Mapping[str, Any]],
        client_key: str | None,
    ) -> Created:
        """Accept a job: limits, idempotency, then the row, its input file and the `created` event in one
        transaction. A replay of `(owner, key)` with the same input returns the existing job."""
        if case not in CASES:
            raise JobRejected(422, "unknown_case", "the case is not one of the six cases")
        if not owner or len(owner) > 128:
            raise JobRejected(401, "unauthorized", "a job needs an owner")
        if client_key is not None and not IDEMPOTENCY_KEY.fullmatch(client_key):
            raise JobRejected(
                400,
                "invalid_idempotency_key",
                "Idempotency-Key must be one token of 1-128 characters [A-Za-z0-9._:-]",
            )
        n = len(records)
        lim = self.limits
        if n < 1:
            raise JobRejected(422, "invalid_input", "a job needs at least one record")
        if n > lim.max_records:
            raise JobRejected(
                413, "too_many_records", f"{n} records exceed the job limit of {lim.max_records}"
            )
        canonical = canonical_bytes([dict(r) for r in records])
        if len(canonical) > lim.max_input_bytes:
            raise JobRejected(
                413, "payload_too_large", f"a job input is limited to {lim.max_input_bytes} bytes"
            )
        digest = self._digest(canonical)
        key = client_key or "ik-" + uuid.uuid4().hex
        job_id = self._new_id()
        name = f"{job_id}.json"
        with self._conn() as conn:
            now = self.now()
            self._sweep(conn, now)
            try:
                with write_tx(conn):
                    row = conn.execute(
                        "SELECT * FROM inference_jobs WHERE owner=? AND idempotency_key=?", (owner, key)
                    ).fetchone()
                    if row is not None:
                        if not hmac.compare_digest(row["input_digest"], digest):
                            raise JobRejected(
                                409,
                                "idempotency_key_reused",
                                "this Idempotency-Key was used for another input",
                            )
                        return Created(_record(row), True)
                    active = conn.execute(
                        "SELECT count(*) AS n, sum(owner=?) AS mine FROM inference_jobs"
                        " WHERE state IN ('queued','running')",
                        (owner,),
                    ).fetchone()
                    if int(active["n"]) >= lim.max_active_jobs:
                        raise JobRejected(
                            429,
                            "too_many_jobs",
                            f"{lim.max_active_jobs} jobs are already queued or running; retry later",
                            retry_after=5,
                        )
                    if int(active["mine"] or 0) >= lim.max_active_per_owner:
                        raise JobRejected(
                            429,
                            "too_many_jobs",
                            f"{lim.max_active_per_owner} jobs of this owner are already queued or running",
                            retry_after=5,
                        )
                    conn.execute(
                        "INSERT INTO inference_jobs(job_id, owner, idempotency_key, client_key, case_id,"
                        " input_digest, input_ref, n_records, state, result_ttl_s, created_epoch,"
                        " deadline_epoch) VALUES (?,?,?,?,?,?,?,?,'queued',?,?,?)",
                        (
                            job_id,
                            owner,
                            key,
                            int(client_key is not None),
                            case,
                            digest,
                            name,
                            n,
                            lim.result_ttl_s,
                            now,
                            now + lim.deadline_s,
                        ),
                    )
                    _write_private(self._input_path(name), canonical)
                    self._event(conn, job_id, "created", now, n_records=n, digest=digest)
                    created = _record(self._row(conn, job_id))  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
            except BaseException:
                _remove(self._input_path(name))
                raise
        return Created(created, False)

    # -------------------------------------------------------------- reads

    def get(self, owner: str, job_id: str) -> JobRecord | None:
        """The owner's job (expiry applied), or None: an unknown id and another owner's job look the same."""
        if not JOB_ID.fullmatch(job_id):
            return None
        with self._conn() as conn:
            self._sweep(conn, self.now(), only=job_id)
            row = self._row(conn, job_id)
        if row is None or not hmac.compare_digest(str(row["owner"]), owner):
            return None
        return _record(row)

    def peek(self, job_id: str) -> JobRecord | None:
        """The job without an owner check (the activity's own read; never reachable from the API)."""
        with self._conn() as conn:
            row = self._row(conn, job_id)
        return None if row is None else _record(row)

    def read_result(self, record: JobRecord) -> bytes:
        """The stored response body of a succeeded job, checked against its digest (ResultLost)."""
        if record.state != "succeeded" or record.result_digest is None or record.result_ref is None:
            raise ResultLost("the job has no result")
        try:
            data = self._result_path(str(record.result_ref)).read_bytes()
        except FileNotFoundError:
            raise ResultLost("the result file is missing") from None
        except OSError:  # permissions, I/O: not proof that the result is gone
            raise ResultUnreadable("the result file cannot be read now") from None
        if not hmac.compare_digest(self._result_digest(data), record.result_digest):
            raise ResultLost("the result file does not match its digest")
        return data

    def read_input(self, record: JobRecord) -> list[dict[str, Any]]:
        """The input records of a job that is not final, checked against its HMAC digest (`InputLost` for a
        missing or altered input: the activity then reports `input_lost`)."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT input_ref, input_digest FROM inference_jobs WHERE job_id=?", (record.job_id,)
            ).fetchone()
        if row is None or row["input_ref"] is None:
            raise InputLost("the input is gone")
        try:
            data = self._input_path(str(row["input_ref"])).read_bytes()
        except OSError:
            raise InputLost("the input file is missing") from None
        if not hmac.compare_digest(self._digest(data), str(row["input_digest"])):
            raise InputLost("the input file does not match its digest")
        records = json.loads(data)
        if not isinstance(records, list):
            raise InputLost("the input file is not a list")
        return [dict(r) for r in records]

    def unfinished(self) -> list[JobRecord]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM inference_jobs WHERE state IN ('queued','running') ORDER BY created_epoch"
            ).fetchall()
        return [_record(r) for r in rows]

    def active_count(self) -> int:
        with self._conn() as conn:
            return int(
                conn.execute(
                    "SELECT count(*) FROM inference_jobs WHERE state IN ('queued','running')"
                ).fetchone()[0]
            )

    def events(self, job_id: str | None = None) -> list[dict[str, Any]]:
        """The events (oldest first): kind, time and a detail of codes, digests and numbers."""
        sql = "SELECT job_id, kind, at_epoch, detail_json FROM inference_job_events"
        args: tuple[Any, ...] = ()
        if job_id is not None:
            sql += " WHERE job_id=?"
            args = (job_id,)
        with self._conn() as conn:
            rows = conn.execute(sql + " ORDER BY seq", args).fetchall()
        return [
            {
                "job_id": r["job_id"],
                "kind": r["kind"],
                "at_epoch": r["at_epoch"],
                "detail": json.loads(r["detail_json"]),
            }
            for r in rows
        ]

    # -------------------------------------------------------------- transitions

    def set_workflow(self, job_id: str, workflow_id: str) -> None:
        with self._conn() as conn, write_tx(conn):
            conn.execute(
                "UPDATE inference_jobs SET workflow_id=?, version=version+1 WHERE job_id=?",
                (workflow_id, job_id),
            )

    def claim_run(self, job_id: str) -> JobRecord | None:
        """The activity begins (or repeats) an attempt: `queued`/`running` -> `running`, attempt + 1. None
        when the job is final or past its deadline (then it is `expired`)."""
        with self._conn() as conn:
            now = self.now()
            self._sweep(conn, now, only=job_id)
            with write_tx(conn):
                cur = conn.execute(
                    "UPDATE inference_jobs SET state='running', attempt=attempt+1,"
                    " started_epoch=COALESCE(started_epoch, ?), version=version+1"
                    " WHERE job_id=? AND state IN ('queued','running')",
                    (now, job_id),
                )
                row = self._row(conn, job_id)
                if cur.rowcount != 1 or row is None:
                    return None
                self._event(conn, job_id, "attempt_started", now, attempt=int(row["attempt"]))
                return _record(row)

    def note_attempt_failed(self, job_id: str, reason: str, http_status: int | None) -> None:
        """A transient failure that will be retried (an event only: the job stays `running`)."""
        with self._conn() as conn, write_tx(conn):
            self._event(conn, job_id, "attempt_failed", self.now(), reason=reason, http_status=http_status)

    def finish_success(
        self, job_id: str, body: bytes, *, release_id: str, candidate: str, model_version: int | None
    ) -> bool:
        """`running` -> `succeeded` with the stored response body. False (nothing published, the result file
        removed) when the job is no longer `running`: cancelled, expired or failed meanwhile."""
        if len(body) > self.limits.max_result_bytes:
            return self.finish_failure(job_id, "bad_answer", 502)
        # a name of its own per writer: a loser of the race removes only the file it wrote
        name = f"{job_id}.{secrets.token_hex(6)}.json"
        digest = self._result_digest(body)
        _write_private(self._result_path(name), body)
        committed = False
        late = False
        try:
            with self._conn() as conn:
                now = self.now()
                with write_tx(conn):
                    row = self._row(conn, job_id)
                    if row is None or row["state"] != "running":
                        return False
                    if now > float(row["deadline_epoch"]):
                        # past its deadline: the job ends `expired` (in this transaction, whether or not
                        # anyone read it meanwhile) and the late result is discarded
                        late = True
                        conn.execute(
                            "UPDATE inference_jobs SET state='expired', reason='deadline', input_ref=NULL,"
                            " finished_epoch=?, version=version+1 WHERE job_id=? AND state='running'",
                            (now, job_id),
                        )
                        self._event(conn, job_id, "expired", now, reason="deadline")
                    else:
                        self._publish(
                            conn, row, name, digest, body, release_id, candidate, model_version, now
                        )
                committed = not late  # the transaction committed
        finally:
            if not committed:
                _remove(self._result_path(name))
        _remove(self._input_path(f"{job_id}.json"))
        return not late

    @staticmethod
    def _publish(
        conn: sqlite3.Connection,
        row: sqlite3.Row,
        name: str,
        digest: str,
        body: bytes,
        release_id: str,
        candidate: str,
        model_version: int | None,
        now: float,
    ) -> None:
        job_id = row["job_id"]
        conn.execute(
            "UPDATE inference_jobs SET state='succeeded', reason='completed', release_id=?,"
            " candidate=?, model_version=?, result_ref=?, result_digest=?, result_bytes=?,"
            " finished_epoch=?, expires_epoch=?, input_ref=NULL, version=version+1"
            " WHERE job_id=? AND state='running'",
            (
                release_id,
                candidate,
                model_version,
                name,
                digest,
                len(body),
                now,
                now + float(row["result_ttl_s"]),
                job_id,
            ),
        )
        JobStore._event(conn, job_id, "succeeded", now, digest=digest, n_bytes=len(body))

    def mark_result_lost(self, job_id: str) -> bool:
        """A `succeeded` job whose result is missing or altered becomes `failed` (`result_lost`): never a
        success without a result."""
        with self._conn() as conn:
            now = self.now()
            with write_tx(conn):
                row = self._row(conn, job_id)
                if row is None or row["state"] != "succeeded":
                    return False
                conn.execute(
                    "UPDATE inference_jobs SET state='failed', reason='result_lost', result_ref=NULL,"
                    " version=version+1 WHERE job_id=? AND state='succeeded'",
                    (job_id,),
                )
                self._event(conn, job_id, "failed", now, reason="result_lost")
        if row["result_ref"]:
            _remove(self._result_path(str(row["result_ref"])))
        return True

    def finish_failure(self, job_id: str, reason: str, http_status: int | None = None) -> bool:
        """`queued`/`running` -> `failed` with a closed reason. False when the job is already final."""
        if reason not in REASONS:
            raise ValueError("unknown job reason")
        return self._end(job_id, "failed", reason, http_status, "failed")

    def system_cancel(self, job_id: str, reason: str = "workflow_cancelled") -> bool:
        """The workflow was cancelled from outside: the job is `cancelled` (final) unless already final."""
        if reason not in REASONS:
            raise ValueError("unknown job reason")
        return self._end(job_id, "cancelled", reason, None, "cancelled")

    def _end(self, job_id: str, state: str, reason: str, http_status: int | None, kind: str) -> bool:
        name = f"{job_id}.json"
        with self._conn() as conn:
            now = self.now()
            with write_tx(conn):
                cur = conn.execute(
                    "UPDATE inference_jobs SET state=?, reason=?, http_status=?, finished_epoch=?,"
                    " input_ref=NULL, version=version+1 WHERE job_id=? AND state IN ('queued','running')",
                    (state, reason, http_status, now, job_id),
                )
                if cur.rowcount != 1:
                    return False
                self._event(conn, job_id, kind, now, reason=reason, http_status=http_status)
        _remove(self._input_path(name))
        return True

    def cancel(self, owner: str, job_id: str) -> JobRecord:
        """`DELETE`: the owner cancels a job that has not ended (final), or erases the result of a job that
        succeeded (the row stays as a `deleted` tombstone with its outcome digest; the file is removed).
        Repeating either answers the same. A job that failed or expired has nothing to erase and keeps its
        outcome: 409 `job_final`."""
        if self.get(owner, job_id) is None:
            raise JobRejected(404, "job_not_found", "no such job")
        self._end(job_id, "cancelled", "cancelled_by_owner", None, "cancelled")
        record = self.peek(job_id)
        if record is None:  # pragma: no cover - rows are only pruned long after they end
            raise JobRejected(404, "job_not_found", "no such job")
        if record.state == "succeeded":
            self._erase(job_id)
            record = self.peek(job_id) or record
        if record.state not in ("cancelled", "deleted"):
            raise JobRejected(
                409,
                "job_final",
                f"the job already ended as {record.state}; there is nothing to cancel or erase",
            )
        return record

    def _erase(self, job_id: str) -> bool:
        with self._conn() as conn:
            now = self.now()
            with write_tx(conn):
                row = self._row(conn, job_id)
                if row is None or row["state"] != "succeeded":
                    return False
                conn.execute(
                    "UPDATE inference_jobs SET state='deleted', reason='deleted_by_owner', result_ref=NULL,"
                    " version=version+1 WHERE job_id=? AND state='succeeded'",
                    (job_id,),
                )
                self._event(conn, job_id, "deleted", now, reason="deleted_by_owner")
        if row["result_ref"]:
            _remove(self._result_path(str(row["result_ref"])))
        return True

    def discard_unstarted(self, job_id: str) -> bool:
        """Take back a job whose workflow could not be started, if nothing has run it (`queued`, attempt 0):
        the row, its events and its input file are deleted, so the Idempotency-Key is free again. False when
        an attempt began meanwhile (the start had in fact reached the engine): the caller fails the job."""
        with self._conn() as conn, write_tx(conn):
            cur = conn.execute(
                "DELETE FROM inference_jobs WHERE job_id=? AND state='queued' AND attempt=0", (job_id,)
            )
            if cur.rowcount != 1:
                return False
            conn.execute("DELETE FROM inference_job_events WHERE job_id=?", (job_id,))
        _remove(self._input_path(f"{job_id}.json"))
        return True

    # -------------------------------------------------------------- expiry

    def sweep(self) -> int:
        """Apply expiry, remove orphan files, prune old rows. Returns the number of jobs that expired."""
        with self._conn() as conn:
            return self._sweep(conn, self.now(), housekeeping=True)

    def _sweep(
        self, conn: sqlite3.Connection, now: float, *, only: str | None = None, housekeeping: bool = False
    ) -> int:
        """Expire jobs past their deadline and results past their retention (`only`: just that job, the
        cheap path of a read). `housekeeping` (explicit `sweep()`) also removes orphan files and prunes
        rows that ended long ago."""
        scope = "" if only is None else " AND job_id=?"
        extra: tuple[Any, ...] = () if only is None else (only,)
        expired = 0
        due = conn.execute(
            "SELECT job_id, state, result_ref FROM inference_jobs WHERE"  # noqa: S608 - `scope`: fixed
            " ((state IN ('queued','running') AND deadline_epoch < ?)"
            " OR (state='succeeded' AND expires_epoch < ?))" + scope,
            (now, now, *extra),
        ).fetchall()
        for row in due:
            reason = "deadline" if row["state"] in ACTIVE else "retention"
            with write_tx(conn):
                cur = conn.execute(
                    "UPDATE inference_jobs SET state='expired', reason=?, input_ref=NULL, result_ref=NULL,"
                    " finished_epoch=COALESCE(finished_epoch, ?), version=version+1"
                    " WHERE job_id=? AND state=?",
                    (reason, now, row["job_id"], row["state"]),
                )
                if cur.rowcount == 1:
                    self._event(conn, row["job_id"], "expired", now, reason=reason)
                    expired += 1
            _remove(self._input_path(f"{row['job_id']}.json"))
            if row["result_ref"]:
                _remove(self._result_path(str(row["result_ref"])))
        if housekeeping:
            self._housekeeping(conn, now)
        return expired

    def _housekeeping(self, conn: sqlite3.Connection, now: float) -> None:
        for sub, column in ((INPUTS, "input_ref"), (RESULTS, "result_ref")):
            directory = self.directory / sub
            try:
                names = list(directory.iterdir())
            except OSError:
                continue
            for path in names:
                try:  # the age of a FILE is read against the file system's clock, not the injected one
                    old = time.time() - path.stat().st_mtime > ORPHAN_AGE_S
                except OSError:
                    continue
                if not old:
                    continue
                row = conn.execute(
                    f"SELECT {column} AS ref FROM inference_jobs WHERE job_id=?",  # noqa: S608
                    (path.name.split(".", 1)[0],),
                ).fetchone()
                # a file that no row refers to (or a leftover temporary file) is an orphan of a crash
                if path.name.startswith(".") or row is None or row["ref"] != path.name:
                    _remove(path)
        cutoff = now - self.limits.row_keep_s
        with write_tx(conn):
            ids = [
                r["job_id"]
                for r in conn.execute(
                    "SELECT job_id FROM inference_jobs"
                    " WHERE state IN ('succeeded','failed','cancelled','expired','deleted')"
                    " AND COALESCE(finished_epoch, created_epoch) < ?",
                    (cutoff,),
                )
            ]
            for job_id in ids:
                conn.execute("DELETE FROM inference_job_events WHERE job_id=?", (job_id,))
                conn.execute("DELETE FROM inference_jobs WHERE job_id=?", (job_id,))


# ----------------------------------------------------------------------------- authentication


class JobAuthenticator(Protocol):
    def authenticate(self, authorization: str | None) -> str | None:
        """The actor id of an `Authorization` header value, or None."""
        ...


class ActorTokenAuthenticator:
    """The existing actor registry (`approval.tokens`): `Authorization: Bearer fct_...` names one actor."""

    def __init__(self, paths: FactoryPaths) -> None:
        self.paths = paths

    def authenticate(self, authorization: str | None) -> str | None:
        if not authorization:
            return None
        scheme, _, token = authorization.partition(" ")
        if scheme.lower() != "bearer" or not token.strip():
            return None
        from mlops_factory.approval.tokens import identify, load_token_hashes

        try:
            hashes = load_token_hashes(self.paths)
        except (OSError, ValueError, KeyError):
            return None
        found = identify(token.strip(), hashes)
        return found[0] if found is not None else None


# ----------------------------------------------------------------------------- the service


class JobSubmitter(Protocol):
    """The execution side (`orchestration.inference.TemporalSubmitter`). Everything is idempotent."""

    async def start(self, job: JobRecord) -> str:
        """Start the job's workflow (or find it running); return its workflow id."""
        ...

    async def cancel(self, job: JobRecord) -> None:
        """Ask the workflow to stop (best effort: the store already holds the cancel)."""
        ...

    async def state(self, job: JobRecord) -> Literal["running", "closed", "absent"]:
        """Whether the job's workflow runs, ended, or does not exist."""
        ...


@dataclass(frozen=True)
class Submitted:
    record: JobRecord
    replayed: bool


class JobService:
    def __init__(
        self,
        store: JobStore,
        submitter: JobSubmitter,
        authenticator: JobAuthenticator,
        *,
        start_timeout_s: float = DEFAULT_START_TIMEOUT_S,
        sweep_interval_s: float = DEFAULT_SWEEP_INTERVAL_S,
    ) -> None:
        self.sweep_interval_s = sweep_interval_s
        self.store = store
        self.submitter = submitter
        self.authenticator = authenticator
        self.start_timeout_s = start_timeout_s

    @property
    def limits(self) -> JobLimits:
        return self.store.limits

    def authenticate(self, authorization: str | None) -> str | None:
        return self.authenticator.authenticate(authorization)

    async def submit(
        self, *, owner: str, case: str, records: Sequence[Mapping[str, Any]], client_key: str | None
    ) -> Submitted:
        """Accept the job and hand it to the workflow. If the workflow cannot be started (Temporal is down)
        the job is recorded as `failed` (`workflow_unavailable`) and the call is refused 503: an accepted job
        is never left without an execution, and never silently dropped."""
        try:
            created = await asyncio.to_thread(
                self.store.create, owner=owner, case=case, records=records, client_key=client_key
            )
        except (sqlite3.Error, OSError) as exc:
            log.error("job store unavailable: %s", type(exc).__name__)
            raise JobRejected(503, "job_store_unavailable", "the job store cannot be written now") from None
        record = created.record
        if created.replayed:
            return Submitted(record, True)
        try:
            workflow_id = await asyncio.wait_for(self.submitter.start(record), self.start_timeout_s)
        except Exception as exc:  # noqa: BLE001 - the class name only: never request content
            log.error("job %s: the workflow could not be started (%s)", record.job_id, type(exc).__name__)
            # nothing ran the job, so nothing was accepted: the row goes and the key is free again; if an
            # attempt did begin (the start reached the engine) the job is failed explicitly instead
            if not await asyncio.to_thread(self.store.discard_unstarted, record.job_id):
                await asyncio.to_thread(self.store.finish_failure, record.job_id, "workflow_unavailable", 503)
            raise JobRejected(
                503,
                "orchestration_unavailable",
                "the job could not be started (the workflow engine is not reachable); nothing was accepted",
                retry_after=5,
            ) from None
        await asyncio.to_thread(self.store.set_workflow, record.job_id, workflow_id)
        fresh = await asyncio.to_thread(self.store.peek, record.job_id)
        return Submitted(fresh or record, False)

    async def get(self, owner: str, job_id: str) -> tuple[JobRecord, bytes | None]:
        """The owner's job and, for a succeeded one, its stored result. A result that is lost makes the job
        `failed` (`result_lost`): never a success without a result."""
        record = await asyncio.to_thread(self.store.get, owner, job_id)
        if record is None:
            raise JobRejected(404, "job_not_found", "no such job")
        if record.state != "succeeded":
            return record, None
        try:
            return record, await asyncio.to_thread(self.store.read_result, record)
        except ResultUnreadable:  # transient: the job and its file are left alone
            raise JobRejected(
                503, "result_unavailable", "the result cannot be read now; retry", retry_after=2
            ) from None
        except ResultLost:
            await asyncio.to_thread(self.store.mark_result_lost, record.job_id)
            lost = await asyncio.to_thread(self.store.peek, record.job_id)
            return (lost or record), None

    async def cancel(self, owner: str, job_id: str) -> JobRecord:
        record = await asyncio.to_thread(self.store.cancel, owner, job_id)
        try:
            await asyncio.wait_for(self.submitter.cancel(record), self.start_timeout_s)
        except Exception as exc:  # noqa: BLE001 - best effort: the store already holds the final cancel
            log.warning("job %s: the workflow cancel failed (%s)", record.job_id, type(exc).__name__)
        return record

    async def sweep(self) -> int:
        """Housekeeping (see `JobStore.sweep`): expire what is due, remove result and input files that are no
        longer needed, prune old rows. Runs at start (`recover`) and every `sweep_interval_s` of a running
        app (`serving.app`'s lifespan task)."""
        return await asyncio.to_thread(self.store.sweep)

    async def recover(self) -> dict[str, int]:
        """After a restart: every job that is not final either has its workflow (left alone: it resumes), or
        gets one (a `queued` job whose start was lost), or is `failed` explicitly. Nothing stays `running`
        without an execution. Returns counts by outcome."""
        counts = {"running": 0, "restarted": 0, "failed": 0, "unreachable": 0}
        await self.sweep()
        for job in await asyncio.to_thread(self.store.unfinished):
            try:
                state = await asyncio.wait_for(self.submitter.state(job), self.start_timeout_s)
            except Exception as exc:  # noqa: BLE001
                log.warning("job %s: the workflow state is unknown (%s)", job.job_id, type(exc).__name__)
                counts["unreachable"] += 1
                continue
            if state == "running":
                counts["running"] += 1
                continue
            again = await asyncio.to_thread(self.store.peek, job.job_id)
            if again is None or again.final:
                continue
            if state == "absent" and again.state == "queued":
                try:
                    wid = await asyncio.wait_for(self.submitter.start(again), self.start_timeout_s)
                except Exception as exc:  # noqa: BLE001
                    log.warning("job %s: restart failed (%s)", job.job_id, type(exc).__name__)
                    counts["unreachable"] += 1
                    continue
                await asyncio.to_thread(self.store.set_workflow, job.job_id, wid)
                counts["restarted"] += 1
                continue
            reason = "workflow_lost" if state == "absent" else "workflow_ended"
            if await asyncio.to_thread(self.store.finish_failure, job.job_id, reason, 503):
                counts["failed"] += 1
        return counts


__all__ = [
    "ACTIVE",
    "FINAL",
    "JOB_ID",
    "REASONS",
    "STATES",
    "ActorTokenAuthenticator",
    "Created",
    "InputLost",
    "JobAuthenticator",
    "JobLimits",
    "JobReason",
    "JobRecord",
    "JobRejected",
    "JobService",
    "JobState",
    "JobStore",
    "JobStoreError",
    "JobSubmitter",
    "ResultLost",
    "ResultUnreadable",
    "Submitted",
    "public_view",
]
