"""Prediction records (S02): reservation before inference, durable completion before the response.

    store = PredictionStore.open(paths.control_db, ReleaseRef.single(info, artifact_digest=...))
    create_app(predictor, recorder=store)     # the app reserves, records and replays through it

Every `POST /v1/predict` that passed the request checks carries an `Idempotency-Key` (generated
and returned when the client sent none). In the inference thread, before `predict`:

1. **Reserve** in `.factory/control.sqlite` (migration 0005), in one IMMEDIATE transaction, the
   key with the input digest (S07: HMAC-SHA256 under the project's record-digest key of the
   canonical JSON of the request records after the strict JSON and shape checks), the record
   count, the release (release id, candidate, model, bundle), the route generation and the
   assignment. Until S05 the route is the worker's single fixed release (`ReleaseRef.single`:
   release id derived from the candidate digest, route generation 0).
2. The same key with a different input is refused (409 `idempotency_key_reused`). A key recorded
   under another digest key, or before keyed digests (a plain `sha256:` digest), cannot be compared
   and is refused (409 `idempotency_key_digest_changed`), never passed. A completed key
   returns the stored response body byte for byte, without inference. A key reserved for another
   release is refused (409 `release_mismatch`): a resumed request never runs on a different
   model. A key whose attempt is still running (this process: in memory; another process: alive
   and within its lease) is waited for (polling, at most `wait_s`), then 409
   `request_in_progress`. A failed or abandoned attempt (owner process dead, lease over, or this
   process no longer running it) is taken over as the next attempt of the same reservation.
3. **Complete** (`record`, the S01 recorder seam): one transaction sets the request `ok` with
   status, latency and the exact response body and appends one `PredictionEvent` per record. Only
   then does the app answer 200. Any failure (locked or stopped database, disk full, a broken
   connection, an attempt taken over) raises `RecordUnavailable` -> 503, prediction withheld.
   Timeouts, predictor errors and rejections are recorded on the reservation (`fail`: state
   `failed`, events with status `error`/`rejected`, no outputs), best effort.

Every store operation is bounded by `record_timeout_s`: the in-process lock wait, SQLite's busy
timeout and a progress-handler deadline share one deadline. (An fsync itself cannot be
interrupted.) Crash points (`FACTORY_CRASH_AT`): `prediction_after_reserve`,
`prediction_before_record`, `prediction_after_commit`.

Experiment assignments (S09, docs/dev/adr/0053-online-ab.md): a request the router assigned under an online
A/B experiment carries a claim (`abtest.online.Claim`). `reserve(..., assignment=claim)` checks it in
the reserving transaction against the experiment's binding (`abtest.online.check_claim`: this release
serves the claimed arm, or control answers a treatment subject as a fallback; the subject is the
records' own; the assignment is the recorded one) and stores it in the reservation and every event
(409 `assignment_mismatch` otherwise). While the case's experiment runs, a request without a claim is
refused (409 `assignment_required`). A resumed reservation keeps its stored assignment (never
rewritten) and the plan it was reserved under (`ab_plan_digest`, migration 0013): a key reserved outside
the running plan (before its start, or under another plan or plan version) finishes outside it. On
completion, the S06 prediction row (`ab_predictions`: served arm, fallback reason) is written in the
same transaction as the request and its events; a run that has ended meanwhile takes no row.

Bundle references: reservations that are `reserved` or `failed` may still be resumed with their
release, so their candidate and bundle must stay available. `inflight_references` lists them and
`ensure_not_referenced` refuses a deletion; a future GC must call it. `expire_stale` ends
reservations untouched for `RESUME_WINDOW_S` (state `expired`, a resend gets 409), which
releases the reference.

What is stored: digests, counts, release identifiers, status, latency, the response body (the
predictions the client received) and per-record `feature_summary`. Never a raw record, string or
array from the request, a header, or predictor error text (see `feature_summary`).

Keyed input digests (S07, docs/dev/adr/0047-keyed-record-digests.md): a plain SHA-256 of a short text
(an SMS, a public-corpus sentence) can be reversed with a dictionary, so the request and record
digests are HMAC-SHA256 under a 32-byte project key in the operator area
(`.factory/operator/keys/record-digest.key`, `RecordDigester`), checked on every use (regular
file, this user's, no group/other access, 32 bytes). The key id (`DigestKey.key_id`, an HMAC of a
fixed label: it does not reveal the key) is part of every stored digest:

- request rows: `input_digest = "hmac-sha256:<key id>:<64 hex>"`;
- events (the contract's `Digest` form): `input_ref.digest = "sha256:<64 hex HMAC>"`, the uri ends
  with `:hmac-sha256:<key id>`.

The key changes only by an explicit step (review of S07):

- it is created (0600, written to a temporary file and hard-linked, so racing workers keep the
  first key) only when a store opens on a project without keyed records; with keyed records and
  no key the store does not open (restore the key, or rotate);
- a store pins the key id it opened with: a running worker never switches to another key (503);
- a store does not open when the key differs from the key of the latest keyed record unless that
  key was retired by `rotate_digest_key` (`python -m mlops_factory.serving.records
  rotate-digest-key [--old-key-lost]`), which keeps the old key under `keys/retired/<id>.key`
  (`RecordDigester.for_key_id` recomputes its digests) or records it as lost.

A key that cannot be read or created fails closed: the store does not open (the worker refuses to
start), or a reservation raises `DigestKeyUnavailable` (a `RecordUnavailable`: 503, no row, no
inference). There is no fallback to plain digests. The key never leaves `DigestKey` (its repr
names only the id; it cannot be pickled): it is not in records, events, logs or errors. Who holds
the key (the operator side, e.g. joining labels to events) recomputes a digest with
`RecordDigester.record_digest`.
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import logging
import math
import os
import re
import secrets
import sqlite3
import stat
import sys
import threading
import time
import uuid
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, NoReturn

import psutil
from pydantic import TypeAdapter, ValidationError

from mlops_factory.canonical import DIGEST_PREFIX, canonical_bytes, is_digest
from mlops_factory.contracts.base import Identifier
from mlops_factory.contracts.manifests import Assignment, InputRef, ModelRef, PredictionEvent, Scalar
from mlops_factory.control.crash import crash_point
from mlops_factory.control.db import connect, migrate
from mlops_factory.interfaces.predictor import PredictorInfo
from mlops_factory.paths import FactoryPaths, ProjectRootError, find_project_root
from mlops_factory.serving.app import InferenceOutcome, RecordUnavailable, Rejected

log = logging.getLogger("mlops_factory.serving")

DEFAULT_RECORD_TIMEOUT_S = 2.0
RESUME_WINDOW_S = 24 * 3600.0
LEASE_MARGIN_S = 1.0
POLL_S = 0.02
MAX_SUMMARY_FIELDS = 32
SUMMARY_DIGITS = 6
MAX_SUMMARY_KEY = 100
INPUT_URN = "urn:mlops-factory:online-input"  # the payload itself is not retained (S02)

CRASH_AFTER_RESERVE = "prediction_after_reserve"
CRASH_BEFORE_RECORD = "prediction_before_record"
CRASH_AFTER_COMMIT = "prediction_after_commit"

KEY_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:\-]{0,127}")
UNFINISHED = ("reserved", "failed")

# S07: keyed input digests (docs/dev/adr/0047-keyed-record-digests.md)
DIGEST_KEY_FILE = "record-digest.key"
DIGEST_KEY_BYTES = 32
KEYED_DIGEST = "hmac-sha256"  # request rows: "hmac-sha256:<key id>:<64 hex>"
KEY_ID_HEX = 16
_KEYED_FORM = re.compile(r"hmac-sha256:([0-9a-f]{16}):[0-9a-f]{64}")
_KEY_ID = re.compile(r"[0-9a-f]{16}")
RETIRED_DIR = "retired"  # keys kept (or recorded lost) by a rotation
# domain separation: a key id, a request digest and a record digest never share an HMAC input
_KEY_ID_LABEL = b"mlops-factory/record-digest/key-id/v1"
_REQUEST_LABEL = b"mlops-factory/record-digest/request/v1"
_RECORD_LABEL = b"mlops-factory/record-digest/record/v1"

FailStatus = Literal["error", "rejected"]


class BundleInUse(RuntimeError):
    """A candidate or bundle is referenced by an unfinished prediction reservation."""


# ----------------------------------------------------------------------------- keyed digests


class DigestKeyUnavailable(RecordUnavailable):
    """The record-digest key cannot be read or created: nothing is recorded (503, or the store
    does not open). Never answered with a plain digest instead. The message names the file and
    the reason, never the key."""


class DigestKey:
    """The record-digest secret in memory. Its repr names only the key id; it cannot be pickled."""

    __slots__ = ("_secret", "key_id")

    def __init__(self, secret: bytes) -> None:
        if len(secret) != DIGEST_KEY_BYTES:
            raise ValueError(f"a record digest key has {DIGEST_KEY_BYTES} bytes")
        self._secret = bytes(secret)
        # identifies the key version in every digest; an HMAC of a fixed label reveals nothing of it
        self.key_id = hmac.new(self._secret, _KEY_ID_LABEL, hashlib.sha256).hexdigest()[:KEY_ID_HEX]

    def __repr__(self) -> str:
        return f"DigestKey(key_id={self.key_id!r})"

    __str__ = __repr__

    def __reduce__(self) -> NoReturn:
        raise TypeError("a record digest key is never serialised")

    def _mac(self, label: bytes, value: Any) -> str:
        return hmac.new(self._secret, label + b"\n" + canonical_bytes(value), hashlib.sha256).hexdigest()

    def request_digest(self, records: Sequence[Mapping[str, Any]]) -> str:
        """The stored input digest of a request: `hmac-sha256:<key id>:<64 hex>`."""
        return f"{KEYED_DIGEST}:{self.key_id}:{self._mac(_REQUEST_LABEL, [dict(r) for r in records])}"

    def record_digest(self, record: Mapping[str, Any]) -> str:
        """The `input_ref.digest` of one record, in the contract's `sha256:<64 hex>` form (the value
        is the HMAC; the event's uri names `hmac-sha256:<key id>`)."""
        return DIGEST_PREFIX + self._mac(_RECORD_LABEL, dict(record))


def digest_key_of(stored: str) -> str | None:
    """The key id of a stored request digest (`hmac-sha256:<key id>:<hex>`); None for any other
    form, e.g. a plain `sha256:` digest written before S07."""
    m = _KEYED_FORM.fullmatch(stored)
    found: str | None = m.group(1) if m else None
    return found


def _identity(st: os.stat_result) -> tuple[int, ...]:
    return (st.st_dev, st.st_ino, st.st_mode, st.st_uid, st.st_size, st.st_mtime_ns, st.st_ctime_ns)


def _fsync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _read_key(path: Path) -> tuple[DigestKey, tuple[int, ...]]:
    """Read the key with checks: a regular file (no symlink), owned by this user, no group/other
    access, in a directory others cannot write, exactly DIGEST_KEY_BYTES bytes."""

    def unavailable(reason: str) -> DigestKeyUnavailable:
        return DigestKeyUnavailable(f"the record digest key {path} {reason}; nothing is recorded")

    try:
        parent = os.stat(path.parent)
    except OSError as exc:
        raise unavailable(f"has no usable directory ({type(exc).__name__})") from None
    if parent.st_uid != os.getuid() or parent.st_mode & 0o022:
        raise unavailable("is in a directory that is not this user's alone (chmod 700 it)")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    try:
        fd = os.open(path, flags)
    except FileNotFoundError:
        raise unavailable("is missing") from None
    except OSError as exc:  # ELOOP for a symlink, EACCES for an unreadable file
        raise unavailable(f"cannot be opened ({type(exc).__name__}; a symlink is refused)") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise unavailable("is not a regular file")
        if st.st_uid != os.getuid():
            raise unavailable("is not owned by this user")
        if st.st_mode & 0o077:
            raise unavailable(
                f"is accessible to group or others (mode {stat.S_IMODE(st.st_mode):04o}; chmod 600 it)"
            )
        data = os.read(fd, DIGEST_KEY_BYTES + 1)
    except OSError as exc:
        raise unavailable(f"cannot be read ({type(exc).__name__})") from None
    finally:
        os.close(fd)
    if len(data) != DIGEST_KEY_BYTES:
        size = "more" if len(data) > DIGEST_KEY_BYTES else str(len(data))
        raise unavailable(f"has {size} bytes instead of {DIGEST_KEY_BYTES}")
    return DigestKey(data), _identity(parent) + _identity(st)


def _private_dir(directory: Path) -> None:
    """Create `directory` (0700); an existing one of this user loses group/other bits (never loosened)."""
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    st = os.stat(directory)
    if st.st_uid == os.getuid() and st.st_mode & 0o077:
        os.chmod(directory, stat.S_IMODE(st.st_mode) & 0o700)


def _install_key(path: Path, *, replace_existing: bool) -> bool:
    """Write 32 random bytes (0600) under a temporary name, fsync, then install them at `path`:
    hard-linked when `replace_existing` is false (never replaces a file, so of racing creators the
    first wins and the others use its key), else atomically renamed over it (rotation). True if
    this call installed its key."""
    parent = path.parent
    try:
        _private_dir(parent)
        tmp = parent / f".{path.name}.{os.getpid()}.{secrets.token_hex(8)}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        try:
            try:
                os.fchmod(fd, 0o600)
                view = memoryview(secrets.token_bytes(DIGEST_KEY_BYTES))
                while view:
                    view = view[os.write(fd, view) :]
                os.fsync(fd)
            finally:
                os.close(fd)
            if replace_existing:
                os.replace(tmp, path)
                installed = True
            else:
                try:
                    os.link(tmp, path)
                    installed = True
                except FileExistsError:
                    installed = False  # created meanwhile by another store: that key is used
        finally:
            with suppress(OSError):
                os.unlink(tmp)
        _fsync_dir(parent)
    except OSError as exc:
        raise DigestKeyUnavailable(
            f"the record digest key {path} cannot be created ({type(exc).__name__}); nothing is recorded"
        ) from None
    return installed


def _check_key_id(key_id: str) -> str:
    if not _KEY_ID.fullmatch(key_id):
        raise ValueError(f"not a record digest key id: {key_id!r}")
    return key_id


class RecordDigester:
    """The project's record-digest key in the operator area (`.factory/operator/keys/record-digest.key`).

    - `ensure(latest)` when a store opens (`latest`: the key id of the latest keyed record, None if
      there is none): the key, created only when there is no key and no keyed record; then pinned;
    - `current()` on every reservation: the checked key, cached while the file and its directory are
      unchanged (inode, mode, size, times). It never creates a key, and a pinned digester refuses a
      key with another id: a key that disappears, becomes unusable or is replaced while serving
      fails closed (`DigestKeyUnavailable`) until the pinned key is back (or the worker restarts
      after an explicit rotation);
    - `record_digest` / `request_digest`: for the key holder (the operator side, e.g. joining
      labels to events by `input_ref.digest`); `for_key_id` reaches a retired key.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._cached: tuple[tuple[int, ...], DigestKey] | None = None
        self._pinned: str | None = None

    @classmethod
    def for_paths(cls, paths: FactoryPaths) -> RecordDigester:
        return cls(paths.operator / "keys" / DIGEST_KEY_FILE)

    @classmethod
    def for_control_db(cls, control_db: Path) -> RecordDigester:
        """The key beside a control database: `<its directory>/operator/keys/` (for the project's
        `.factory/control.sqlite`, the operator area `.factory/operator/keys/`)."""
        return cls(Path(control_db).parent / "operator" / "keys" / DIGEST_KEY_FILE)

    @classmethod
    def for_key_id(cls, paths: FactoryPaths, key_id: str) -> RecordDigester:
        """The digester of the key with this id: the current key, or the one a rotation retired
        (`keys/retired/<id>.key`). DigestKeyUnavailable if it is neither (lost or unknown)."""
        _check_key_id(key_id)
        current = cls.for_paths(paths)
        with suppress(DigestKeyUnavailable):
            if current.current().key_id == key_id:
                current.pin(key_id)
                return current
        retired = cls(retired_dir(paths) / f"{key_id}.key")
        if retired.current().key_id != key_id:
            raise DigestKeyUnavailable(f"the retired record digest key {retired.path} holds another key")
        retired.pin(key_id)
        return retired

    def __repr__(self) -> str:
        return f"RecordDigester({str(self.path)!r})"

    def pin(self, key_id: str) -> None:
        """From now on, only the key with this id is used (another one: DigestKeyUnavailable)."""
        self._pinned = _check_key_id(key_id)

    def ensure(self, latest: str | None) -> tuple[DigestKey, bool]:
        """At store open: the key (created only if there is none and `latest` is None, i.e. no
        record was digested with a key yet), pinned; True if this call created it. Refused when the
        key is missing while keyed records exist, and when it is not the key of the latest keyed
        record and that key was not retired by an explicit rotation (`rotate_digest_key`)."""
        created = False
        if not os.path.lexists(self.path):
            if latest is not None:
                raise DigestKeyUnavailable(
                    f"the record digest key {self.path} is missing, but stored requests were digested "
                    f"under key {latest}: restore that key file, or rotate deliberately "
                    f"({ROTATE_COMMAND} --old-key-lost); no new key is created"
                )
            created = _install_key(self.path, replace_existing=False)
        key = self.current()
        if latest is not None and latest != key.key_id and not _retired(self.path.parent, latest):
            raise DigestKeyUnavailable(
                f"the record digest key {self.path} holds key {key.key_id}, but the latest stored "
                f"request was digested under key {latest}, which no rotation retired: restore key "
                f"{latest}, or rotate deliberately ({ROTATE_COMMAND})"
            )
        self.pin(key.key_id)
        return key, created

    def current(self) -> DigestKey:
        """The checked key (DigestKeyUnavailable if it is missing, unusable, or not the pinned key;
        never created here)."""
        try:
            ident = _identity(os.stat(self.path.parent)) + _identity(os.lstat(self.path))
        except FileNotFoundError:
            raise DigestKeyUnavailable(
                f"the record digest key {self.path} is missing; nothing is recorded"
            ) from None
        except OSError as exc:
            raise DigestKeyUnavailable(
                f"the record digest key {self.path} cannot be inspected ({type(exc).__name__})"
            ) from None
        with self._lock:
            cached = self._cached
        if cached is not None and cached[0] == ident:  # unchanged file and directory: checked before
            return cached[1]
        key, ident = _read_key(self.path)
        if self._pinned is not None and key.key_id != self._pinned:
            raise DigestKeyUnavailable(
                f"the record digest key {self.path} now holds key {key.key_id}, not key {self._pinned} "
                "this store opened with; nothing is recorded (after a rotation, restart the worker)"
            )
        with self._lock:
            self._cached = (ident, key)
        return key

    def request_digest(self, records: Sequence[Mapping[str, Any]]) -> str:
        return self.current().request_digest(records)

    def record_digest(self, record: Mapping[str, Any]) -> str:
        return self.current().record_digest(record)


# ----------------------------------------------------------------------------- rotation

ROTATE_COMMAND = "python -m mlops_factory.serving.records rotate-digest-key"


def retired_dir(paths: FactoryPaths) -> Path:
    return paths.operator / "keys" / RETIRED_DIR


def _retired(keys_dir: Path, key_id: str) -> bool:
    """A rotation retired this key: kept (`retired/<id>.key` holding that key) or recorded lost."""
    retired = keys_dir / RETIRED_DIR
    if (retired / f"{key_id}.lost").is_file():
        return True
    try:
        key, _ = _read_key(retired / f"{key_id}.key")
    except DigestKeyUnavailable:
        return False
    return key.key_id == key_id


def latest_key_id(conn: sqlite3.Connection) -> str | None:
    """The key id of the latest request recorded with a keyed digest (None: none yet)."""
    row = conn.execute(
        "SELECT input_digest FROM prediction_requests WHERE input_digest LIKE 'hmac-sha256:%'"
        " ORDER BY rowid DESC LIMIT 1"
    ).fetchone()
    return digest_key_of(row[0]) if row is not None else None


def rotate_digest_key(paths: FactoryPaths, *, old_key_lost: bool = False) -> tuple[str | None, str]:
    """The operator's explicit rotation; returns (retired key id, new key id).

    The current key is kept as `keys/retired/<id>.key` (a hard link, 0600) so its digests stay
    recomputable (`RecordDigester.for_key_id`), then a new key replaces it atomically. With
    `old_key_lost` (the key file is gone and cannot be restored) the key id of the latest keyed
    record is recorded as `keys/retired/<id>.lost` instead: its digests can never be recomputed.
    Running workers keep their pinned key and answer 503 until restarted; after the restart,
    resends of idempotency keys recorded under the old key get 409 idempotency_key_digest_changed.
    """
    digester = RecordDigester.for_paths(paths)
    retired = retired_dir(paths)
    if old_key_lost:
        if os.path.lexists(digester.path):
            raise ValueError(
                f"the record digest key {digester.path} exists: fix it, or rotate without --old-key-lost"
            )
        old_id: str | None = None
        if paths.control_db.exists():
            conn = connect(paths.control_db)
            try:
                migrate_control(conn)
                old_id = latest_key_id(conn)
            finally:
                conn.close()
        if old_id is not None:
            _private_dir(retired)
            fd = os.open(retired / f"{old_id}.lost", os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600)
            os.close(fd)
            _fsync_dir(retired)
    else:
        old = digester.current()  # checked: an unusable key is not rotated (fix it, or --old-key-lost)
        old_id = old.key_id
        _private_dir(retired)
        kept = retired / f"{old_id}.key"
        try:
            os.link(digester.path, kept)  # `current()` read it with O_NOFOLLOW: not a symlink
        except FileExistsError:  # a rotation interrupted after this step: the same key is kept
            if not _retired(digester.path.parent, old_id):
                raise DigestKeyUnavailable(f"{kept} exists but does not hold key {old_id}") from None
        _fsync_dir(retired)
    _install_key(digester.path, replace_existing=True)
    new = RecordDigester(digester.path).current()
    log.warning(
        "rotated the record digest key: %s -> %s; restart the workers (until then they answer 503)",
        old_id,
        new.key_id,
    )
    return old_id, new.key_id


def main(argv: Sequence[str] | None = None) -> int:
    """`python -m mlops_factory.serving.records rotate-digest-key [--old-key-lost]` (operator only)."""
    ap = argparse.ArgumentParser(prog="python -m mlops_factory.serving.records", allow_abbrev=False)
    sub = ap.add_subparsers(dest="command", required=True)
    rot = sub.add_parser("rotate-digest-key", help="retire the record digest key and create a new one")
    rot.add_argument("--old-key-lost", action="store_true", help="the key file is gone for good")
    args = ap.parse_args(argv)
    try:
        root = find_project_root()
    except ProjectRootError as exc:
        print(f"records: project boundary error: {exc}", file=sys.stderr)
        return 3
    try:
        old_id, new_id = rotate_digest_key(FactoryPaths(root), old_key_lost=args.old_key_lost)
    except (DigestKeyUnavailable, ValueError, OSError, sqlite3.Error) as exc:
        print(f"records: rotation refused: {exc}"[:600], file=sys.stderr)
        return 1
    print(json.dumps({"retired_key_id": old_id, "key_id": new_id, "restart_workers": True}, sort_keys=True))
    return 0


# ----------------------------------------------------------------------------- release


@dataclass(frozen=True)
class ReleaseRef:
    """What a reservation is bound to: the release, its candidate and model, the route."""

    release_id: str
    case: str
    candidate: str
    model: ModelRef
    route_generation: int = 0
    assignment: Assignment = field(default_factory=Assignment)
    bundle: str | None = None  # object-store digest of the candidate bundle (pinned while in flight)
    # input fields declared numeric by the release's input schema: the only ones summarised
    summary_fields: tuple[str, ...] = ()

    @classmethod
    def single(
        cls,
        info: PredictorInfo,
        *,
        artifact_digest: str,
        bundle: str | None = None,
        summary_fields: Sequence[str] = (),
    ) -> ReleaseRef:
        """Until S05: the worker's one fixed release, derived from the candidate digest
        (`rel-<64 hex>`), route generation 0, no experiment assignment."""
        if not is_digest(info.candidate):
            raise ValueError(f"candidate {info.candidate!r} is not a digest")
        if info.model_version is None:
            raise ValueError("a release needs a numeric model version")
        return cls(
            release_id="rel-" + info.candidate.removeprefix("sha256:"),
            case=info.case,
            candidate=info.candidate,
            model=ModelRef(name=info.model_id, version=info.model_version, artifact_digest=artifact_digest),
            bundle=bundle,
            summary_fields=tuple(sorted({f for f in summary_fields if isinstance(f, str) and f})),
        )

    def serves(self, info: PredictorInfo) -> bool:
        """The predictor is this release's model (candidate, case, model id, numeric version)."""
        return (info.candidate, info.case, info.model_id, info.model_version) == (
            self.candidate,
            self.case,
            self.model.name,
            self.model.version,
        )


class ReleaseMismatch(ValueError):
    """The predictor does not serve the store's release: its predictions would be misattributed."""


# ----------------------------------------------------------------------------- feature summary

_NOT_KEY = re.compile(r"[^a-z0-9_.:\-]+")


def summary_key(name: str) -> str | None:
    """A field name as an Identifier (`Air temperature [K]` -> `air_temperature_k`), or None."""
    key = _NOT_KEY.sub("_", name.lower()).strip("_.:-")[:MAX_SUMMARY_KEY].rstrip("_.:-")
    return key or None


def _rounded(value: int | float) -> int | float:
    if isinstance(value, int) and abs(value) < 2**53:
        return value
    return float(f"{float(value):.{SUMMARY_DIGITS}g}")


def feature_summary(record: Mapping[str, Any], fields: Sequence[str]) -> dict[str, Scalar]:
    """A bounded numeric summary of one record, the same rule for every case.

    - only the `fields` the release's input schema declares numeric (`summary_fields`), never
      a key chosen by the client: a permissive predictor that accepts extra fields cannot turn
      client text into summary keys;
    - only finite numbers (not booleans), kept with SUMMARY_DIGITS significant digits; a declared
      field holding anything else contributes nothing;
    - keys normalized to Identifiers (`Air temperature [K]` -> `air_temperature_k`), sorted, at
      most MAX_SUMMARY_FIELDS; a key that collides after normalization is skipped.

    Text (an SMS), categories, identifiers, images and histories are never part of it.
    """
    out: dict[str, Scalar] = {}
    for name in sorted(set(fields)):
        if name not in record:
            continue
        key, value = summary_key(name), record[name]
        if key is None or key in out or isinstance(value, bool) or not isinstance(value, int | float):
            continue
        if not math.isfinite(value):
            continue
        out[key] = _rounded(value)
        if len(out) >= MAX_SUMMARY_FIELDS:
            break
    return out


NUMERIC_DTYPES = frozenset(
    {"float", "float32", "float64", "double", "number", "int", "int32", "int64", "integer"}
)


def declared_numeric_fields(schema: object) -> tuple[str, ...]:
    """Field names an input schema declares numeric. Accepts the bundle schema forms in use
    (`{"fields": [{"name", "dtype"}]}`, `{"columns": [...]}`); anything else declares none."""
    if not isinstance(schema, Mapping):
        return ()
    out: list[str] = []
    for list_key in ("fields", "columns"):
        entries = schema.get(list_key)
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if (
                isinstance(entry, Mapping)
                and isinstance(entry.get("name"), str)
                and str(entry.get("dtype", "")).lower() in NUMERIC_DTYPES
            ):
                out.append(entry["name"])
    return tuple(sorted(set(out)))


def bundle_summary_fields(bundle_dir: Path) -> tuple[str, ...]:
    """The numeric fields of a verified bundle's `schema/input.json` (R02 layout), or none."""
    try:
        return declared_numeric_fields(json.loads((bundle_dir / "schema" / "input.json").read_text("utf-8")))
    except (OSError, ValueError):
        return ()


_OUTPUT = TypeAdapter(dict[Identifier, Any])


# ----------------------------------------------------------------------------- records


@dataclass(frozen=True)
class Reservation:
    """One attempt of one idempotency key, as returned by `PredictionStore.reserve`."""

    key: str
    request_id: str
    attempt: int
    prediction_id: str  # attempt id; the events of the attempt are `<prediction_id>.<index>`
    input_digest: str
    n_records: int
    reserved_at: datetime
    resumed: bool = False
    replay: bytes | None = None  # the stored 200 body of a completed key
    record_digests: tuple[str, ...] = ()  # keyed (S07): `DigestKey.record_digest` per record
    summaries: tuple[dict[str, Scalar], ...] = ()
    digest_key_id: str = ""  # the key the digests were made with (named in each event's uri)
    # S09: the request's experiment assignment (None: the release's default, no experiment) and what
    # the worker serves of it (`abtest.online.Served`: the S06 prediction row written at completion)
    assignment: Assignment | None = None
    ab: Any = None


@dataclass(frozen=True)
class PredictionRecord:
    """A row of `prediction_requests` (diagnostics and tests)."""

    key: str
    state: str
    attempt: int
    prediction_id: str
    request_id: str
    input_digest: str
    n_records: int
    release_id: str
    candidate: str
    bundle: str | None
    route_generation: int
    assignment: dict[str, Any]
    last_status: str | None
    last_error: str | None
    latency_ms: float | None
    response_body: bytes | None
    owner_pid: int

    @property
    def digest_key_id(self) -> str | None:
        """The record-digest key of `input_digest` (None: a plain digest from before S07)."""
        return digest_key_of(self.input_digest)


@dataclass(frozen=True)
class ReleasePin:
    release_id: str
    candidate: str
    bundle: str | None
    reservations: int


def _to_record(row: sqlite3.Row) -> PredictionRecord:
    body = row["response_body"]
    return PredictionRecord(
        key=row["idempotency_key"],
        state=row["state"],
        attempt=int(row["attempt"]),
        prediction_id=row["attempt_id"],
        request_id=row["request_id"],
        input_digest=row["input_digest"],
        n_records=int(row["n_records"]),
        release_id=row["release_id"],
        candidate=row["candidate"],
        bundle=row["bundle"],
        route_generation=int(row["route_generation"]),
        assignment=json.loads(row["assignment_json"]),
        last_status=row["last_status"],
        last_error=row["last_error"],
        latency_ms=row["latency_ms"],
        response_body=bytes(body) if body is not None else None,
        owner_pid=int(row["owner_pid"]),
    )


def _db_file(conn: sqlite3.Connection) -> Path:
    """The file of the connection's main database (the record-digest key lives beside it)."""
    for row in conn.execute("PRAGMA database_list").fetchall():
        if row[1] == "main" and row[2]:
            return Path(row[2])
    raise DigestKeyUnavailable("an in-memory control database has no operator area for the record digest key")


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, UTC).isoformat().replace("+00:00", "Z")


def _new_attempt_id() -> str:
    return "pa-" + uuid.uuid4().hex


def migrate_control(conn: sqlite3.Connection, attempts: int = 3) -> None:
    """`control.db.migrate`, retried: it reads the applied versions before its IMMEDIATE
    transaction, so two processes migrating a fresh database at once (two workers starting) make
    the slower one re-apply a migration ("table ... already exists"). A retry re-reads them."""
    for attempt in range(attempts):
        try:
            migrate(conn)
            return
        except sqlite3.OperationalError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.05 * (attempt + 1))


def _process_alive(pid: int, create_time: float) -> bool:
    try:
        p = psutil.Process(pid)
        if p.status() == psutil.STATUS_ZOMBIE:
            return False
        return abs(p.create_time() - create_time) <= 0.05
    except psutil.Error:
        return False


class PredictionStore:
    """Reservation, completion, failure and replay of online predictions for one release."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        release: ReleaseRef,
        *,
        record_timeout_s: float = DEFAULT_RECORD_TIMEOUT_S,
        lease_s: float = 10.0 + DEFAULT_RECORD_TIMEOUT_S + LEASE_MARGIN_S,
        clock: Callable[[], float] = time.time,
        digester: RecordDigester | None = None,
    ) -> None:
        """`digester` defaults to the key beside the connection's database file (the project's
        `.factory/operator/keys/` for `.factory/control.sqlite`). Without a usable key the store
        does not open (`DigestKeyUnavailable`)."""
        if not (math.isfinite(record_timeout_s) and record_timeout_s > 0):
            raise ValueError(f"record_timeout_s must be positive, got {record_timeout_s!r}")
        self.digester = digester if digester is not None else RecordDigester.for_control_db(_db_file(conn))
        digest_key, created = self.digester.ensure(latest_key_id(conn))
        self.conn = conn
        self.release = release
        self.record_timeout_s = float(record_timeout_s)
        self.lease_s = float(lease_s)
        self.clock = clock
        self.token = uuid.uuid4().hex
        self.pid = os.getpid()
        self.create_time = psutil.Process(self.pid).create_time()
        self._lock = threading.Lock()  # one connection: one operation at a time in this process
        self._running: dict[str, str] = {}  # key -> attempt id of attempts running in this process
        self._mem = threading.Lock()  # guards _running; never held while waiting for anything
        self._deadline = math.inf
        self._assignment_json = canonical_bytes(release.assignment).decode()
        self._ab: Any = None  # S09: an `abtest.store.ABStore` on this connection (plans, A/B rows)
        conn.set_progress_handler(self._past_deadline, 1000)
        self._probe_event()
        if created:
            self._note_new_key(digest_key)

    @classmethod
    def open(
        cls,
        path: Path,
        release: ReleaseRef,
        *,
        record_timeout_s: float = DEFAULT_RECORD_TIMEOUT_S,
        timeout_s: float = 10.0,
        clock: Callable[[], float] = time.time,
        digest_key: Path | None = None,
    ) -> PredictionStore:
        """Open (and migrate) the control database. `timeout_s` is the serving timeout: an attempt's
        lease is `timeout_s + record_timeout_s + LEASE_MARGIN_S`. The record-digest key is
        `digest_key`, by default `<directory of path>/operator/keys/record-digest.key`."""
        digester = (
            RecordDigester(digest_key) if digest_key is not None else RecordDigester.for_control_db(path)
        )
        conn = connect(path)
        try:
            migrate_control(conn)
            return cls(
                conn,
                release,
                record_timeout_s=record_timeout_s,
                lease_s=timeout_s + record_timeout_s + LEASE_MARGIN_S,
                clock=clock,
                digester=digester,
            )
        except BaseException:
            conn.close()
            raise

    def _note_new_key(self, key: DigestKey) -> None:
        """A key was just created: say so, and how many stored requests carry another digest form
        (a resend of those idempotency keys is refused, 409 `idempotency_key_digest_changed`)."""
        prefix = f"{KEYED_DIGEST}:{key.key_id}:"
        other = 0
        with suppress(sqlite3.Error, RecordUnavailable), self._bounded() as conn:
            other = int(
                conn.execute(
                    "SELECT COUNT(*) FROM prediction_requests WHERE substr(input_digest, 1, ?) != ?",
                    (len(prefix), prefix),
                ).fetchone()[0]
            )
        if other:
            log.warning(
                "created record digest key %s; %d stored request(s) carry a plain digest from before "
                "keyed digests: their idempotency keys are not resumed or replayed "
                "(409 idempotency_key_digest_changed)",
                key.key_id,
                other,
            )
        else:
            log.info("created record digest key %s in the operator area", key.key_id)

    def close(self) -> None:
        with suppress(sqlite3.Error):
            self.conn.close()

    def bind(self, info: PredictorInfo) -> None:
        """At app construction: refuse a predictor that is not this store's release."""
        if not self.release.serves(info):
            r = self.release
            raise ReleaseMismatch(
                f"the predictor serves candidate {info.candidate} ({info.model_id} v{info.model_version}), "
                f"but the record store is bound to release {r.release_id} "
                f"({r.candidate}, {r.model.name} v{r.model.version})"
            )

    def check_outputs(self, outputs: Sequence[Mapping[str, Any]]) -> None:
        """Raise ValueError if an output could not be part of a PredictionEvent (its keys must be
        Identifiers). Called on the warm-up output and on every prediction before it is recorded."""
        for out in outputs:
            try:
                _OUTPUT.validate_python(dict(out))
            except ValidationError as exc:
                raise ValueError("an output field name is not an Identifier") from exc

    # ------------------------------------------------------------------ bounded operations

    def _past_deadline(self) -> int:
        return 1 if time.monotonic() > self._deadline else 0

    @contextmanager
    def _bounded(self) -> Generator[sqlite3.Connection]:
        """The in-process lock, the busy timeout and the statement deadline share one bound."""
        deadline = time.monotonic() + self.record_timeout_s
        if not self._lock.acquire(timeout=self.record_timeout_s):
            raise RecordUnavailable("the prediction record store is busy in this process")
        try:
            remaining_ms = max(1, int((deadline - time.monotonic()) * 1000))
            self.conn.execute(f"PRAGMA busy_timeout={remaining_ms}")
            self._deadline = deadline
            yield self.conn
        finally:
            self._deadline = math.inf
            self._lock.release()

    @contextmanager
    def _tx(self) -> Generator[sqlite3.Connection]:
        """A bounded IMMEDIATE transaction. SQLite errors become RecordUnavailable. A failed
        COMMIT is rolled back too, so the connection never stays inside a transaction."""
        try:
            with self._bounded() as conn:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    yield conn
                    conn.execute("COMMIT")
                except BaseException:
                    if conn.in_transaction:  # SQLITE_FULL may already have rolled back
                        with suppress(sqlite3.Error):
                            conn.execute("ROLLBACK")
                    raise
        except sqlite3.Error as exc:
            raise RecordUnavailable(type(exc).__name__) from exc

    # ------------------------------------------------------------------ events

    def _event(
        self,
        res: Reservation,
        index: int,
        *,
        status: Literal["ok", "error", "rejected"],
        output: Mapping[str, Any],
        latency_ms: float,
        recorded_at: datetime,
    ) -> PredictionEvent:
        r = self.release
        ok = status == "ok"
        return PredictionEvent(
            schema_version="factory.prediction/v1",
            prediction_id=f"{res.prediction_id}.{index}",
            request_id=res.request_id,
            idempotency_key=res.key,
            case=r.case,  # ty: ignore[invalid-argument-type]  # validated by pydantic (CaseId)
            release_id=r.release_id,
            candidate=r.candidate,
            model=r.model,
            route_generation=r.route_generation,
            assignment=res.assignment if res.assignment is not None else r.assignment,
            input_ref=InputRef(
                uri=f"{INPUT_URN}:{res.prediction_id}:{index}:{KEYED_DIGEST}:{res.digest_key_id}",
                digest=res.record_digests[index],
            ),
            feature_summary=res.summaries[index] if ok else {},
            output=dict(output),
            latency_ms=max(0.0, float(latency_ms)),
            status=status,
            event_at=res.reserved_at,
            recorded_at=recorded_at,
        )

    def _probe_event(self) -> None:
        """Refuse a release that could never produce a valid PredictionEvent (at start, not per request)."""
        now = datetime.now(UTC)
        probe = Reservation(
            key="probe",
            request_id="probe",
            attempt=1,
            prediction_id="pa-probe",
            input_digest=f"{KEYED_DIGEST}:{'0' * KEY_ID_HEX}:{'0' * 64}",
            n_records=1,
            reserved_at=now,
            record_digests=("sha256:" + "0" * 64,),
            summaries=({},),
            digest_key_id="0" * KEY_ID_HEX,
        )
        self._event(probe, 0, status="ok", output={}, latency_ms=0.0, recorded_at=now)

    def _insert_events(
        self, conn: sqlite3.Connection, res: Reservation, events: Sequence[PredictionEvent]
    ) -> None:
        for index, ev in enumerate(events):
            conn.execute(
                "INSERT INTO prediction_events(prediction_id, idempotency_key, attempt, record_index,"
                " status, event_json, recorded_at) VALUES (?,?,?,?,?,?,?)",
                (
                    ev.prediction_id,
                    res.key,
                    res.attempt,
                    index,
                    ev.status,
                    canonical_bytes(ev).decode(),
                    _iso(ev.recorded_at.timestamp()),
                ),
            )

    # ------------------------------------------------------------------ experiments (S09)

    def _ab_store(self) -> Any:
        """An `abtest.store.ABStore` on this store's connection (only used while holding `_lock`), on
        this store's clock."""
        if self._ab is None:
            from mlops_factory.abtest.store import ABStore

            self._ab = ABStore(self.conn, clock=lambda: datetime.fromtimestamp(self.clock(), UTC))
        return self._ab

    def _claim_plan(self, plan_digest: str) -> Any:
        """The plan a claim names, from the control database (cached; ABError if unknown)."""
        try:
            with self._bounded():
                return self._ab_store().plan(plan_digest)
        except sqlite3.Error as exc:
            raise RecordUnavailable(type(exc).__name__) from exc

    def _check_assignment(
        self,
        conn: sqlite3.Connection,
        claim: Any,
        subject: str | None,
        now: float,
        stored: str | None,
        stored_plan: str | None = None,
    ) -> tuple[str, Any]:
        """Inside the reserving transaction: (assignment JSON to store, `Served` or None).

        - A claim is checked against the database (`abtest.online.check_claim`): its plan must be the
          case's running binding (409 `assignment_stale`, e.g. a request in flight while the experiment
          stopped, or a claim of an older plan), everything else 409 `assignment_mismatch`.
        - Without a claim, a new request is refused while the case's experiment runs
          (409 `assignment_required`).
        - A resumed reservation keeps its stored assignment (never rewritten) and the plan it was reserved
          under (`stored_plan`, the column `ab_plan_digest`): a resend with a claim must carry the same
          assignment of the same plan; a resend without one resumes with it - a key reserved outside the
          running plan (before its start, or under an earlier plan or plan version) finishes outside it,
          while a key reserved under the running plan needs its claim (409 `assignment_required`). No A/B
          row is written without a claim."""
        from mlops_factory.abtest import online

        r = self.release
        now_us = int(now * 1_000_000)
        if claim is not None:
            try:
                served = online.check_claim(
                    conn,
                    self._ab_store().plan(claim.plan_digest),
                    claim,
                    case=r.case,
                    release_id=r.release_id,
                    candidate=r.candidate,
                    subject=subject,
                    now_us=now_us,
                )
            except online.ClaimStale as exc:
                raise Rejected(409, "assignment_stale", str(exc)) from None
            except online.ClaimRefused as exc:
                raise Rejected(409, "assignment_mismatch", str(exc)) from None
            text = canonical_bytes(claim.contract()).decode()
            if stored is not None and (stored != text or stored_plan != claim.plan_digest):
                raise Rejected(
                    409,
                    "assignment_mismatch",
                    "this Idempotency-Key was reserved with another assignment; it is never rewritten",
                )
            return text, served
        running = online.active_binding(conn, r.case, now_us)
        required = Rejected(
            409,
            "assignment_required",
            f"an A/B experiment is running for {r.case}: predictions are served through the router",
        )
        if stored is None:
            if running is not None:
                raise required
            return self._assignment_json, None
        if running is not None and stored_plan == running.plan_digest:
            raise required
        return stored, None

    # ------------------------------------------------------------------ reservation

    def _attempt_running(self, row: sqlite3.Row, now: float) -> bool:
        if row["owner_token"] == self.token:
            with self._mem:
                return self._running.get(str(row["idempotency_key"])) == str(row["attempt_id"])
        if float(row["lease_expires_at"]) < now:
            return False
        return _process_alive(int(row["owner_pid"]), float(row["owner_create_time"]))

    def _claim(self, res: Reservation, claimed: list[str]) -> Reservation:
        """Inside the reserving transaction (lock held): mark the attempt as running here, so no
        other thread of this process takes it over once it is committed."""
        with self._mem:
            self._running[res.key] = res.prediction_id
        claimed.append(res.prediction_id)
        return res

    def _try_reserve(
        self, key: str, request_id: str, digest: str, n: int, claim: Any = None, subject: str | None = None
    ) -> Reservation | None:
        claimed: list[str] = []
        try:
            return self._try_reserve_tx(key, request_id, digest, n, claimed, claim, subject)
        except BaseException:
            # the transaction did not commit: its attempt id is unknown to the database
            with self._mem:
                for attempt_id in claimed:
                    if self._running.get(key) == attempt_id:
                        self._running.pop(key, None)
            raise

    def _try_reserve_tx(
        self,
        key: str,
        request_id: str,
        digest: str,
        n: int,
        claimed: list[str],
        claim: Any = None,
        subject: str | None = None,
    ) -> Reservation | None:
        r = self.release
        with self._tx() as conn:
            now = self.clock()
            iso = _iso(now)
            row = conn.execute("SELECT * FROM prediction_requests WHERE idempotency_key=?", (key,)).fetchone()
            if row is None:
                assignment_json, served = self._check_assignment(conn, claim, subject, now, None)
                attempt_id = _new_attempt_id()
                conn.execute(
                    "INSERT INTO prediction_requests(idempotency_key, input_digest, n_records, case_id,"
                    " release_id, candidate, bundle, model_name, model_version, artifact_digest,"
                    " route_generation, assignment_json, state, attempt, attempt_id, request_id,"
                    " owner_token, owner_pid, owner_create_time, lease_expires_at, reserved_at,"
                    " created_at, updated_at, touched_epoch, ab_plan_digest)"
                    " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,'reserved',1,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        key,
                        digest,
                        n,
                        r.case,
                        r.release_id,
                        r.candidate,
                        r.bundle,
                        r.model.name,
                        r.model.version,
                        r.model.artifact_digest,
                        r.route_generation,
                        assignment_json,
                        attempt_id,
                        request_id,
                        self.token,
                        self.pid,
                        self.create_time,
                        now + self.lease_s,
                        iso,
                        iso,
                        iso,
                        now,
                        None if claim is None else claim.plan_digest,
                    ),
                )
                return self._claim(
                    Reservation(
                        key,
                        request_id,
                        1,
                        attempt_id,
                        digest,
                        n,
                        datetime.fromtimestamp(now, UTC),
                        assignment=Assignment.model_validate_json(assignment_json),
                        ab=served,
                    ),
                    claimed,
                )
            if digest_key_of(row["input_digest"]) != digest_key_of(digest):
                # recorded under another key, or before keyed digests: the input cannot be compared,
                # so it is neither replayed nor resumed (and the row is not rewritten)
                raise Rejected(
                    409,
                    "idempotency_key_digest_changed",
                    "this Idempotency-Key was recorded under another input digest key; use a new key",
                )
            if row["input_digest"] != digest or int(row["n_records"]) != n:
                raise Rejected(
                    409,
                    "idempotency_key_reused",
                    "this Idempotency-Key was already used with a different input",
                )
            state = row["state"]
            if state == "ok":
                return Reservation(
                    key,
                    row["request_id"],
                    int(row["attempt"]),
                    row["attempt_id"],
                    digest,
                    n,
                    datetime.fromisoformat(row["reserved_at"]),
                    replay=bytes(row["response_body"]),
                )
            if state == "expired":
                raise Rejected(
                    409, "idempotency_key_expired", "this Idempotency-Key expired unfinished; use a new key"
                )
            if row["release_id"] != r.release_id or row["candidate"] != r.candidate:
                raise Rejected(
                    409,
                    "release_mismatch",
                    f"this Idempotency-Key is reserved for release {row['release_id']}, "
                    "which this worker does not serve; it is never moved to another model",
                )
            assignment_json, served = self._check_assignment(
                conn, claim, subject, now, row["assignment_json"], row["ab_plan_digest"]
            )
            if state == "reserved" and self._attempt_running(row, now):
                return None  # in progress: the caller waits
            attempt, attempt_id = int(row["attempt"]) + 1, _new_attempt_id()
            cur = conn.execute(
                "UPDATE prediction_requests SET state='reserved', version=version+1, attempt=?,"
                " attempt_id=?, request_id=?, owner_token=?, owner_pid=?, owner_create_time=?,"
                " lease_expires_at=?, reserved_at=?, updated_at=?, touched_epoch=?"
                " WHERE idempotency_key=? AND version=?",
                (
                    attempt,
                    attempt_id,
                    request_id,
                    self.token,
                    self.pid,
                    self.create_time,
                    now + self.lease_s,
                    iso,
                    iso,
                    now,
                    key,
                    row["version"],
                ),
            )
            if cur.rowcount != 1:
                return None
            return self._claim(
                Reservation(
                    key,
                    request_id,
                    attempt,
                    attempt_id,
                    digest,
                    n,
                    datetime.fromtimestamp(now, UTC),
                    resumed=True,
                    assignment=Assignment.model_validate_json(assignment_json),
                    ab=served,
                ),
                claimed,
            )

    def reserve(
        self,
        key: str,
        request_id: str,
        records: Sequence[Mapping[str, Any]],
        *,
        wait_s: float,
        is_open: Callable[[], bool] = lambda: True,
        served: PredictorInfo | None = None,
        assignment: Any = None,
    ) -> Reservation:
        """Reserve the key for this release before inference, return the stored answer of a
        completed key, or refuse (Rejected 409 / RecordUnavailable 503). See the module docstring.
        `served` is the model about to answer: one that is not this release is refused (503).
        Without a usable record-digest key: DigestKeyUnavailable (503), nothing written.
        `assignment` (S09) is the router's `abtest.online.Claim`: checked against the experiment's
        binding (409 `assignment_mismatch`), recorded with the reservation and in every event, and
        at completion the S06 prediction row is written in the same transaction."""
        if served is not None and not self.release.serves(served):
            raise RecordUnavailable("the serving model is not the record store's release")
        if not KEY_PATTERN.fullmatch(key):
            raise Rejected(400, "invalid_idempotency_key", "the Idempotency-Key has an invalid form")
        try:
            digest_key = self.digester.current()
        except DigestKeyUnavailable as exc:
            log.error("prediction not recorded: %s", exc)  # our text: the file and why, never the key
            raise
        digest = digest_key.request_digest(records)
        subject: str | None = None
        if assignment is not None:
            from mlops_factory.abtest import online
            from mlops_factory.abtest.store import ABError

            try:
                plan = self._claim_plan(assignment.plan_digest)
                subject = online.subject_of(plan.unit, records, digest_key.record_digest)
            except ABError:
                raise Rejected(409, "assignment_mismatch", "the assignment names an unknown plan") from None
            except ValueError:  # MixedSubjects or an unusable subject
                raise Rejected(
                    409,
                    "assignment_mismatch",
                    "the request's records do not have the assignment's one subject",
                ) from None
        deadline = time.monotonic() + max(0.0, wait_s)
        while True:
            res = self._try_reserve(key, request_id, digest, len(records), assignment, subject)
            if res is not None:
                break
            if time.monotonic() >= deadline or not is_open():
                raise Rejected(
                    409,
                    "request_in_progress",
                    "a request with this Idempotency-Key is still being processed; retry later",
                    retry_after=1,
                )
            time.sleep(POLL_S)
        if res.replay is None:
            try:
                crash_point(CRASH_AFTER_RESERVE)
                res = replace(
                    res,
                    record_digests=tuple(digest_key.record_digest(r) for r in records),
                    summaries=tuple(feature_summary(r, self.release.summary_fields) for r in records),
                    digest_key_id=digest_key.key_id,
                )
            except BaseException:
                self.done(res)  # not running any more: a resend takes the reservation over
                raise
        return res

    def done(self, res: Reservation) -> None:
        """The attempt is no longer running in this process (always called, also after a failure)."""
        with self._mem:
            if self._running.get(res.key) == res.prediction_id:
                self._running.pop(res.key, None)

    # ------------------------------------------------------------------ completion and failure

    def record(self, outcome: InferenceOutcome) -> None:
        """S01 seam: make the successful attempt durable before the 200, or raise RecordUnavailable."""
        res = outcome.reservation
        if not isinstance(res, Reservation) or res.replay is not None or not outcome.response_body:
            raise RecordUnavailable("no reservation for this outcome")
        r = self.release
        if (outcome.candidate, outcome.model_version) != (r.candidate, r.model.version):
            raise RecordUnavailable("the outcome's model is not the record store's release")
        crash_point(CRASH_BEFORE_RECORD)
        recorded_at = datetime.fromtimestamp(self.clock(), UTC)
        try:
            events = [
                self._event(
                    res, i, status="ok", output=p, latency_ms=outcome.latency_ms, recorded_at=recorded_at
                )
                for i, p in enumerate(outcome.predictions)
            ]
        except ValueError as exc:  # pydantic ValidationError: an output that is not a valid event
            raise RecordUnavailable(type(exc).__name__) from exc
        if len(events) != res.n_records:
            raise RecordUnavailable("output count differs from the reservation")
        iso = _iso(recorded_at.timestamp())
        with self._tx() as conn:
            cur = conn.execute(
                "UPDATE prediction_requests SET state='ok', version=version+1, last_status='ok',"
                " last_error=NULL, latency_ms=?, response_body=?, completed_at=?, updated_at=?,"
                " touched_epoch=? WHERE idempotency_key=? AND attempt_id=? AND state='reserved'"
                " AND owner_token=?",
                (
                    outcome.latency_ms,
                    outcome.response_body,
                    iso,
                    iso,
                    recorded_at.timestamp(),
                    res.key,
                    res.prediction_id,
                    self.token,
                ),
            )
            if cur.rowcount != 1:
                raise RecordUnavailable("the reservation was taken over or ended")
            self._insert_events(conn, res, events)
            if res.ab is not None and res.ab.subject is not None:
                self._record_ab(conn, res, recorded_at)
        crash_point(CRASH_AFTER_COMMIT)

    def _record_ab(self, conn: sqlite3.Connection, res: Reservation, at: datetime) -> None:
        """S09: the S06 prediction row (subject, the arm that served it, the fallback reason; the assigned
        arm is the recorded assignment's) in the completing transaction. A run that has ended meanwhile
        (stopped, past its fixed end) takes no new row: the prediction keeps its assignment in its events.
        Any other refusal withholds the prediction (RecordUnavailable)."""
        from mlops_factory.abtest.store import ABError, ExperimentClosed, ExperimentNotRunning, PredictionRow

        ab = res.ab
        row = PredictionRow(res.prediction_id, ab.subject, ab.served_arm, at, ab.fallback)
        try:
            self._ab_store().record_predictions_in(conn, ab.plan_digest, [row])
        except (ExperimentClosed, ExperimentNotRunning):
            log.info("the experiment's run has ended: prediction %s has no A/B row", res.prediction_id)
        except ABError as exc:
            raise RecordUnavailable(f"the A/B prediction row was refused ({type(exc).__name__})") from exc

    def fail(self, res: Reservation, *, status: FailStatus, error: str, latency_ms: float) -> bool:
        """Record an answered failure (timeout, predictor error, rejection) on the reservation:
        state `failed`, one event per record without outputs. Best effort: False if not written."""
        recorded_at = datetime.fromtimestamp(self.clock(), UTC)
        try:
            events = [
                self._event(
                    res,
                    i,
                    status=status,
                    output={"error": error},
                    latency_ms=latency_ms,
                    recorded_at=recorded_at,
                )
                for i in range(res.n_records)
            ]
            iso = _iso(recorded_at.timestamp())
            with self._tx() as conn:
                cur = conn.execute(
                    "UPDATE prediction_requests SET state='failed', version=version+1, last_status=?,"
                    " last_error=?, latency_ms=?, updated_at=?, touched_epoch=?"
                    " WHERE idempotency_key=? AND attempt_id=? AND state='reserved' AND owner_token=?",
                    (
                        status,
                        error,
                        latency_ms,
                        iso,
                        recorded_at.timestamp(),
                        res.key,
                        res.prediction_id,
                        self.token,
                    ),
                )
                if cur.rowcount != 1:
                    return False
                self._insert_events(conn, res, events)
        except (RecordUnavailable, ValueError) as exc:
            log.error("failure record not written (%s); the reservation stays resumable", type(exc).__name__)
            return False
        return True

    # ------------------------------------------------------------------ queries and expiry

    def get(self, key: str) -> PredictionRecord | None:
        with self._bounded() as conn:
            row = conn.execute("SELECT * FROM prediction_requests WHERE idempotency_key=?", (key,)).fetchone()
        return _to_record(row) if row is not None else None

    def events(self, key: str | None = None) -> list[PredictionEvent]:
        with self._bounded() as conn:
            if key is None:
                rows = conn.execute("SELECT event_json FROM prediction_events ORDER BY seq").fetchall()
            else:
                rows = conn.execute(
                    "SELECT event_json FROM prediction_events WHERE idempotency_key=? ORDER BY seq", (key,)
                ).fetchall()
        return [PredictionEvent.model_validate_json(r["event_json"]) for r in rows]

    def expire_stale(self, older_than_s: float = RESUME_WINDOW_S) -> int:
        """End unfinished reservations untouched for `older_than_s` (and not within a lease):
        state `expired`, no longer resumable, no longer referencing their bundle."""
        with self._tx() as conn:
            now = self.clock()
            cur = conn.execute(
                "UPDATE prediction_requests SET state='expired', version=version+1, updated_at=?,"
                " touched_epoch=? WHERE state IN ('reserved','failed') AND touched_epoch <= ?"
                " AND (state='failed' OR lease_expires_at < ?)",
                (_iso(now), now, now - older_than_s, now),
            )
            return int(cur.rowcount)

    def references(self) -> list[ReleasePin]:
        with self._bounded() as conn:
            return _pins(conn)


def _pins(conn: sqlite3.Connection) -> list[ReleasePin]:
    rows = conn.execute(
        "SELECT release_id, candidate, bundle, COUNT(*) AS n FROM prediction_requests"
        " WHERE state IN ('reserved','failed') GROUP BY release_id, candidate, bundle ORDER BY release_id"
    ).fetchall()
    return [ReleasePin(r["release_id"], r["candidate"], r["bundle"], int(r["n"])) for r in rows]


def inflight_references(paths: FactoryPaths) -> list[ReleasePin]:
    """Releases (candidate, bundle) that unfinished reservations may still resume with."""
    if not paths.control_db.exists():
        return []
    conn = connect(paths.control_db)
    try:
        migrate_control(conn)
        return _pins(conn)
    finally:
        conn.close()


def ensure_not_referenced(paths: FactoryPaths, digest: str) -> None:
    """Raise BundleInUse if a candidate or bundle digest is referenced by an unfinished
    reservation. Every deletion of a bundle (a future GC/TTL job) must call this first."""
    pins = [p for p in inflight_references(paths) if digest in (p.candidate, p.bundle)]
    if pins:
        n = sum(p.reservations for p in pins)
        raise BundleInUse(
            f"{digest} is referenced by {n} unfinished prediction reservation(s) ({pins[0].release_id})"
        )


if __name__ == "__main__":
    raise SystemExit(main())
