"""Loopback router: one route per case to one worker (S04), Blue/Green switches by generation (S05).

    python -m mlops_factory.runtime.router --case anomaly --port 8000 [--timeout-s 15]
        [--max-body-bytes 1048576] [--record-timeout-s 0.5] [--records-keep-hours 24]

Route document `.factory/runtime/routes/<case>.json` (`factory.runtime.route/v1`): case, route
generation, release id, candidate and upstream (`http://127.0.0.1:<port>`, loopback only), plus the
`retained` releases whose workers still run after a switch (S05: the previous slot, kept for the
recovery window). Writers replace it atomically with a compare-and-swap on the generation
(`publish_route`); every write strictly increases it. The router re-reads the document when the file
changes; one that does not validate, names another case or does not increase the generation is
ignored (the router keeps the route it has and logs why). A release switch (S05,
`release.controller`) is a new generation.

Keys of another release (S05): a request whose client-sent `Idempotency-Key` is reserved in the
prediction records (`prediction_requests`, S02) for a release other than the route's is sent to the
worker of that release when the route retains it and that worker's `/readyz` names the retained
candidate (checked per route generation, trusted for 1 s). An unfinished key (`reserved`/`failed`)
therefore resumes on the model it was reserved for; when its retained worker does not answer for
that candidate the router answers 503 `reserved_release_unavailable` naming that release (never
another candidate's worker); without a retained entry it goes to the route's worker, which refuses
it (409 `release_mismatch`). A finished key is replayed by whichever worker gets it (S02 returns the
stored body); every replay (`Idempotent-Replayed: true`, forwarded) carries in `X-Factory-Release`
the release that produced that body (from the key's record), so a 200 always names the release that
made its answer.

In-flight requests are counted by the generation they were routed under; the count and the loaded
generation change under one lock, so once `/routez` reports a generation, no request is routed
under an older one any more and the older count only decreases (the release controller drains on
it).

Request records (S05): every answered prediction request is recorded in `route_requests`
(generation, the answering release, upstream, key, whether it went to its reserved release, whether
it was a replay, status, error code, prediction id, latency) after the upstream answered and before
the response, bounded by `--record-timeout-s`; a record that cannot be written is counted (`/routez`
`dropped_records`), never a reason to withhold an answer the worker already recorded. A malformed
client key is stored only as its digest. Every 1000 records, rows older than `--records-keep-hours`
(the recovery window, default 24) are pruned, except those of an active release operation.

A/B experiments (S09, docs/dev/adr/0053-online-ab.md, `abtest.online`): the route stays one release (the
control arm); an experiment is a separate document `.factory/runtime/experiments/<case>.json`
(`factory.runtime.experiment/v1`) the router reloads like the route. While it is active and its control
arm is the route's release, a prediction request (other than the replay of a finished key) is assigned:
the subject is taken from the records as the plan's unit says (a request of several subjects is 422
`mixed_subjects`; a missing subject follows the plan: 422 `unknown_subject`, or control without the
experiment), its first assignment is recorded through S06's `ABStore.assign` with the plan's digest,
and the request goes to the assigned arm's worker with the assignment as a claim (`X-Factory-AB-*`).
An unfinished key resumes on the arm it was reserved for. When the treatment's worker cannot answer
(not reachable, not ready, not identified as the treatment's worker) or the kill switch is set, control
answers with the claim marked as a fallback (the assigned arm is never rewritten). An experiment that
cannot be applied or recorded is 503 `experiment_unavailable`: never an unassigned prediction.
Responses add `X-Factory-AB-Experiment`, `X-Factory-AB-Arm` (assigned), `X-Factory-AB-Served-Arm` and
`X-Factory-AB-Fallback`.

Every upstream answer must name the worker the router sent it to (`X-Factory-Candidate`, and
`X-Factory-Release` when present, set by every worker response, S09): an answer that names another
candidate or release, or none, is never passed on - 503 `upstream_mismatch` / `upstream_unidentified`
(the treatment's falls back to control). The headers are written by the worker process; a process of
the same user can write them too (`native`, docs/design/10-security.md).

Endpoints (127.0.0.1 only, Host must be 127.0.0.1/localhost, no CORS):
- `GET /livez`: 200 while the process runs.
- `GET /readyz`: 200 with case, generation, release id and candidate only if the route is loaded and
  the upstream's `/readyz` is 200 for the route's candidate; else 503 `not_ready` with reasons.
- `GET /routez`: the loaded route (generation, release, upstream, retained releases), the in-flight
  requests per generation and the number of request records that could not be written.
- `POST /v1/{case}/predict`: forwarded to the upstream's `POST /v1/predict` with the body and the
  `Content-Type`, `Idempotency-Key`, `X-Request-ID` and `Accept` headers. Without an
  `Idempotency-Key` the router generates one, so a client can always retry a lost answer safely
  (the worker replays recorded predictions, S02). The upstream's status and body are returned with
  `Content-Type`, `Idempotency-Key`, `X-Prediction-ID`, `X-Request-ID`, `Retry-After`, plus
  `X-Factory-Route-Generation` and `X-Factory-Release`.
- `POST /v1/{case}/exposures` (S09): `{"exposure_id", "prediction_id", "shown", "reason"}` - whether a
  prediction made under an experiment was actually shown (a reason code when not), at the router's now;
  201 recorded, 200 an identical resend, 404 `unknown_prediction`, 409 `duplicate_exposure`.
- `POST /v1/{case}/outcomes` (S09): `{"outcome_id", "prediction_id", "value", "event_at"}` - an outcome
  of that prediction's subject, observed now; 201, 200 an identical resend, 404 `unknown_prediction`,
  409 `duplicate_outcome` (kept as S06's conflicting duplicate: the analysis is invalid).
  Both require `Content-Type: application/json` and are written through S06's `ABStore`.
- Router-side answers: 404 `unknown_route`, 413 `payload_too_large`, 422 `mixed_subjects` /
  `unknown_subject` / `invalid_subject`, 503 `not_ready` / `upstream_unavailable` /
  `experiment_unavailable` / `upstream_mismatch` / `upstream_unidentified` (with `Retry-After`), 504
  `upstream_timeout`. The router never records or answers a prediction itself.

Bodies are never logged; access lines keep method, a known route (else `/<other>`) and status.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import logging
import math
import re
import signal
import socket
import sqlite3
import sys
import threading
import time
import uuid
from collections import Counter
from collections.abc import AsyncGenerator, Generator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from types import FrameType
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx
import uvicorn
from filelock import FileLock
from pydantic import ValidationError, field_validator
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route as StarletteRoute
from uvicorn.config import LOGGING_CONFIG

from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.cli.case_args import case_type
from mlops_factory.contracts.base import (
    Digest,
    FactoryModel,
    Identifier,
    NonNegInt,
    RecordCaseId,
    UtcDateTime,
)
from mlops_factory.paths import FactoryPaths, ProjectRootError, find_project_root
from mlops_factory.runtime.manifest import atomic_write_text, layout, now

ROUTE_SCHEMA = "factory.runtime.route/v1"
LOOPBACK_HOST = "127.0.0.1"
DEFAULT_TIMEOUT_S = 15.0  # above the worker's default inference timeout (10 s): its 504 comes through
DEFAULT_MAX_BODY_BYTES = 1 << 20
DEFAULT_RECORD_TIMEOUT_S = 0.5
BACKLOG = 128
UNFINISHED = ("reserved", "failed")  # prediction reservations a resend resumes (serving.records)
RECHECK = ("assignment_required", "assignment_stale")  # S09: the worker saw another experiment state
_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:\-]{0,127}")
_ERROR_CODE = re.compile(r"[a-z][a-z0-9_]{0,63}")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
EXIT_OK, EXIT_FAIL, EXIT_ROOT, EXIT_USAGE, EXIT_PORT_IN_USE = 0, 1, 3, 64, 75
FORWARD_REQUEST = ("content-type", "idempotency-key", "x-request-id", "accept")
FORWARD_RESPONSE = (
    "content-type",
    "idempotency-key",
    "x-prediction-id",
    "x-request-id",
    "retry-after",
    "idempotent-replayed",
)
DEFAULT_RECORDS_KEEP_HOURS = 24.0  # the deployment contracts' keep_previous_release_hours default
PRUNE_EVERY = 1000  # request records written between two prunes
PROBE_TTL_S = 1.0  # how long a retained worker's /readyz answer is trusted

log = logging.getLogger("mlops_factory.runtime.router")


class RouteError(RuntimeError):
    pass


class RouteConflict(RouteError):
    """The route's generation is not the one the writer expected."""


def loopback_upstream(value: str) -> str:
    parts = urlsplit(value)
    if (
        parts.scheme != "http"
        or parts.hostname != LOOPBACK_HOST
        or parts.port is None
        or parts.path not in ("", "/")
        or parts.query
        or parts.fragment
        or parts.username
        or parts.password
    ):
        raise ValueError(f"upstream must be http://{LOOPBACK_HOST}:<port>, got {value!r}")
    return f"http://{LOOPBACK_HOST}:{parts.port}"


class RetainedRelease(FactoryModel):
    """A release replaced by a switch whose worker still runs (S05): resends of its unfinished
    keys are sent there."""

    release_id: Identifier
    candidate: Digest
    upstream: str

    @field_validator("upstream")
    @classmethod
    def _loopback(cls, value: str) -> str:
        return loopback_upstream(value)


class RouteDoc(FactoryModel):
    schema_version: Literal["factory.runtime.route/v1"] = "factory.runtime.route/v1"
    case: RecordCaseId
    generation: NonNegInt
    release_id: Identifier
    candidate: Digest
    upstream: str
    written_at: UtcDateTime
    retained: tuple[RetainedRelease, ...] = ()

    @field_validator("upstream")
    @classmethod
    def _loopback(cls, value: str) -> str:
        return loopback_upstream(value)

    def retained_release(self, release_id: str) -> RetainedRelease | None:
        return next((r for r in self.retained if r.release_id == release_id), None)


def route_path(paths: FactoryPaths, case: str) -> Path:
    if case not in CASES:
        raise ValueError(f"unknown case {case!r}")
    return layout(paths).routes / f"{case}.json"


def read_route(paths: FactoryPaths, case: str) -> RouteDoc | None:
    path = route_path(paths, case)
    try:
        return RouteDoc.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise RouteError(f"route document {path.name} is unreadable: {type(exc).__name__}") from exc


def publish_route(
    paths: FactoryPaths,
    *,
    case: str,
    generation: int,
    release_id: str,
    candidate: str,
    upstream: str,
    expected_generation: int | None,
    retained: Sequence[RetainedRelease] = (),
) -> RouteDoc:
    """Write the route if the current one has `expected_generation` (None: no route yet), else
    `RouteConflict`. Every successful write strictly increases the generation: a generation names
    exactly one route (release, candidate, upstream, retained releases) and is never rewritten."""
    path = route_path(paths, case)
    doc = RouteDoc(
        case=case,  # ty: ignore[invalid-argument-type]
        generation=generation,
        release_id=release_id,
        candidate=candidate,
        upstream=upstream,
        written_at=now(),
        retained=tuple(r for r in retained if r.release_id != release_id),
    )
    with FileLock(str(path.with_name(f"{path.name}.lock")), timeout=30):
        try:
            current = read_route(paths, case)
        except RouteError:
            if expected_generation is not None:
                raise
            current = None  # an unreadable first document is replaced (the router ignores it anyway)
        have = None if current is None else current.generation
        if have != expected_generation:
            raise RouteConflict(f"route {case} is at generation {have}, not {expected_generation}")
        if have is not None and generation <= have:
            raise RouteConflict(f"route {case} generation must increase beyond {have}, got {generation}")
        atomic_write_text(path, json.dumps(doc.model_dump(mode="json"), indent=1) + "\n")
    return doc


# ----------------------------------------------------------------------------- route table


class RouteTable:
    """The route in use, reloaded when the document file changes (validated, never regressing).

    `enter()` picks the route for a request and counts it in flight under its generation, under the
    same lock as the reload, so a reported generation is never followed by a request routed under
    an older one."""

    def __init__(self, path: Path, case: str) -> None:
        self.path = path
        self.case = case
        self.route: RouteDoc | None = None
        self._stamp: tuple[int, int, int] | None = None
        self._lock = threading.Lock()
        self._in_flight: Counter[int] = Counter()

    def _refresh(self) -> None:
        try:
            st = self.path.stat()
            stamp = (st.st_ino, st.st_mtime_ns, st.st_size)
        except OSError:
            return
        if stamp != self._stamp:
            self._stamp = stamp
            self._load()

    def get(self) -> RouteDoc | None:
        with self._lock:
            self._refresh()
            return self.route

    def enter(self) -> RouteDoc | None:
        """The route for a new request, counted in flight under its generation (`leave` ends it)."""
        with self._lock:
            self._refresh()
            if self.route is not None:
                self._in_flight[self.route.generation] += 1
            return self.route

    def leave(self, generation: int) -> None:
        with self._lock:
            self._in_flight[generation] -= 1
            if self._in_flight[generation] <= 0:
                del self._in_flight[generation]

    def snapshot(self) -> tuple[RouteDoc | None, dict[int, int]]:
        with self._lock:
            self._refresh()
            return self.route, dict(self._in_flight)

    def _load(self) -> None:
        try:
            doc = RouteDoc.model_validate(json.loads(self.path.read_text(encoding="utf-8")))
        except (OSError, ValueError, ValidationError) as exc:
            log.warning("route document ignored: %s", type(exc).__name__)
            return
        if doc.case != self.case:
            log.warning(
                "route document ignored: it names case %s, this router serves %s", doc.case, self.case
            )
            return
        if self.route is not None and doc != self.route and doc.generation <= self.route.generation:
            log.warning(
                "route document ignored: generation %d does not increase %d in use",
                doc.generation,
                self.route.generation,
            )
            return
        if self.route is None or doc != self.route:
            log.info(
                "route %s generation %d -> release %s at %s",
                doc.case,
                doc.generation,
                doc.release_id,
                doc.upstream,
            )
        self.route = doc


# ----------------------------------------------------------------------------- request records


@dataclass(frozen=True)
class Reservation:
    """What the prediction records say about an Idempotency-Key (no input, no answer)."""

    release_id: str
    candidate: str
    state: str
    plan_digest: str | None = None  # S09: the experiment plan the key was reserved under (None: none)


class RouterRecords:
    """The router's reads of prediction reservations and its writes of request records, both in
    `.factory/control.sqlite`, each bounded by `timeout_s` (busy timeout and statement deadline)."""

    def __init__(
        self,
        db_path: Path,
        case: str,
        *,
        timeout_s: float = DEFAULT_RECORD_TIMEOUT_S,
        keep_hours: float = DEFAULT_RECORDS_KEEP_HOURS,
    ) -> None:
        from mlops_factory.control.db import connect, migrate

        self.case = case
        self.db_path = Path(db_path)
        self.timeout_s = float(timeout_s)
        self.keep_s = float(keep_hours) * 3600.0
        self.dropped = 0
        self.pruned = 0
        self._written = 0
        self._lock = threading.Lock()
        self._deadline = math.inf
        self.conn = connect(db_path)
        for attempt in range(3):  # two processes migrating a fresh database at once
            try:
                migrate(self.conn)
                break
            except sqlite3.OperationalError:
                if attempt == 2:
                    self.conn.close()
                    raise
                time.sleep(0.05 * (attempt + 1))
        self.conn.set_progress_handler(lambda: 1 if time.monotonic() > self._deadline else 0, 1000)

    def close(self) -> None:
        with contextlib.suppress(sqlite3.Error):
            self.conn.close()

    @contextlib.contextmanager
    def _bounded(self) -> Generator[sqlite3.Connection]:
        if not self._lock.acquire(timeout=self.timeout_s):
            raise sqlite3.OperationalError("router record store busy in this process")
        try:
            self.conn.execute(f"PRAGMA busy_timeout={max(1, int(self.timeout_s * 1000))}")
            self._deadline = time.monotonic() + self.timeout_s
            yield self.conn
        finally:
            self._deadline = math.inf
            self._lock.release()

    def lookup(self, key: str) -> Reservation | None:
        try:
            with self._bounded() as conn:
                row = conn.execute(
                    "SELECT release_id, candidate, state, ab_plan_digest FROM prediction_requests"
                    " WHERE idempotency_key=?",
                    (key,),
                ).fetchone()
        except sqlite3.Error as exc:
            log.warning("reservation lookup failed (%s): routed by the route", type(exc).__name__)
            return None
        if row is None:
            return None
        return Reservation(row["release_id"], row["candidate"], row["state"], row["ab_plan_digest"])

    def record(
        self,
        *,
        route: RouteDoc,
        release_id: str,
        upstream: str,
        key: str,
        client_key: bool,
        reserved: bool,
        replayed: bool,
        status: int,
        error: str | None,
        prediction_id: str | None,
        latency_ms: float,
    ) -> bool:
        epoch = time.time()
        at = now().isoformat().replace("+00:00", "Z")
        try:
            with self._bounded() as conn:
                conn.execute(
                    "INSERT INTO route_requests(case_id, epoch, at, generation, release_id, upstream,"
                    " idempotency_key, client_key, reserved, replayed, status, error, prediction_id,"
                    " latency_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        self.case,
                        epoch,
                        at,
                        route.generation,
                        release_id,
                        upstream,
                        stored_key(key),
                        int(client_key),
                        int(reserved),
                        int(replayed),
                        status,
                        error,
                        prediction_id if prediction_id and _KEY.fullmatch(prediction_id) else None,
                        round(max(0.0, latency_ms), 3),
                    ),
                )
                self._written += 1
                if self._written % PRUNE_EVERY == 0:
                    cur = conn.execute(
                        "DELETE FROM route_requests WHERE case_id=? AND epoch < ? AND epoch < COALESCE("
                        "(SELECT min(started_epoch) FROM release_operations"
                        " WHERE case_id=? AND ended_epoch IS NULL), ?)",
                        (self.case, epoch - self.keep_s, self.case, epoch),
                    )
                    self.pruned += int(cur.rowcount)
        except sqlite3.Error as exc:
            self.dropped += 1
            log.warning("request record not written (%s)", type(exc).__name__)
            return False
        return True


def stored_key(key: str) -> str:
    """A well-formed key as it is (the prediction records keep it too); anything else - client text
    that the worker refuses - only as its digest."""
    if _KEY.fullmatch(key):
        return key
    from mlops_factory.canonical import digest_bytes

    return "malformed:" + digest_bytes(key.encode("utf-8", "surrogateescape")).removeprefix("sha256:")


def bare_key(value: str) -> str | None:
    """The Idempotency-Key as the worker reads it (a bare or RFC 8941 quoted token), or None."""
    key = value.strip()
    if len(key) >= 2 and key[0] == key[-1] == '"':
        key = key[1:-1]
    return key if _KEY.fullmatch(key) else None


def _error_code(r: httpx.Response) -> str | None:
    """The `error` code of an upstream error body (our worker's JSON), never any other text."""
    if r.status_code < 400 or len(r.content) > 65536:
        return None
    try:
        code = json.loads(r.content).get("error")
    except (ValueError, AttributeError):
        return "unparsed"
    return code if isinstance(code, str) and _ERROR_CODE.fullmatch(code) else "unparsed"


# ----------------------------------------------------------------------------- app


def _error(status: int, code: str, detail: str, **headers: str) -> JSONResponse:
    return JSONResponse({"error": code, "detail": detail}, status_code=status, headers=headers or None)


class _TooLarge(Exception):
    pass


async def _read_body(request: Request, limit: int) -> bytes:
    length = request.headers.get("content-length")
    if length is not None and (not length.isdigit() or int(length) > limit):
        raise _TooLarge
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise _TooLarge
        chunks.append(chunk)
    return b"".join(chunks)


def _reject_constant(name: str) -> Any:
    raise ValueError(f"{name} is not a JSON number")


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError("duplicate key")
        out[k] = v
    return out


def _json(body: bytes) -> Any:
    """Strict JSON (no NaN/Infinity, unique keys), or ValueError: the router parses only to find an
    A/B subject or an intake document; whatever it refuses, the worker refuses too."""
    return json.loads(body.decode("utf-8"), parse_constant=_reject_constant, object_pairs_hook=_unique_pairs)


def request_records(body: bytes) -> list[dict[str, Any]] | None:
    """The `{"records": [<object>, ...]}` of a prediction body, or None (the worker answers it 4xx)."""
    try:
        doc = _json(body)
    except (ValueError, UnicodeDecodeError, RecursionError):
        return None
    if not isinstance(doc, dict) or set(doc) != {"records"}:
        return None
    records = doc["records"]
    if not isinstance(records, list) or not records or not all(isinstance(r, dict) for r in records):
        return None
    return records


def identity_problem(r: httpx.Response, release_id: str, candidate: str) -> str | None:
    """Why an upstream answer is not from the worker of `release_id` / `candidate` (S09): every worker
    response names its candidate (and release); None when it does."""
    got_candidate = r.headers.get("x-factory-candidate")
    got_release = r.headers.get("x-factory-release")
    if got_candidate is None:
        return "upstream_unidentified"
    if got_candidate != candidate or (got_release is not None and got_release != release_id):
        return "upstream_mismatch"
    return None


@dataclass(frozen=True)
class ABRoute:
    """Where an experiment request goes (S09): the assignment claim, the arm that answers it, control (the
    fallback), whether a failed treatment may fall back, and whether the key is reserved for the target."""

    claim: Any  # abtest.online.Claim
    target: Any  # abtest.online.ArmBinding
    control: Any
    may_fall_back: bool
    reserved_for_key: bool
    experiment_id: str


def create_app(
    table: RouteTable,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    transport: httpx.AsyncBaseTransport | None = None,
    records: RouterRecords | None = None,
    experiments: Any = None,
) -> Starlette:
    """The router app. `experiments` (S09, `abtest.online.RouterExperiments`) defaults to the case's
    experiment document next to the route document, recorded in the request records' database."""
    from mlops_factory.abtest import online

    state: dict[str, httpx.AsyncClient] = {}
    own_experiments = experiments is None
    if experiments is None:
        experiments = online.RouterExperiments(
            table.path.parent.parent / "experiments" / f"{table.case}.json",
            table.case,
            db_path=None if records is None else records.db_path,
            timeout_s=DEFAULT_RECORD_TIMEOUT_S if records is None else records.timeout_s,
        )
    ab: online.RouterExperiments = experiments
    mismatches: Counter[str] = Counter()

    @asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncGenerator[None]:
        async with httpx.AsyncClient(
            trust_env=False,  # never a proxy: the upstream is loopback
            timeout=httpx.Timeout(timeout_s, connect=2.0),
            transport=transport,
            follow_redirects=False,
        ) as client:
            state["client"] = client
            try:
                yield
            finally:
                if own_experiments:
                    ab.close()

    async def livez(request: Request) -> Response:
        return JSONResponse({"status": "ok"})

    async def readyz(request: Request) -> Response:
        route = table.get()
        if route is None:
            return _error(503, "not_ready", f"no route for {table.case}", **{"Retry-After": "1"})
        try:
            r = await state["client"].get(route.upstream + "/readyz", timeout=2.0)
            body = r.json() if r.status_code == 200 else None
        except (httpx.HTTPError, ValueError):
            body = None
        if not isinstance(body, dict) or body.get("candidate") != route.candidate:
            return _error(
                503,
                "not_ready",
                f"upstream of {route.release_id} is not ready for its candidate",
                **{"Retry-After": "1"},
            )
        return JSONResponse(
            {
                "status": "ready",
                "case": route.case,
                "generation": route.generation,
                "release_id": route.release_id,
                "candidate": route.candidate,
                "upstream": route.upstream,
            }
        )

    async def routez(request: Request) -> Response:
        route, in_flight = table.snapshot()
        if route is None:
            return _error(503, "not_ready", f"no route for {table.case}", **{"Retry-After": "1"})
        experiment = await run_in_threadpool(ab.snapshot)
        return JSONResponse(
            {
                "case": route.case,
                "generation": route.generation,
                "release_id": route.release_id,
                "candidate": route.candidate,
                "upstream": route.upstream,
                "retained": [r.model_dump(mode="json") for r in route.retained],
                "in_flight": {str(g): n for g, n in sorted(in_flight.items())},
                "records": records is not None,
                "dropped_records": records.dropped if records is not None else 0,
                "experiment": experiment,
                "answers_refused": dict(sorted(mismatches.items())),
            }
        )

    probes: dict[tuple[int, str], tuple[float, str | None]] = {}

    async def serves(generation: int, kept: RetainedRelease) -> bool:
        """The retained worker answers `/readyz` for the retained candidate (trusted PROBE_TTL_S, and
        only for the route generation it was asked under: a new generation may reuse the port)."""
        t = time.monotonic()
        hit = probes.get((generation, kept.upstream))
        if hit is None or t - hit[0] >= PROBE_TTL_S:
            got: str | None = None
            try:
                r = await state["client"].get(kept.upstream + "/readyz", timeout=1.0)
                body = r.json() if r.status_code == 200 else None
                got = body.get("candidate") if isinstance(body, dict) else None
            except (httpx.HTTPError, ValueError):
                got = None
            hit = (t, got if isinstance(got, str) else None)
            probes[(generation, kept.upstream)] = hit
        return hit[1] == kept.candidate

    def answered_by(r: httpx.Response, found: Reservation | None, bare: str | None) -> str | None:
        """The release that produced a replayed answer: the key's record, else the body's candidate."""
        if found is not None and found.state == "ok":
            return found.release_id
        if bare is not None and records is not None:
            again = records.lookup(bare)
            if again is not None and again.state == "ok":
                return again.release_id
        try:
            candidate = json.loads(r.content).get("candidate")
        except (ValueError, AttributeError):
            return None
        if isinstance(candidate, str) and _DIGEST.fullmatch(candidate):
            release: str = "rel-" + candidate.removeprefix("sha256:")  # the single-slot release id (S04)
            return release
        return None

    def ab_route(route: RouteDoc, body: bytes, found: Reservation | None) -> ABRoute | Response | None:
        """S09 (in a worker thread: database and digest work): the experiment route of a request, a
        router answer (422 for a subject the plan refuses or a request of several subjects, 503 when the
        experiment cannot be applied or recorded, or for an unfinished treatment key whose worker cannot
        take it), or None (no experiment applies: the route's worker)."""
        unavailable = _error(
            503,
            "reserved_release_unavailable",
            "the worker of the release this Idempotency-Key is reserved for is not available",
            **{"Retry-After": "1"},
        )
        try:
            applied = ab.applied(route)
            if applied is None:
                return None
            experiment = applied.binding.experiment_id
            unfinished = found is not None and found.state in UNFINISHED
            if unfinished and found is not None and found.plan_digest != applied.digest:
                # reserved outside the running plan (before its start, under another plan or version):
                # it finishes outside the experiment, on the release it was reserved for
                return None
            recs = request_records(body)
            if recs is None:
                return None  # not a prediction body: the route's worker answers it 4xx
            try:
                subject = ab.subject(applied, recs)
            except online.MixedSubjects:
                return _error(422, "mixed_subjects", "under an A/B experiment one request has one subject")
            except ValueError:
                return _error(
                    422, "invalid_subject", "the request's subject cannot be used for an assignment"
                )
            try:
                decision = ab.assign(applied, subject)
            except online.ExperimentOver:
                return None  # the run has ended: served as outside any experiment
            if decision is None:
                return _error(
                    422, "unknown_subject", "the experiment's plan refuses requests without a subject"
                )
            control, treatment = applied.control, applied.treatment
            claim = online.Claim.of(decision)
            assigned_treatment = decision.arm != control.arm
            if unfinished and found is not None:
                kept = applied.binding.arm_of(found.release_id, found.candidate)
                if kept is not None and kept.role == "treatment":
                    # an unfinished treatment key resumes on the treatment's worker or nowhere (never
                    # moved; under the kill switch it gets no fresh treatment prediction)
                    if treatment is None or ab.kill_switch():
                        return unavailable
                    return ABRoute(claim, treatment, control, False, True, experiment)
                if kept is not None:  # reserved for control: resumes there (a fallback stays one)
                    if assigned_treatment:
                        claim = claim.with_fallback(online.FALLBACK_RESUMED)
                    return ABRoute(claim, control, control, False, True, experiment)
            if not assigned_treatment:
                return ABRoute(claim, control, control, False, False, experiment)
            if ab.kill_switch():
                return ABRoute(
                    claim.with_fallback(online.FALLBACK_KILL_SWITCH),
                    control,
                    control,
                    False,
                    False,
                    experiment,
                )
            if treatment is None:  # no worker can be the treatment's now (e.g. after a restart)
                return ABRoute(
                    claim.with_fallback(online.FALLBACK_UNREACHABLE),
                    control,
                    control,
                    False,
                    False,
                    experiment,
                )
            return ABRoute(claim, treatment, control, True, False, experiment)
        except online.ExperimentUnavailable as exc:
            log.error("experiment not applied: %s", exc)  # our text: no request content
            return _error(
                503,
                "experiment_unavailable",
                "the case's A/B experiment cannot be applied or recorded now; nothing was predicted",
                **{"Retry-After": "1"},
            )

    async def predict(request: Request) -> Response:
        case = request.path_params["case"]
        if case != table.case:
            return _error(404, "unknown_route", "this router has no route for that case")
        if table.get() is None:
            return _error(503, "not_ready", f"no route for {case}", **{"Retry-After": "1"})
        try:
            body = await _read_body(request, max_body_bytes)
        except _TooLarge:
            return _error(413, "payload_too_large", f"bodies are limited to {max_body_bytes} bytes")
        headers = {k: v for k in FORWARD_REQUEST if (v := request.headers.get(k)) is not None}
        client_key = "idempotency-key" in headers
        key = headers.setdefault("idempotency-key", "rt-" + uuid.uuid4().hex)
        found: Reservation | None = None
        bare = bare_key(key) if client_key else None
        if bare is not None and records is not None:
            found = await run_in_threadpool(records.lookup, bare)

        async def forward() -> tuple[Response, RouteDoc, str, str, bool, bool, str | None]:
            """One routing of the request (see `predict`)."""
            route = table.enter()
            if route is None:  # pragma: no cover - a loaded route is never unloaded
                raise RuntimeError("the route was unloaded")
            release_id, upstream, reserved, replayed = route.release_id, route.upstream, False, False
            expected = route.candidate
            error: str | None = None
            try:
                unavailable = False
                plan: ABRoute | Response | None = None
                if not (found is not None and found.state == "ok"):  # a finished key replays anywhere
                    plan = await run_in_threadpool(ab_route, route, body, found)
                if isinstance(plan, Response):
                    error = _error_code_of(plan)
                    plan.headers["X-Factory-Route-Generation"] = str(route.generation)
                    plan.headers["Idempotency-Key"] = key
                    resp: Response = plan
                    ab_plan: ABRoute | None = None
                else:
                    ab_plan = plan
                if ab_plan is not None:
                    release_id, upstream = ab_plan.target.release_id, ab_plan.target.upstream
                    expected, reserved = ab_plan.target.candidate, ab_plan.reserved_for_key
                elif (
                    not isinstance(plan, Response)
                    and found is not None
                    and found.release_id != route.release_id
                    and found.state in (*UNFINISHED, "ok")
                    and (kept := route.retained_release(found.release_id)) is not None
                    and kept.candidate == found.candidate
                ):
                    if await serves(route.generation, kept):
                        release_id, upstream, reserved = kept.release_id, kept.upstream, True
                        expected = kept.candidate
                    elif found.state in UNFINISHED:
                        # never to another candidate's worker: the client retries (e.g. after a rollback)
                        release_id, unavailable = found.release_id, True
                meta = {
                    "X-Factory-Route-Generation": str(route.generation),
                    "X-Factory-Release": release_id,
                    "Idempotency-Key": key,
                }
                if reserved:
                    meta["X-Factory-Reserved-Release"] = "true"
                if isinstance(plan, Response):
                    resp = plan
                elif unavailable:
                    error = "reserved_release_unavailable"
                    resp = _error(
                        503,
                        error,
                        "the worker of the release this Idempotency-Key is reserved for is not available",
                        **meta,
                        **{"Retry-After": "1"},
                    )
                else:
                    send = dict(headers)
                    if ab_plan is not None:
                        send.update(ab_plan.claim.headers())
                        meta["X-Factory-AB-Experiment"] = ab_plan.experiment_id
                        meta["X-Factory-AB-Arm"] = ab_plan.claim.arm
                        if ab_plan.claim.fallback is not None:  # kill switch, resumed fallback key
                            meta["X-Factory-AB-Fallback"] = ab_plan.claim.fallback
                    try:
                        try:
                            r = await state["client"].post(
                                upstream + "/v1/predict", content=body, headers=send
                            )
                            why = identity_problem(r, release_id, expected)
                            if (
                                why is None
                                and ab_plan is not None
                                and ab_plan.may_fall_back
                                and r.status_code == 503
                                and _error_code(r) == "not_ready"
                            ):
                                why = online.FALLBACK_NOT_READY
                        except httpx.TransportError as exc:
                            if (
                                isinstance(exc, httpx.ConnectError)
                                and ab_plan is not None
                                and ab_plan.may_fall_back
                            ):
                                why = online.FALLBACK_UNREACHABLE  # the treatment is down: control answers
                            else:
                                if not reserved or ab_plan is not None:
                                    raise
                                probes.pop((route.generation, upstream), None)
                                if found is None or found.state != "ok":
                                    raise
                                # a finished key is replayed by any worker: the route's one answers instead
                                release_id, upstream, reserved = route.release_id, route.upstream, False
                                expected = route.candidate
                                meta["X-Factory-Release"] = release_id
                                meta.pop("X-Factory-Reserved-Release", None)
                                r = await state["client"].post(
                                    upstream + "/v1/predict", content=body, headers=send
                                )
                                why = identity_problem(r, release_id, expected)
                        if why is not None and ab_plan is not None and ab_plan.may_fall_back:
                            # the treatment cannot answer: control answers, recorded as a fallback (ITT)
                            mismatches[f"fallback:{why}"] += 1
                            reason = online.FALLBACK_UNIDENTIFIED if why.startswith("upstream_") else why
                            claim = ab_plan.claim.with_fallback(reason)
                            control = ab_plan.control
                            release_id, upstream, expected = (
                                control.release_id,
                                control.upstream,
                                control.candidate,
                            )
                            meta["X-Factory-Release"] = release_id
                            meta["X-Factory-AB-Fallback"] = reason
                            send.update(claim.headers())
                            r = await state["client"].post(
                                upstream + "/v1/predict", content=body, headers=send
                            )
                            why = identity_problem(r, release_id, expected)
                    except httpx.TimeoutException:
                        error = "upstream_timeout"
                        resp = _error(
                            504,
                            error,
                            f"no answer within {timeout_s:g} s; retry with the same Idempotency-Key",
                            **meta,
                        )
                    except httpx.HTTPError:
                        # a key reserved for a retained release whose worker just went away is never
                        # moved: the same answer as when the probe already saw it gone
                        error = "reserved_release_unavailable" if reserved else "upstream_unavailable"
                        resp = _error(
                            503,
                            error,
                            "the release's worker is not reachable",
                            **meta,
                            **{"Retry-After": "1"},
                        )
                    else:
                        if why is not None:
                            # never an answer of an unknown process under a release's name (S09)
                            mismatches[why] += 1
                            error = why
                            resp = _error(
                                503,
                                why,
                                "the answering process is not the worker of the routed release",
                                **meta,
                                **{"Retry-After": "1"},
                            )
                        else:
                            # `why` is None only after a post answered (the fallback path posts again)
                            answer: httpx.Response = r  # ty: ignore[possibly-unresolved-reference]
                            out = {k: v for k in FORWARD_RESPONSE if (v := answer.headers.get(k)) is not None}
                            out.update({k: v for k, v in meta.items() if k != "Idempotency-Key"})
                            out.setdefault("idempotency-key", key)
                            if ab_plan is not None:
                                ctl_arm = ab_plan.control
                                served = ctl_arm if release_id == ctl_arm.release_id else ab_plan.target
                                out["X-Factory-AB-Served-Arm"] = served.arm
                            replayed = (
                                answer.status_code == 200
                                and answer.headers.get("idempotent-replayed") == "true"
                            )
                            if replayed:  # the stored answer of a finished key names the release that made it
                                first = await run_in_threadpool(answered_by, answer, found, bare)
                                release_id = first or release_id
                                out["X-Factory-Release"] = release_id
                            error = _error_code(answer)
                            resp = Response(
                                content=answer.content, status_code=answer.status_code, headers=out
                            )
            finally:
                table.leave(route.generation)
            return resp, route, release_id, upstream, reserved, replayed, error  # ty: ignore[unsound-return]

        t0 = time.perf_counter()
        resp, route, release_id, upstream, reserved, replayed, error = await forward()
        if resp.status_code == 409 and error in RECHECK:
            # the experiment started or stopped between the router's read and the worker's (the worker
            # reserved nothing): route the request again on the state as it is now
            resp, route, release_id, upstream, reserved, replayed, error = await forward()
        if records is not None:
            await run_in_threadpool(
                lambda: records.record(
                    route=route,
                    release_id=release_id,
                    upstream=upstream,
                    key=bare or key,
                    client_key=client_key,
                    reserved=reserved,
                    replayed=replayed,
                    status=resp.status_code,
                    error=error,
                    prediction_id=resp.headers.get("x-prediction-id"),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
            )
        return resp

    async def intake(request: Request, kind: str) -> Response:
        """S09: an exposure or an outcome of a prediction made under an experiment (apart from the
        prediction itself; written through S06's ABStore)."""
        if request.path_params["case"] != table.case:
            return _error(404, "unknown_route", "this router has no route for that case")
        media = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
        if media != "application/json":
            return _error(415, "unsupported_media_type", "Content-Type must be application/json")
        try:
            raw = await _read_body(request, max_body_bytes)
        except _TooLarge:
            return _error(413, "payload_too_large", f"bodies are limited to {max_body_bytes} bytes")
        try:
            doc = _json(raw)
        except (ValueError, UnicodeDecodeError, RecursionError):
            return _error(400, "invalid_json", "body is not strict JSON")
        fn = ab.record_exposure if kind == "exposure" else ab.record_outcome
        status, out = await run_in_threadpool(fn, doc)
        return JSONResponse(out, status_code=status)

    async def exposures(request: Request) -> Response:
        return await intake(request, "exposure")

    async def outcomes(request: Request) -> Response:
        return await intake(request, "outcome")

    async def not_found(request: Request, exc: Exception) -> Response:
        return _error(404, "not_found", "unknown path")

    routes = [
        StarletteRoute("/livez", livez, methods=["GET"]),
        StarletteRoute("/readyz", readyz, methods=["GET"]),
        StarletteRoute("/routez", routez, methods=["GET"]),
        StarletteRoute("/v1/{case}/predict", predict, methods=["POST"]),
        StarletteRoute("/v1/{case}/exposures", exposures, methods=["POST"]),
        StarletteRoute("/v1/{case}/outcomes", outcomes, methods=["POST"]),
    ]
    return Starlette(
        routes=routes,
        middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=[LOOPBACK_HOST, "localhost"])],
        exception_handlers={404: not_found},
        lifespan=lifespan,
    )


def _error_code_of(resp: Response) -> str | None:
    try:
        code = json.loads(bytes(resp.body)).get("error")
    except (ValueError, AttributeError):
        return None
    return code if isinstance(code, str) and _ERROR_CODE.fullmatch(code) else None


# ----------------------------------------------------------------------------- serving


class PortInUse(RouteError):
    pass


def bind_listener(port: int) -> socket.socket:
    """Refuse an occupied port without touching its owner; return the bound, listening socket."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(1.0)
        if probe.connect_ex((LOOPBACK_HOST, port)) == 0:
            raise PortInUse(f"port {port} on {LOOPBACK_HOST} is already in use")
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((LOOPBACK_HOST, port))
        sock.listen(BACKLOG)
    except OSError as exc:
        sock.close()
        raise PortInUse(f"port {port} on {LOOPBACK_HOST} is already in use ({exc.strerror or exc})") from exc
    return sock


_KNOWN = frozenset(
    {
        "/livez",
        "/readyz",
        "/routez",
        *(f"/v1/{c}/{what}" for c in CASES for what in ("predict", "exposures", "outcomes")),
    }
)


class _AccessRouteFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if isinstance(args, tuple) and len(args) == 5:
            client, method, path, version, status = args
            route = str(path).split("?", 1)[0]
            record.args = (client, method, route if route in _KNOWN else "/<other>", version, status)
        return True


def _log_config() -> dict[str, Any]:
    cfg: dict[str, Any] = copy.deepcopy(LOGGING_CONFIG)
    for formatter in cfg["formatters"].values():
        formatter["use_colors"] = False
    cfg["filters"] = {"access_route": {"()": _AccessRouteFilter}}
    cfg["handlers"]["access"]["filters"] = ["access_route"]
    cfg["loggers"]["mlops_factory.runtime.router"] = {
        "handlers": ["default"],
        "level": "INFO",
        "propagate": False,
    }
    return cfg


def _ignore(signum: int, frame: FrameType | None) -> None:
    """Uvicorn re-raises the stop signal after its graceful shutdown; we then exit with 0."""


@contextlib.contextmanager
def _graceful_signals() -> Generator[None]:
    previous = {sig: signal.signal(sig, _ignore) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


@dataclass(frozen=True)
class RouterOptions:
    case: str
    port: int
    timeout_s: float = DEFAULT_TIMEOUT_S
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES
    record_timeout_s: float = DEFAULT_RECORD_TIMEOUT_S
    records_keep_hours: float = DEFAULT_RECORDS_KEEP_HOURS


def open_records(
    paths: FactoryPaths, case: str, timeout_s: float, keep_hours: float = DEFAULT_RECORDS_KEEP_HOURS
) -> RouterRecords | None:
    """The request record store, or None (logged): without it the router still routes by the route
    document, and resends go to the route's worker (which refuses a key of another release)."""
    try:
        return RouterRecords(paths.control_db, case, timeout_s=timeout_s, keep_hours=keep_hours)
    except (sqlite3.Error, OSError, RuntimeError) as exc:
        log.error("request records unavailable (%s): routing by the route document only", type(exc).__name__)
        return None


def serve(paths: FactoryPaths, opts: RouterOptions) -> int:
    table = RouteTable(route_path(paths, opts.case), opts.case)
    if table.get() is None:
        log.warning("no route document for %s yet: /readyz answers 503 until one is published", opts.case)
    records = open_records(paths, opts.case, opts.record_timeout_s, opts.records_keep_hours)
    app = create_app(table, timeout_s=opts.timeout_s, max_body_bytes=opts.max_body_bytes, records=records)
    sock = bind_listener(opts.port)
    try:
        config = uvicorn.Config(
            app,
            host=LOOPBACK_HOST,
            port=opts.port,
            reload=False,
            workers=1,
            lifespan="on",
            access_log=True,
            log_config=_log_config(),
            use_colors=False,
            proxy_headers=False,
            server_header=False,
            limit_concurrency=256,
            timeout_graceful_shutdown=math.ceil(opts.timeout_s) + 1,
        )
        server = uvicorn.Server(config)
        log.info("router for %s on http://%s:%d", opts.case, LOOPBACK_HOST, opts.port)
        with _graceful_signals():
            try:
                server.run(sockets=[sock])
            except SystemExit as exc:
                log.error("uvicorn could not start (exit %s)", exc.code)
                return EXIT_FAIL
    finally:
        sock.close()
        if records is not None:
            records.close()
    return EXIT_OK


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m mlops_factory.runtime.router", allow_abbrev=False)
    ap.add_argument("--case", required=True, type=case_type(), choices=CASES)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S)
    ap.add_argument("--max-body-bytes", type=int, default=DEFAULT_MAX_BODY_BYTES)
    ap.add_argument("--record-timeout-s", type=float, default=DEFAULT_RECORD_TIMEOUT_S)
    ap.add_argument("--records-keep-hours", type=float, default=DEFAULT_RECORDS_KEEP_HOURS)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not 1 <= args.port <= 65535 or not (math.isfinite(args.timeout_s) and args.timeout_s > 0):
        print("router: invalid port or timeout", file=sys.stderr)
        return EXIT_USAGE
    if args.max_body_bytes <= 0:
        print("router: --max-body-bytes must be positive", file=sys.stderr)
        return EXIT_USAGE
    if not (math.isfinite(args.record_timeout_s) and args.record_timeout_s > 0):
        print("router: --record-timeout-s must be positive", file=sys.stderr)
        return EXIT_USAGE
    if not (math.isfinite(args.records_keep_hours) and args.records_keep_hours > 0):
        print("router: --records-keep-hours must be positive", file=sys.stderr)
        return EXIT_USAGE
    try:
        root = find_project_root()
    except ProjectRootError as exc:
        print(f"router: project boundary error: {exc}", file=sys.stderr)
        return EXIT_ROOT
    try:
        return serve(
            FactoryPaths(root),
            RouterOptions(
                args.case,
                args.port,
                timeout_s=args.timeout_s,
                max_body_bytes=args.max_body_bytes,
                record_timeout_s=args.record_timeout_s,
                records_keep_hours=args.records_keep_hours,
            ),
        )
    except PortInUse as exc:
        print(f"router: refused to start: {exc}", file=sys.stderr)
        return EXIT_PORT_IN_USE


if __name__ == "__main__":
    raise SystemExit(main())
