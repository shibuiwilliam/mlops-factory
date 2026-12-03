"""FastAPI app for one verified Predictor (S01).

Endpoints
- `GET /livez`: 200 while the process runs, also during warm-up.
- `GET /readyz`: 503 until `predictor.warmup()` has finished (and after it failed), then 200 with
  the candidate digest, the numeric model version, the schema digests and the limits.
- `POST /v1/predict`: `{"records": [...]}` -> `{"candidate", "model_version", "predictions"}`.

A prediction request is handled in this order; the first failing step answers:

| step | answer |
|---|---|
| not warmed up (or warm-up failed) | 503 `not_ready` |
| Content-Type is not `application/json` | 415 `unsupported_media_type` |
| body over `max_body_bytes` (Content-Length before reading, then while streaming) | 413 `payload_too_large` |
| not UTF-8/JSON, NaN/Infinity, float overflow, int outside int64, duplicate key | 400 `invalid_json` |
| a key or string with a lone surrogate escape (e.g. `\\ud800`) | 400 `invalid_json` |
| not `{"records": [<object>, ...]}` (non-empty, no other top-level key) | 422 `invalid_input` |
| more than `info.max_batch` records | 413 `too_many_records` |
| (with a reserving recorder) `Idempotency-Key` malformed or repeated | 400 `invalid_idempotency_key` |
| `max_concurrency` inferences already running | 503 `overloaded` (+ `Retry-After`), never queued |
| (S02) no reservation (store unavailable; model is not the store's release) | 503 `record_unavailable` |
| (S02) the key was used with a different input | 409 `idempotency_key_reused` |
| (S07) the key was recorded under another digest key (or unkeyed) | 409 `idempotency_key_digest_changed` |
| (S02) the key is reserved for a release this worker does not serve | 409 `release_mismatch` |
| (S02) the key expired unfinished | 409 `idempotency_key_expired` |
| (S02) the key's attempt is still running (waited up to `timeout_s / 2`) | 409 `request_in_progress` |
| (S02) the key was completed | 200 with the stored body (`Idempotent-Replayed: true`), no inference |
| `Predictor.predict` raises `InvalidInput` | 422 `invalid_input` with its `errors` (sanitized) |
| inference not finished within `timeout_s` | 504 `timeout` (never recorded as a success) |
| output is not one finite JSON object per record (S02: keys must be Identifiers) | 500 `invalid_prediction` |
| the recorder cannot make the record durable (S02 seam) | 503 `record_unavailable`, no prediction |

Inference runs in one daemon thread per admitted request, so the event loop keeps answering
`/livez` and `/readyz` while predictions run. An admission slot is held until the thread has
really finished, also after a 504: a timed-out computation still counts against
`max_concurrency`, so slow inference cannot pile up threads.

Nothing from a request reaches the log: no body, record, key, value or predictor error text
(a predictor's messages may quote values and are untrusted), only status lines, counts and
exception class names. Responses are built outside `except` blocks and the route has an outer
guard, so no (chained) traceback carrying request text is ever logged by Uvicorn. Error bodies
are rendered with `ensure_ascii=True`, which cannot fail. FastAPI's own telemetry is switched
off (it can capture bodies).
Requests whose Host header is not 127.0.0.1/localhost are refused (DNS rebinding); requiring
`application/json` keeps browsers from sending cross-origin "simple" requests (no CORS).

Record seam (S01): `recorder.record(outcome)` runs after inference and before the response, in
the inference thread. If it raises, the prediction is not returned (503). A per-request ticket
decides under a lock between "the inference thread starts recording" and "the request timed
out": a request answered 504 is never recorded as a success, and once recording has started the
request waits for its outcome, so a recorded success is exactly what the client receives (up to
a dropped connection, which the idempotent replay covers). The recorder must bound its own write.

Reservation (S02, `serving/records.py`): a recorder that also implements `ReservingRecorder`
(`PredictionStore`) is called in the inference thread *before* `predict` with the request's
`Idempotency-Key` (generated and returned when absent) and records; it reserves the key with the
input digest and the release, replays a completed key, or refuses (409/503). After inference,
`record` completes the reservation; a timeout (the thread finishes after the 504), a predictor
error or a rejection is recorded on the reservation through `fail` (no outputs), best effort.
Responses carry `Idempotency-Key`, and on success `X-Prediction-ID` (the attempt id; the
records' events are `<id>.<index>`).

Identity and assignments (S09, docs/dev/adr/0053-online-ab.md): every response of the app carries
`X-Factory-Candidate` (the served candidate) and, with a reserving recorder, `X-Factory-Release` (its
release), so the router can refuse an answer from a process that is not the worker it routed to. A
request routed under an A/B experiment carries the router's assignment claim (`X-Factory-AB-*`,
`abtest.online.Claim`); a malformed claim is refused (400 `invalid_assignment`) before anything is
reserved, a well-formed one is passed to `reserve(..., assignment=claim)`, which checks it against the
experiment's binding (409 `assignment_mismatch`, or 409 `assignment_required` for a request without a
claim while the case's experiment runs) and records it with the prediction.

Explanations (E04, `serving/explain.py`, docs/dev/adr/0046-online-explanations.md):
`POST /v1/explain` takes the same `{"records": [...]}` body and answers
`{"candidate", "model_version", ["explanation_id",] "explanations": [<LocalExplanation>...]}`
(`factory.explanation.local/v1`), computed with *this* app's predictor object by the
`ExplanationService` given to `create_app` (bound to the served candidate at construction; a
service for another candidate is refused with ValueError). Its checks, in order:

| step | answer |
|---|---|
| not warmed up (or warm-up failed) | 503 `not_ready` |
| no explanation service, or the case has no explanation units | 501 `explanation_unavailable` |
| media type, body size, strict JSON, shape, `info.max_batch` | as for `/v1/predict` |
| more records than the service's `max_records` | 413 `too_many_records` (no truncation) |
| `max_concurrency` explanations already running | 503 `overloaded` (+ `Retry-After`), never queued |
| (thread) the record-digest key is unusable | 503 `record_unavailable`, nothing computed |
| (thread) the candidate's `validate` / the case's request builder refuses | 422 `invalid_input` |
| (thread) a record needs more predictor evaluations than allowed | 413 `explanation_budget_exceeded` |
| not finished within the service's `timeout_s` (on `ex.now()`) | 504 `timeout` (never recorded) |
| the explainer or predictor fails | 500 `explanation_failed` |
| the audit record cannot be made durable | 503 `record_unavailable`, no explanation |

Explanations run in their own daemon threads and hold slots of their own (`explain_slots`), never
the prediction slots: a running explanation does not reduce `max_concurrency` for predictions
and does not block the event loop. They never reserve or record predictions; `Idempotency-Key`
is not used. Success responses carry `X-Explanation-ID` when the explanation was recorded.

Asynchronous jobs (V04, `serving/jobs.py`, docs/design/16-serving-backends.md section 4): with a `JobService`
given to `create_app`, `POST /v1/jobs`, `GET /v1/jobs/{id}` and `DELETE /v1/jobs/{id}` are mounted. A job is
accepted after the same checks as `/v1/predict` (media type, body size, strict JSON, shape, `info.max_batch`,
and the SAME `Predictor.validate`), is stored in the job ledger and run by a Temporal workflow that predicts
THROUGH THE ROUTER (`POST /v1/{case}/predict`), so the release, the A/B assignment and the durable prediction
record apply to it exactly as to an online request. This app never predicts for a job and never starts a
model.
Every job route needs `Authorization: Bearer <actor token>`; the actor owns the job.

| step | answer |
|---|---|
| no / unknown actor token | 401 `unauthorized` (+ `WWW-Authenticate: Bearer`) |
| (POST) not warmed up | 503 `not_ready` |
| (POST) media type, body size, JSON, shape, record count | as for `/v1/predict` (415, 413, 400, 422, 413) |
| (POST) the records fail `Predictor.validate` | 422 `invalid_input` with its `errors`, nothing stored |
| (POST) `Idempotency-Key` malformed | 400 `invalid_idempotency_key` |
| (POST) the key was used with another input | 409 `idempotency_key_reused` |
| (POST) more jobs than `max_active_jobs` / `max_active_per_owner` | 429 `too_many_jobs` (+ `Retry-After`) |
| (POST) store or engine unavailable | 503 `job_store_unavailable` / `orchestration_unavailable` |
| (POST) accepted (a replay of a finished job answers 200) | 202 with `Location: /v1/jobs/<id>` |
| (GET, DELETE) unknown id or another owner's job | 404 `job_not_found` |
| (DELETE) a job not ended / a job that succeeded | 200 `cancelled` (final) / 200 `deleted` (result erased) |
| (DELETE) a job that failed or expired | 409 `job_final` |
| (GET) the result file cannot be read now | 503 `result_unavailable` (the job is left alone) |

Job responses do not carry `X-Factory-Candidate`/`X-Factory-Release`: the answering release of a job is
the one in the job's own record (`release_id`, `candidate`), not the process that hosts this endpoint.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import re
import threading
import time
import uuid
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from fastapi.telemetry import TelemetryConfig
from starlette.middleware.trustedhost import TrustedHostMiddleware

from mlops_factory.canonical import digest_json
from mlops_factory.interfaces.predictor import InvalidInput, Predictor, PredictorInfo
from mlops_factory.serving.jobs import JOB_ID, JobRejected, JobService, public_view

log = logging.getLogger("mlops_factory.serving")

DEFAULT_TIMEOUT_S = 10.0
DEFAULT_MAX_CONCURRENCY = 2
DEFAULT_MAX_BODY_BYTES = 1 << 20
DEFAULT_WARMUP_TIMEOUT_S = 300.0
ALLOWED_HOSTS = ("127.0.0.1", "localhost")
MAX_PUBLIC_ERRORS = 50
MAX_ERROR_CHARS = 200
INT_LIMIT = 2**63 - 1
_REQUEST_ID = re.compile(r"[a-z0-9][a-z0-9_.:\-]{0,127}")  # an Identifier (PredictionEvent.request_id)
IDEMPOTENCY_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:\-]{0,127}")
_NO_TELEMETRY: TelemetryConfig = {
    "tracing": False,
    "metrics": False,
    "logs": False,
    "operation_spans": False,
    "auto_configure": False,
}

Status = Literal["warming", "ready", "failed"]


class RecordUnavailable(RuntimeError):
    """The inference record could not be made durable: the prediction must not be returned."""


@dataclass(frozen=True)
class InferenceOutcome:
    """What a recorder sees of one successful inference (no raw request records)."""

    request_id: str
    candidate: str
    model_version: int | None
    # PredictionStore: keyed "hmac-sha256:<key id>:<hex>" (S07, ADR-0047); a non-reserving recorder
    # gets the plain canonical JSON digest and must not store it
    input_digest: str
    n_records: int
    predictions: list[dict[str, Any]]
    latency_ms: float
    reservation: Any = None  # S02: the attempt being completed (from ReservingRecorder.reserve)
    response_body: bytes = b""  # S02: the exact 200 body, stored for replay


class InferenceRecorder(Protocol):
    def record(self, outcome: InferenceOutcome) -> None:
        """Make the record durable before the response, or raise (-> 503, prediction withheld)."""
        ...


@runtime_checkable
class ReservingRecorder(Protocol):
    """S02: a recorder that also reserves the request before inference (`records.PredictionStore`).

    `bind(info)` refuses (ValueError) at app construction a predictor that is not the store's
    release. `reserve` gets the model about to answer (`served`) and returns an object with
    `prediction_id: str` and `replay: bytes | None` (the stored body of a completed key) or raises
    `Rejected` (409) / `RecordUnavailable` (503). `check_outputs` raises ValueError for outputs that
    cannot be recorded (the warm-up output and every prediction are checked). `done` is always
    called after a successful `reserve`."""

    def bind(self, info: PredictorInfo) -> None: ...

    def check_outputs(self, outputs: Sequence[Mapping[str, Any]]) -> None: ...

    def reserve(
        self,
        key: str,
        request_id: str,
        records: Sequence[Mapping[str, Any]],
        *,
        wait_s: float,
        is_open: Callable[[], bool],
        served: PredictorInfo | None,
    ) -> Any: ...

    def record(self, outcome: InferenceOutcome) -> None: ...

    def fail(
        self, res: Any, *, status: Literal["error", "rejected"], error: str, latency_ms: float
    ) -> bool: ...

    def done(self, res: Any) -> None: ...


class ExplanationTicket(Protocol):
    def is_open(self) -> bool:
        """Nobody has answered the request yet (an explanation past this stops at its next call)."""
        ...

    def begin_commit(self) -> bool:
        """True if the result may still be recorded and returned (else the client got 504)."""
        ...


class ExplanationService(Protocol):
    """E04 seam (`serving.explain.OnlineExplainer` / `UnavailableExplainer`).

    `bind(info)` refuses (ValueError) at app construction a predictor that is not the service's
    candidate. `run` is called in the explanation thread with the app's own predictor and the
    checked records and returns `(200 body, extra headers)`, or raises `Rejected`, `InvalidInput`
    (422) or `RecordUnavailable` (503); anything else is answered 500 `explanation_failed`."""

    @property
    def available(self) -> bool: ...

    @property
    def reason(self) -> str: ...

    @property
    def max_records(self) -> int: ...

    @property
    def timeout_s(self) -> float: ...

    @property
    def max_concurrency(self) -> int: ...

    def public_limits(self) -> dict[str, Any]: ...

    def now(self) -> float:
        """The clock of the explanation deadline (monotonic seconds; injectable for tests)."""
        ...

    def bind(self, info: PredictorInfo) -> None: ...

    def run(
        self, predictor: Predictor, records: Sequence[Mapping[str, Any]], *, ticket: ExplanationTicket
    ) -> tuple[bytes, dict[str, str]]: ...


NO_EXPLAINER = "explanations are not configured for this worker"
EXPLAIN_POLL_S = 0.05  # how often a waiting explanation request looks at the deadline


class Rejected(Exception):
    """A request answered with a 4xx/5xx before or instead of a prediction."""

    def __init__(
        self,
        status: int,
        code: str,
        detail: str,
        *,
        errors: list[dict[str, Any]] | None = None,
        retry_after: int | None = None,
    ) -> None:
        super().__init__(detail)
        self.status = status
        self.code = code
        self.detail = detail
        self.errors = errors
        self.retry_after = retry_after

    def response(self, request_id: str | None = None, extra: Mapping[str, str] | None = None) -> Response:
        body: dict[str, Any] = {"error": self.code, "detail": self.detail}
        if self.errors is not None:
            body["errors"] = self.errors
        headers = dict(extra or {})
        if self.retry_after is not None:
            headers["Retry-After"] = str(self.retry_after)
        if request_id is not None:
            headers["X-Request-ID"] = request_id
        return Response(
            render_error(body), status_code=self.status, headers=headers, media_type="application/json"
        )


_FALLBACK_ERROR = b'{"error":"internal_error","detail":"the error could not be rendered"}'


def render_error(body: Mapping[str, Any]) -> bytes:
    """ASCII JSON: lone surrogates and control characters are escaped, so this cannot fail."""
    try:
        return json.dumps(body, ensure_ascii=True, allow_nan=False, separators=(",", ":")).encode("ascii")
    except (TypeError, ValueError):
        return _FALLBACK_ERROR


class _OutputViolation(RuntimeError):
    pass


@dataclass(frozen=True)
class _Answer:
    body: bytes
    headers: Mapping[str, str] | None = None


def _failure_of(exc: BaseException) -> tuple[Literal["error", "rejected"], str]:
    """How an answered failure is recorded on the reservation (status, public error code)."""
    if isinstance(exc, InvalidInput):
        return "rejected", "invalid_input"
    if isinstance(exc, _OutputViolation):
        return "error", "invalid_prediction"
    return "error", "inference_failed"


def _ms(t0: float) -> float:
    return round((time.perf_counter() - t0) * 1000.0, 3)


def check_explainer(explainer: ExplanationService) -> None:
    """The limits an available explanation service declares (ValueError)."""
    if not explainer.available:
        return
    t = explainer.timeout_s
    if isinstance(t, bool) or not isinstance(t, int | float) or not math.isfinite(t) or t <= 0:
        raise ValueError(f"explanation timeout_s must be a positive finite number, got {t!r}")
    for name, count in (
        ("max_records", explainer.max_records),
        ("max_concurrency", explainer.max_concurrency),
    ):
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"explanation {name} must be a positive integer, got {count!r}")


def check_limits(
    *, timeout_s: float, max_concurrency: int, max_body_bytes: int, warmup_timeout_s: float
) -> None:
    for name, value in (("timeout_s", timeout_s), ("warmup_timeout_s", warmup_timeout_s)):
        if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number, got {value!r}")
        if value <= 0:
            raise ValueError(f"{name} must be positive, got {value!r}")
    for name, count in (("max_concurrency", max_concurrency), ("max_body_bytes", max_body_bytes)):
        if isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise ValueError(f"{name} must be a positive integer, got {count!r}")


# ----------------------------------------------------------------------------- strict JSON


def _reject_constant(name: str) -> Any:
    raise Rejected(400, "invalid_json", f"{name} is not a JSON number (non-finite values are rejected)")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise Rejected(400, "invalid_json", "a number overflows the finite float range")
    return value


def _bounded_int(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        raise Rejected(400, "invalid_json", "an integer has too many digits") from None
    if abs(value) > INT_LIMIT:
        raise Rejected(400, "invalid_json", "an integer is outside the 64-bit range")
    return value


def _unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise Rejected(400, "invalid_json", "duplicate key in a JSON object")
        out[key] = value
    return out


def _is_unicode(text: str) -> bool:
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:  # a lone UTF-16 surrogate
        return False
    return True


def _require_unicode(doc: Any) -> None:
    """Every key and string must be valid Unicode (iterative: the depth is not bounded here)."""
    stack = [doc]
    while stack:
        value = stack.pop()
        if isinstance(value, str):
            ok = _is_unicode(value)
        elif isinstance(value, dict):
            ok = all(_is_unicode(k) for k in value)
            stack.extend(value.values())
        elif isinstance(value, list):
            ok = True
            stack.extend(value)
        else:
            ok = True
        if not ok:
            raise Rejected(
                400, "invalid_json", "a key or string contains a lone surrogate (not valid Unicode)"
            )


def parse_json_body(raw: bytes) -> Any:
    """Strict JSON: UTF-8, valid Unicode strings and keys, no NaN/Infinity, finite floats,
    int64 integers, unique keys."""
    try:
        text = raw.decode("utf-8")  # strict: encoded surrogates are rejected here
    except UnicodeDecodeError:
        raise Rejected(400, "invalid_json", "body is not UTF-8") from None
    try:
        doc = json.loads(
            text,
            parse_constant=_reject_constant,
            parse_float=_finite_float,
            parse_int=_bounded_int,
            object_pairs_hook=_unique_keys,
        )
    except Rejected:
        raise
    except (ValueError, RecursionError):  # JSONDecodeError is a ValueError
        raise Rejected(400, "invalid_json", "body is not valid JSON") from None
    if "\\u" in text:  # after a strict UTF-8 decode, a lone surrogate can only come from an escape
        _require_unicode(doc)
    return doc


def records_of(doc: Any, max_batch: int) -> list[dict[str, Any]]:
    """`{"records": [<object>, ...]}` with 1..max_batch records, or Rejected."""

    def shape(field: str, error: str, index: int = -1) -> Rejected:
        return Rejected(
            422,
            "invalid_input",
            'body does not have the form {"records": [...]}',
            errors=[{"index": index, "field": field, "error": error}],
        )

    if not isinstance(doc, dict):
        raise shape("*", "body must be a JSON object")
    extra = sorted(k for k in doc if k != "records")
    if extra:
        raise shape(",".join(extra)[:MAX_ERROR_CHARS], "unexpected top-level field")
    records = doc.get("records")
    if not isinstance(records, list):
        raise shape("records", "must be a list of objects")
    if not records:
        raise shape("records", "must contain at least one record")
    if len(records) > max_batch:
        raise Rejected(
            413, "too_many_records", f"{len(records)} records exceed the batch limit of {max_batch}"
        )
    bad = [i for i, r in enumerate(records) if not isinstance(r, dict)]
    if bad:
        raise Rejected(
            422,
            "invalid_input",
            "every record must be a JSON object",
            errors=[{"index": i, "field": "*", "error": "record must be a JSON object"} for i in bad][
                :MAX_PUBLIC_ERRORS
            ],
        )
    return records


def _bounded_text(value: object, default: str) -> str:
    try:
        text = value if isinstance(value, str) else str(value)
    except Exception:  # noqa: BLE001 - an unprintable predictor value becomes the default
        return default
    return text[:MAX_ERROR_CHARS]


def public_errors(errors: object) -> list[dict[str, Any]]:
    """InvalidInput.errors reduced to {index, field, error} strings of bounded size (never raises).
    The predictor's text is untrusted: it goes to the requesting client only, never to the log."""
    out: list[dict[str, Any]] = []
    items = errors if isinstance(errors, list) else []
    for e in items[:MAX_PUBLIC_ERRORS]:
        if not isinstance(e, Mapping):
            continue
        index = e.get("index")
        out.append(
            {
                "index": index if isinstance(index, int) and not isinstance(index, bool) else -1,
                "field": _bounded_text(e.get("field", "*"), "*"),
                "error": _bounded_text(e.get("error", "invalid"), "invalid"),
            }
        )
    return out or [{"index": -1, "field": "*", "error": "invalid input"}]


def _json_scalar(value: Any) -> Any:
    item = getattr(value, "item", None)
    if callable(item) and getattr(value, "shape", None) == ():  # numpy scalar or 0-d array
        return item()
    raise TypeError(f"{type(value).__name__} is not JSON serializable")


def encode_json(value: Any) -> bytes:
    return json.dumps(
        value, allow_nan=False, ensure_ascii=False, separators=(",", ":"), default=_json_scalar
    ).encode("utf-8")


def _checked_output(predictions: object, n: int) -> list[dict[str, Any]]:
    if not isinstance(predictions, list | tuple):
        raise _OutputViolation(f"predict returned {type(predictions).__name__}, not a list")
    if len(predictions) != n:
        raise _OutputViolation(f"predict returned {len(predictions)} outputs for {n} records")
    out = []
    for p in predictions:
        if not isinstance(p, Mapping):
            raise _OutputViolation(f"an output is a {type(p).__name__}, not an object")
        out.append(dict(p))
    return out


# ----------------------------------------------------------------------------- threads and slots


class _Slots:
    """At most `limit` inferences in flight; a slot is freed when its thread has finished."""

    def __init__(self, limit: int) -> None:
        self.limit = limit
        self._used = 0
        self._lock = threading.Lock()

    def try_acquire(self) -> bool:
        with self._lock:
            if self._used >= self.limit:
                return False
            self._used += 1
            return True

    def release(self) -> None:
        with self._lock:
            if self._used <= 0:
                raise RuntimeError("inference slot released twice")
            self._used -= 1

    @property
    def in_use(self) -> int:
        with self._lock:
            return self._used


class _Ticket:
    """Per request: either the inference thread starts recording, or the request times out."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: Literal["running", "committing", "timed_out"] = "running"
        self.timed_out_at: float | None = None

    def is_open(self) -> bool:
        """Nobody has answered the request yet."""
        with self._lock:
            return self._state == "running"

    def answered_ms(self, t0: float) -> float:
        """Milliseconds from `t0` until the 504 (or until now)."""
        end = self.timed_out_at if self.timed_out_at is not None else time.perf_counter()
        return round(max(0.0, end - t0) * 1000.0, 3)

    def begin_commit(self) -> bool:
        """Inference thread: True if the result may still be recorded and returned."""
        with self._lock:
            if self._state != "running":
                return False
            self._state = "committing"
            return True

    def time_out(self) -> bool:
        """Request: True if the request is answered 504 (nothing will ever be recorded for it)."""
        with self._lock:
            if self._state != "running":
                return False
            self._state = "timed_out"
            self.timed_out_at = time.perf_counter()
            return True


class _TimedOut(Exception):
    pass


def _spawn(
    loop: asyncio.AbstractEventLoop,
    fn: Callable[[], Any],
    *,
    done: Callable[[], None] | None = None,
) -> asyncio.Future[Any]:
    """Run `fn` in a new daemon thread; the future resolves on `loop`. `done` runs in the thread
    after `fn` returned or raised (before the result is delivered), exactly once."""
    fut: asyncio.Future[Any] = loop.create_future()

    def deliver(ok: bool, value: Any) -> None:
        if fut.done():  # cancelled by a timeout: nobody waits for this result any more
            return
        if ok:
            fut.set_result(value)
        else:
            fut.set_exception(value)

    def run() -> None:
        ok, value = False, None
        try:
            value = fn()
            ok = True
        except BaseException as exc:  # noqa: BLE001 - handed to the awaiting request
            value = exc
        finally:
            if done is not None:
                done()
        with contextlib.suppress(RuntimeError):  # the loop has closed (server stopped)
            loop.call_soon_threadsafe(deliver, ok, value)

    threading.Thread(target=run, name="inference", daemon=True).start()
    return fut


def _capturing_warmup(predictor: Predictor) -> list[Any]:
    """Run `predictor.warmup()` and return what its own `self.predict(...)` calls returned.

    `warmup()` returns nothing (fixed interface), so `predict` is wrapped on the instance for the
    duration of the warm-up only (no request runs before ready). A predictor whose instance
    cannot take the attribute, or whose warm-up does not call `predict`, yields []."""
    captured: list[Any] = []
    original = predictor.predict
    had_own = "predict" in getattr(predictor, "__dict__", {})

    def capturing(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        out = original(records)
        captured.append(out)
        return out

    try:
        setattr(predictor, "predict", capturing)  # noqa: B010 - an instance attribute, on purpose
        installed = True
    except (AttributeError, TypeError):
        installed = False
    try:
        predictor.warmup()
    finally:
        if installed:
            if had_own:
                setattr(predictor, "predict", original)  # noqa: B010
            else:
                delattr(predictor, "predict")
    return captured


# ----------------------------------------------------------------------------- runtime


class ServingRuntime:
    """State shared by the routes of one app (`app.state.serving`)."""

    def __init__(
        self,
        predictor: Predictor,
        *,
        timeout_s: float,
        max_concurrency: int,
        max_body_bytes: int,
        warmup_timeout_s: float,
        on_fatal: Callable[[str], None] | None,
        recorder: InferenceRecorder | None,
        explainer: ExplanationService | None = None,
    ) -> None:
        self.predictor = predictor
        self.info = predictor.info
        self.timeout_s = float(timeout_s)
        self.max_body_bytes = max_body_bytes
        self.warmup_timeout_s = float(warmup_timeout_s)
        self.slots = _Slots(max_concurrency)
        self.on_fatal = on_fatal
        self.recorder = recorder
        self.ledger: ReservingRecorder | None = recorder if isinstance(recorder, ReservingRecorder) else None
        self.explainer = explainer if explainer is not None and explainer.available else None
        self.explain_unavailable = explainer.reason if explainer is not None else NO_EXPLAINER
        # E04: a lane of its own; an explanation never holds a prediction slot
        self.explain_slots = _Slots(self.explainer.max_concurrency if self.explainer is not None else 1)
        self.status: Status = "warming"
        self.failure: str | None = None
        self.warmup_s: float | None = None
        self.task: asyncio.Task[None] | None = None

    def explain_body(self) -> dict[str, Any]:
        if self.explainer is None:
            return {"available": False, "reason": self.explain_unavailable}
        return {**self.explainer.public_limits(), "in_flight": self.explain_slots.in_use}

    def ready_body(self) -> dict[str, Any]:
        i = self.info
        return {
            "status": "ready",
            "candidate": i.candidate,
            "model_version": i.model_version,
            "case": i.case,
            "model_id": i.model_id,
            "input_schema": i.input_schema,
            "output_schema": i.output_schema,
            "preprocess_version": i.preprocess_version,
            "max_batch": i.max_batch,
            "max_concurrency": self.slots.limit,
            "in_flight": self.slots.in_use,
            "timeout_s": self.timeout_s,
            "max_body_bytes": self.max_body_bytes,
            "warmup_s": self.warmup_s,
            "explain": self.explain_body(),
        }

    def _fail(self, reason: str) -> None:
        self.status = "failed"
        self.failure = reason
        log.error("%s; candidate %s is not served", reason, self.info.candidate)
        if self.on_fatal is not None:
            self.on_fatal(reason)

    def _warm_and_probe(self) -> None:
        """Warm up; with a reserving recorder, check that the warm-up output could be recorded
        (an output field that is not an Identifier keeps the worker unready instead of answering
        every request with an error)."""
        outputs = _capturing_warmup(self.predictor)
        if self.ledger is None:
            return
        if not outputs:
            log.warning("the warm-up did not call predict; outputs are checked per request only")
        for out in outputs:
            try:
                self.ledger.check_outputs(_checked_output(out, len(out) if isinstance(out, list) else -1))
            except (ValueError, _OutputViolation) as exc:
                raise _OutputViolation(
                    f"the warm-up output cannot be recorded ({type(exc).__name__})"
                ) from exc

    async def warm(self) -> None:
        t0 = time.monotonic()
        try:
            fut = _spawn(asyncio.get_running_loop(), self._warm_and_probe)
            await asyncio.wait_for(fut, self.warmup_timeout_s)
        except TimeoutError:
            self._fail(f"warm-up did not finish within {self.warmup_timeout_s:g} s")
            return
        except _OutputViolation as exc:  # our text: no request content exists during warm-up
            self._fail(str(exc))
            return
        except Exception as exc:  # noqa: BLE001 - any warm-up failure keeps the worker unready
            self._fail(f"warm-up failed ({type(exc).__name__})")
            return
        self.warmup_s = round(time.monotonic() - t0, 3)
        self.status = "ready"
        log.info(
            "ready: candidate=%s model_version=%s warmup_s=%.3f",
            self.info.candidate,
            self.info.model_version,
            self.warmup_s,
        )

    def infer(
        self,
        request_id: str,
        key: str,
        records: list[dict[str, Any]],
        ticket: _Ticket,
        claim: Any = None,
    ) -> _Answer:
        """Runs in the inference thread. With a reserving recorder: reserve (or replay, or refuse),
        predict, record; failures and timeouts are recorded on the reservation. `claim` (S09) is the
        router's assignment, passed to `reserve` only when there is one."""
        t0 = time.perf_counter()
        info = self.predictor.info  # the model answering this request; the body names it
        ledger = self.ledger
        if ledger is None:
            if claim is not None:
                raise RecordUnavailable("this worker cannot record an experiment assignment")
            return _Answer(self._predict(request_id, records, ticket, t0, None, info)[0])
        extra: dict[str, Any] = {} if claim is None else {"assignment": claim}
        res = ledger.reserve(
            key, request_id, records, wait_s=self.timeout_s / 2, is_open=ticket.is_open, served=info, **extra
        )
        try:
            if res.replay is not None:
                return _Answer(
                    res.replay, {"X-Prediction-ID": res.prediction_id, "Idempotent-Replayed": "true"}
                )
            try:
                body, committed = self._predict(request_id, records, ticket, t0, res, info)
            except RecordUnavailable:
                raise  # the store cannot write: nothing more is attempted, the reservation is resumable
            except Exception as exc:
                # the ticket decides what the client sees: this failure, or the 504 already sent
                if ticket.begin_commit():
                    status, error = _failure_of(exc)
                    ledger.fail(res, status=status, error=error, latency_ms=_ms(t0))
                else:
                    ledger.fail(res, status="error", error="timeout", latency_ms=ticket.answered_ms(t0))
                raise
            if not committed:  # answered 504 meanwhile: the timeout is recorded, the prediction discarded
                ledger.fail(res, status="error", error="timeout", latency_ms=ticket.answered_ms(t0))
            return _Answer(body, {"X-Prediction-ID": res.prediction_id})
        finally:
            ledger.done(res)

    def _predict(
        self,
        request_id: str,
        records: list[dict[str, Any]],
        ticket: _Ticket,
        t0: float,
        res: Any,
        info: PredictorInfo,
    ) -> tuple[bytes, bool]:
        """Predict, check, encode, then (seam) record - unless the request has already been
        answered 504 (then `(body, False)`: the body is discarded, never recorded as a success)."""
        input_digest = ""
        if self.recorder is not None:
            input_digest = res.input_digest if res is not None else digest_json(records)
        out = _checked_output(self.predictor.predict(records), len(records))
        if self.ledger is not None:
            try:
                self.ledger.check_outputs(out)
            except ValueError as exc:  # e.g. an output field "Score": not recordable, not returned
                raise _OutputViolation(f"outputs cannot be recorded ({type(exc).__name__})") from exc
        try:
            body = encode_json(
                {"candidate": info.candidate, "model_version": info.model_version, "predictions": out}
            )
        except (TypeError, ValueError) as exc:
            raise _OutputViolation(f"outputs are not finite JSON ({type(exc).__name__})") from exc
        if not ticket.begin_commit():
            return body, False  # the client got 504: never record a success it did not receive
        if self.recorder is not None:
            outcome = InferenceOutcome(
                request_id=request_id,
                candidate=info.candidate,
                model_version=info.model_version,
                input_digest=input_digest,
                n_records=len(records),
                predictions=out,
                latency_ms=_ms(t0),
                reservation=res,
                response_body=body,
            )
            try:
                self.recorder.record(outcome)
            except RecordUnavailable:
                raise
            except Exception as exc:  # any recorder failure withholds the prediction
                raise RecordUnavailable(type(exc).__name__) from exc
        return body, True


def _request_id(request: Request) -> str:
    rid = request.headers.get("x-request-id")
    if rid and _REQUEST_ID.fullmatch(rid):
        return rid
    return uuid.uuid4().hex


def _idempotency_key(request: Request) -> str:
    """The client's `Idempotency-Key` (a bare or RFC 8941 quoted token), or a generated one."""
    values = request.headers.getlist("idempotency-key")
    if not values:
        return "ik-" + uuid.uuid4().hex
    key = values[0].strip()
    if len(key) >= 2 and key[0] == key[-1] == '"':
        key = key[1:-1]
    if len(values) > 1 or not IDEMPOTENCY_KEY.fullmatch(key):
        raise Rejected(
            400,
            "invalid_idempotency_key",
            "Idempotency-Key must be one token of 1-128 characters [A-Za-z0-9._:-]",
        )
    return key


def _claim(request: Request) -> Any:
    """S09: the router's assignment claim of the request (None without one); Rejected 400 if malformed."""
    from mlops_factory.abtest.online import CLAIM_HEADERS, Claim

    if not any(h in request.headers for h in CLAIM_HEADERS):
        return None
    if any(len(request.headers.getlist(h)) > 1 for h in CLAIM_HEADERS):
        raise Rejected(400, "invalid_assignment", "an assignment header is repeated")
    try:
        return Claim.from_headers(request.headers.get)
    except ValueError as exc:
        raise Rejected(400, "invalid_assignment", str(exc)) from None


class _IdentityHeaders:
    """Pure ASGI middleware: every HTTP response names the served candidate (and release), also the
    ones answered before a route runs (Host check, unknown path)."""

    def __init__(
        self, app: Any, headers: Sequence[tuple[str, str]], skip_prefixes: Sequence[str] = ()
    ) -> None:
        self.app = app
        self.raw = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in headers]
        self.skip = tuple(skip_prefixes)

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http" or str(scope.get("path", "")).startswith(self.skip):
            await self.app(scope, receive, send)
            return

        async def send_with(message: Any) -> None:
            if message.get("type") == "http.response.start":
                message = {**message, "headers": [*message.get("headers", []), *self.raw]}
            await send(message)

        await self.app(scope, receive, send_with)


def _identity(predictor: Predictor, ledger: Any) -> list[tuple[str, str]]:
    out = [("X-Factory-Candidate", str(predictor.info.candidate))]
    release = getattr(getattr(ledger, "release", None), "release_id", None)
    if isinstance(release, str) and IDEMPOTENCY_KEY.fullmatch(release):
        out.append(("X-Factory-Release", release))
    return out


def _require_json(content_type: str | None) -> None:
    media = (content_type or "").split(";", 1)[0].strip().lower()
    if media != "application/json":
        raise Rejected(415, "unsupported_media_type", "Content-Type must be application/json")


async def _read_body(request: Request, limit: int) -> bytes:
    declared = request.headers.get("content-length")
    if declared is not None:
        if not declared.strip().isdigit():
            raise Rejected(400, "invalid_request", "invalid Content-Length")
        if int(declared) > limit:
            raise Rejected(413, "payload_too_large", f"body exceeds {limit} bytes")
    buf = bytearray()
    async for chunk in request.stream():
        buf.extend(chunk)
        if len(buf) > limit:
            raise Rejected(413, "payload_too_large", f"body exceeds {limit} bytes")
    return bytes(buf)


# ----------------------------------------------------------------------------- jobs (V04)

JOBS_PREFIX = "/v1/jobs"
JOB_VALIDATE_LANES = 2  # records validated at once for job submissions (cheap; never the prediction slots)


async def _sweep_jobs(jobs: JobService) -> None:
    """Every `sweep_interval_s`: expire due jobs, remove result/input files no longer needed, prune old rows.
    Never ends on an error (it is logged by class name and tried again)."""
    while True:
        await asyncio.sleep(jobs.sweep_interval_s)
        try:
            await jobs.sweep()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - the class name only
            log.warning("job sweep failed (%s)", type(exc).__name__)


async def _recover_jobs(jobs: JobService) -> None:
    """At start: every job that is not final gets its workflow, keeps it, or is failed explicitly. Never
    raises (the engine may be down: the job API answers 503 per request, and recovery can be repeated)."""
    try:
        counts = await jobs.recover()
    except asyncio.CancelledError:
        raise
    except Exception as exc:  # noqa: BLE001 - the class name only
        log.warning("job recovery did not complete (%s)", type(exc).__name__)
        return
    if any(counts.values()):
        log.info("job recovery: %s", counts)


def _job_rejection(exc: JobRejected) -> Rejected:
    return Rejected(exc.status, exc.code, exc.detail, retry_after=exc.retry_after)


def _client_key(request: Request) -> str | None:
    """The client's `Idempotency-Key` of a job (a bare or quoted token), or None: no key, no deduplication."""
    values = request.headers.getlist("idempotency-key")
    if not values:
        return None
    key = values[0].strip()
    if len(key) >= 2 and key[0] == key[-1] == '"':
        key = key[1:-1]
    if len(values) > 1 or not IDEMPOTENCY_KEY.fullmatch(key):
        raise Rejected(
            400,
            "invalid_idempotency_key",
            "Idempotency-Key must be one token of 1-128 characters [A-Za-z0-9._:-]",
        )
    return key


def _mount_jobs(app: FastAPI, rt: ServingRuntime, jobs: JobService) -> None:
    """`POST /v1/jobs`, `GET /v1/jobs/{id}`, `DELETE /v1/jobs/{id}` (see the module docstring)."""
    lanes = _Slots(JOB_VALIDATE_LANES)

    def owner_of(request: Request) -> str:
        actor = jobs.authenticate(request.headers.get("authorization"))
        if actor is None:
            raise Rejected(401, "unauthorized", "a valid actor token is required (Authorization: Bearer ...)")
        return actor

    def reply(result: Rejected | Response, rid: str, extra: Mapping[str, str] | None = None) -> Response:
        if isinstance(result, Rejected):
            more = dict(extra or {})
            if result.status == 401:
                more["WWW-Authenticate"] = "Bearer"
            return result.response(rid, more)
        return result

    def job_response(
        status: int, record: Any, result: bytes | None, rid: str, extra: Mapping[str, str] | None = None
    ) -> Response:
        headers = {**(extra or {}), "X-Request-ID": rid, "Cache-Control": "no-store"}
        body = encode_json(public_view(record, result=result))
        return Response(body, status_code=status, media_type="application/json", headers=headers)

    async def submit(request: Request, rid: str) -> Response | Rejected:
        try:
            owner = owner_of(request)
            if rt.status != "ready":
                raise Rejected(503, "not_ready", f"the model is {rt.status}", retry_after=1)
            _require_json(request.headers.get("content-type"))
            limit = min(rt.max_body_bytes, jobs.limits.max_input_bytes)
            raw = await _read_body(request, limit)
            records = records_of(parse_json_body(raw), min(rt.info.max_batch, jobs.limits.max_records))
            client_key = _client_key(request)
        except Rejected as r:
            return r
        if not lanes.try_acquire():
            return Rejected(503, "overloaded", "jobs are being validated; retry later", retry_after=1)
        try:
            await asyncio.to_thread(rt.predictor.validate, records)  # the SAME validation as online
        except InvalidInput as exc:
            return Rejected(
                422,
                "invalid_input",
                "records do not match the input schema",
                errors=public_errors(exc.errors),
            )
        except Exception as exc:  # noqa: BLE001 - the class name only: a predictor's text may quote values
            log.error("job validation failed (request %s): %s", rid, type(exc).__name__)
            return Rejected(500, "validation_failed", "the records could not be validated")
        finally:
            lanes.release()
        try:
            done = await jobs.submit(owner=owner, case=rt.info.case, records=records, client_key=client_key)
        except JobRejected as exc:
            return _job_rejection(exc)
        record = done.record
        extra = {"Location": f"{JOBS_PREFIX}/{record.job_id}"}
        if client_key is not None:
            extra["Idempotency-Key"] = client_key
        if done.replayed:
            extra["Idempotent-Replayed"] = "true"
        if record.final:
            return job_response(200, record, None, rid, extra)
        return job_response(202, record, None, rid, extra)

    async def read(request: Request, rid: str, job_id: str, *, cancel: bool) -> Response | Rejected:
        try:
            owner = owner_of(request)
            if not JOB_ID.fullmatch(job_id):
                raise Rejected(404, "job_not_found", "no such job")
            if cancel:
                try:
                    record = await jobs.cancel(owner, job_id)
                except JobRejected as exc:
                    return _job_rejection(exc)
                return job_response(200, record, None, rid)
            try:
                record, result = await jobs.get(owner, job_id)
            except JobRejected as exc:
                return _job_rejection(exc)
            return job_response(200, record, result, rid)
        except Rejected as r:
            return r

    async def guarded(handler: Callable[[], Any], request: Request, rid: str, what: str) -> Response:
        try:
            result = await handler()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - no traceback (it could carry request text) is logged
            log.error("internal error in %s (request %s): %s", what, rid, type(exc).__name__)
            result = Rejected(500, "internal_error", "internal error")
        return reply(result, rid)

    @app.post(JOBS_PREFIX)
    async def post_job(request: Request) -> Response:
        rid = _request_id(request)
        return await guarded(lambda: submit(request, rid), request, rid, "POST /v1/jobs")

    @app.get(JOBS_PREFIX + "/{job_id}")
    async def get_job(request: Request, job_id: str) -> Response:
        rid = _request_id(request)
        return await guarded(lambda: read(request, rid, job_id, cancel=False), request, rid, "GET /v1/jobs")

    @app.delete(JOBS_PREFIX + "/{job_id}")
    async def delete_job(request: Request, job_id: str) -> Response:
        rid = _request_id(request)
        return await guarded(lambda: read(request, rid, job_id, cancel=True), request, rid, "DELETE /v1/jobs")


def create_app(
    predictor: Predictor,
    *,
    timeout_s: float = DEFAULT_TIMEOUT_S,
    max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    warm_up: bool = True,
    warmup_timeout_s: float = DEFAULT_WARMUP_TIMEOUT_S,
    on_fatal: Callable[[str], None] | None = None,
    recorder: InferenceRecorder | None = None,
    explainer: ExplanationService | None = None,
    jobs: JobService | None = None,
) -> FastAPI:
    """The serving app. `warm_up=False` declares the predictor already warmed (ready at startup);
    `on_fatal(reason)` is called when warm-up fails so the worker can stop with a nonzero exit.
    `explainer` (E04) serves `POST /v1/explain`; without one the route answers 501.
    `jobs` (V04) mounts `/v1/jobs`; without a service those paths do not exist (404)."""
    check_limits(
        timeout_s=timeout_s,
        max_concurrency=max_concurrency,
        max_body_bytes=max_body_bytes,
        warmup_timeout_s=warmup_timeout_s,
    )
    if explainer is not None:
        check_explainer(explainer)
    rt = ServingRuntime(
        predictor,
        timeout_s=timeout_s,
        max_concurrency=max_concurrency,
        max_body_bytes=max_body_bytes,
        warmup_timeout_s=warmup_timeout_s,
        on_fatal=on_fatal,
        recorder=recorder,
        explainer=explainer,
    )
    if rt.ledger is not None:
        rt.ledger.bind(predictor.info)  # ValueError: these predictions would be misattributed
    if rt.explainer is not None:
        rt.explainer.bind(predictor.info)  # ValueError: it would explain another candidate

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
        if warm_up:
            rt.task = asyncio.create_task(rt.warm())
        else:
            rt.status = "ready"
        recover: asyncio.Task[None] | None = None
        sweeper: asyncio.Task[None] | None = None
        if jobs is not None:
            recover = asyncio.create_task(_recover_jobs(jobs))
            sweeper = asyncio.create_task(_sweep_jobs(jobs))
        try:
            yield
        finally:
            if rt.task is not None and not rt.task.done():
                rt.task.cancel()
            for task in (recover, sweeper):
                if task is not None and not task.done():
                    task.cancel()

    app = FastAPI(
        title="mlops-factory serving",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
        telemetry=_NO_TELEMETRY,
    )
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(ALLOWED_HOSTS))
    app.add_middleware(  # outermost (S09)
        _IdentityHeaders, headers=_identity(predictor, rt.ledger), skip_prefixes=(JOBS_PREFIX,)
    )
    app.state.serving = rt

    @app.get("/livez")
    async def livez() -> JSONResponse:
        return JSONResponse({"status": "alive"})

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        if rt.status == "ready":
            return JSONResponse(rt.ready_body())
        body: dict[str, Any] = {"status": rt.status}
        if rt.failure is not None:
            body["detail"] = rt.failure
        return JSONResponse(body, status_code=503)

    async def await_outcome(fut: asyncio.Future[Any], ticket: _Ticket) -> Any:
        try:
            try:
                return await asyncio.wait_for(asyncio.shield(fut), rt.timeout_s)
            except TimeoutError:
                if ticket.time_out():
                    raise _TimedOut from None
                return await fut  # finished in time and being recorded: the client gets that outcome
        finally:
            if not fut.done():  # timed out or the request was cancelled: the result is discarded
                fut.cancel()

    async def handle(request: Request, rid: str, headers: dict[str, str]) -> _Answer | Rejected:
        """The prediction answer, or the rejection to answer. Nothing here builds a response;
        `headers` collects the headers of either."""
        try:
            if rt.status != "ready":
                raise Rejected(503, "not_ready", f"the model is {rt.status}", retry_after=1)
            _require_json(request.headers.get("content-type"))
            raw = await _read_body(request, rt.max_body_bytes)
            records = records_of(parse_json_body(raw), rt.info.max_batch)
            key = _idempotency_key(request) if rt.ledger is not None else ""
            claim = _claim(request)
        except Rejected as r:
            return r
        if key:
            headers["Idempotency-Key"] = key
        if not rt.slots.try_acquire():
            busy = f"{rt.slots.limit} inference(s) already running; retry later"
            return Rejected(503, "overloaded", busy, retry_after=1)
        ticket = _Ticket()
        try:
            fut = _spawn(
                asyncio.get_running_loop(),
                lambda: rt.infer(rid, key, records, ticket, claim),
                done=rt.slots.release,
            )
        except RuntimeError:  # the thread could not be started
            rt.slots.release()
            return Rejected(503, "overloaded", "no inference thread available", retry_after=1)
        try:
            answer: _Answer = await await_outcome(fut, ticket)
        except Rejected as r:  # S02: refused by the reservation (409, invalid key)
            return r
        except _TimedOut:
            return Rejected(504, "timeout", f"inference did not finish within {rt.timeout_s:g} s")
        except InvalidInput as exc:
            errors = public_errors(exc.errors)
            return Rejected(422, "invalid_input", "records do not match the input schema", errors=errors)
        except RecordUnavailable:
            log.error("inference record unavailable; prediction withheld (request %s)", rid)
            withheld = "the inference record could not be stored; no prediction returned"
            return Rejected(503, "record_unavailable", withheld)
        except _OutputViolation as exc:
            log.error("predictor output rejected (request %s): %s", rid, exc)  # our text: types, counts
            return Rejected(500, "invalid_prediction", "the predictor returned an invalid output")
        except Exception as exc:  # noqa: BLE001 - the class name is logged, never the input
            log.error("inference failed (request %s): %s", rid, type(exc).__name__)
            return Rejected(500, "inference_failed", "the predictor failed on this request")
        return answer

    @app.post("/v1/predict")
    async def predict(request: Request) -> Response:
        rid = _request_id(request)
        headers: dict[str, str] = {}
        try:
            result = await handle(request, rid, headers)
        except Exception as exc:  # noqa: BLE001 - no traceback (it could carry request text) is logged
            log.error("internal error in /v1/predict (request %s): %s", rid, type(exc).__name__)
            result = Rejected(500, "internal_error", "internal error")
        if isinstance(result, Rejected):
            return result.response(rid, headers)
        headers.update(result.headers or {})
        headers["X-Request-ID"] = rid
        return Response(result.body, media_type="application/json", headers=headers)

    async def await_explanation(fut: asyncio.Future[Any], ticket: _Ticket, ex: ExplanationService) -> Any:
        """Like `await_outcome`, with the deadline on the service's clock (`ex.now()`, monotonic seconds;
        the same clock the explanation thread checks before each predictor call), polled at least
        every EXPLAIN_POLL_S."""
        deadline = ex.now() + ex.timeout_s
        try:
            while True:
                remaining = deadline - ex.now()
                if remaining <= 0:
                    if ticket.time_out():
                        raise _TimedOut
                    return await fut  # finished in time and being recorded: the client gets that outcome
                try:
                    return await asyncio.wait_for(asyncio.shield(fut), min(remaining, EXPLAIN_POLL_S))
                except TimeoutError:
                    continue
        finally:
            if not fut.done():
                # timed out, or the request was cancelled (client gone, server stopping): nobody will
                # receive this explanation, so it stops at its next predictor call and is not recorded
                # (unless it already began recording, which the ticket decides)
                ticket.time_out()
                fut.cancel()

    async def handle_explain(request: Request, rid: str) -> _Answer | Rejected:
        """E04: the explanation answer, or the rejection to answer (the checks of `handle` up to the
        batch limit, then the explanation limits; see the module docstring)."""
        ex = rt.explainer
        try:
            if rt.status != "ready":
                raise Rejected(503, "not_ready", f"the model is {rt.status}", retry_after=1)
            if ex is None:
                raise Rejected(501, "explanation_unavailable", rt.explain_unavailable)
            _require_json(request.headers.get("content-type"))
            raw = await _read_body(request, rt.max_body_bytes)
            records = records_of(parse_json_body(raw), rt.info.max_batch)
            if len(records) > ex.max_records:
                raise Rejected(
                    413,
                    "too_many_records",
                    f"{len(records)} records exceed the explanation limit of {ex.max_records}; "
                    "refused (nothing is truncated)",
                )
        except Rejected as r:
            return r
        if not rt.explain_slots.try_acquire():
            busy = (
                f"{rt.explain_slots.limit} explanation(s) already running; retry later "
                "(explanations are never queued and never use prediction slots)"
            )
            return Rejected(503, "overloaded", busy, retry_after=1)
        ticket = _Ticket()
        try:
            fut = _spawn(
                asyncio.get_running_loop(),
                lambda: ex.run(rt.predictor, records, ticket=ticket),
                done=rt.explain_slots.release,
            )
        except RuntimeError:  # the thread could not be started
            rt.explain_slots.release()
            return Rejected(503, "overloaded", "no explanation thread available", retry_after=1)
        try:
            body, extra = await await_explanation(fut, ticket, ex)
        except Rejected as r:  # refused in the explanation thread (budget, builder, deadline, 501)
            return r
        except _TimedOut:
            return Rejected(
                504,
                "timeout",
                f"the explanation did not finish within {ex.timeout_s:g} s; refused "
                "(nothing is truncated or recorded)",
            )
        except InvalidInput as exc:
            errors = public_errors(exc.errors)
            return Rejected(422, "invalid_input", "records do not match the input schema", errors=errors)
        except RecordUnavailable:
            log.error("explanation record unavailable; explanation withheld (request %s)", rid)
            withheld = "the explanation record could not be stored; no explanation returned"
            return Rejected(503, "record_unavailable", withheld)
        except Exception as exc:  # noqa: BLE001 - the class name is logged, never the input
            log.error("explanation failed (request %s): %s", rid, type(exc).__name__)
            return Rejected(
                500, "explanation_failed", "the explanation could not be computed for this request"
            )
        return _Answer(body, extra)

    @app.post("/v1/explain")
    async def explain(request: Request) -> Response:
        rid = _request_id(request)
        try:
            result = await handle_explain(request, rid)
        except Exception as exc:  # noqa: BLE001 - no traceback (it could carry request text) is logged
            log.error("internal error in /v1/explain (request %s): %s", rid, type(exc).__name__)
            result = Rejected(500, "internal_error", "internal error")
        if isinstance(result, Rejected):
            return result.response(rid)
        headers = {**(result.headers or {}), "X-Request-ID": rid}
        return Response(result.body, media_type="application/json", headers=headers)

    if jobs is not None:
        _mount_jobs(app, rt, jobs)

    return app
