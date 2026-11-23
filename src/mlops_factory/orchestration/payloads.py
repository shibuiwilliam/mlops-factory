"""Payload contract for workflow and activity I/O (J02, ADR-0068 decision 7).

Temporal stores every input, output, heartbeat detail and failure in the event history. Nothing that
could be a raw SMS, an image, a customer history, an evaluation label or a secret may get there. Three
layers:

1. Types. Payloads are `PayloadModel`s (pydantic, `extra=forbid`, `strict`, inputs hidden in errors)
   whose fields are refs, digests, ints, strictly patterned short identifiers (at most 64 characters, at
   most three word-like tokens), closed-vocabulary codes (`Literal`) and a 40-character `note` code.
2. A guard (`ensure_payload_safe` / `ensure_value_safe`) on any JSON-like value: a size cap (64 KiB,
   far under Temporal's limits measured in docs/dev/report/m7-spike.md); only JSON-native exact types
   (a numpy scalar, an enum or a `str` subclass is refused); field names normalised (case, `_`, `-`
   removed) and matched by substring against the forbidden vocabulary; strings of at most three words
   and at most three word-like tokens unless they belong to the closed code vocabulary; lists of only
   ints, digests, known codes or scopes; control characters, paths outside the project, secret-looking
   and blob-like strings refused.
3. A Temporal `PayloadConverter` that applies the guard on encode AND decode, and a `FailureConverter`
   that keeps only a closed reason code and a 40-character code note (no stack trace, no foreign
   exception text, no foreign exception class names).

A refusal is a `PayloadRefused` whose message names a reason code and a sanitised location, never the
value. It is raised outside any `except` block, so no exception context carries the value either.

Limitations (stated, not hidden): a dict VALUE that is a single lowercase alphanumeric token of at most
23 characters cannot be told from an identifier; typed models fix which fields exist, so only Factory
code decides what goes into them. The guard is defence in depth, not a data-loss-prevention system.
"""

from __future__ import annotations

import builtins
import json
import math
import re
from collections.abc import Mapping, Sequence
from itertools import zip_longest
from typing import Annotated, Any, Literal, TypeVar, get_args

import temporalio.api.common.v1
import temporalio.api.failure.v1
import temporalio.common
import temporalio.exceptions
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    ValidationError,
)
from temporalio.converter import (
    DataConverter,
    DefaultFailureConverter,
    PayloadConverter,
)
from temporalio.exceptions import ApplicationError

from mlops_factory.contracts.base import Digest

MAX_PAYLOAD_BYTES = 64 * 1024
MAX_STRING = 128
MAX_WORDS = 3
MAX_WORD = 24
MAX_ITEMS = 256
MAX_STR_ITEMS = 16
MAX_DEPTH = 5
MAX_KEY = 128
MAX_KEY_TOKENS = 6
MAX_VALUE_TOKENS = 3
MAX_NOTE = 40
MAX_INT = 2**53
JSON_ENCODING = b"json/plain"
NULL_ENCODING = b"binary/null"

# --- refusal codes (stable strings; tests assert them)
SIZE_EXCEEDED = "size_exceeded"
DEPTH_EXCEEDED = "depth_exceeded"
TOO_MANY_ITEMS = "too_many_items"
TYPE_NOT_ALLOWED = "type_not_allowed"
FORBIDDEN_FIELD = "forbidden_field"
KEY_INVALID = "key_invalid"
STRING_TOO_LONG = "string_too_long"
FREE_TEXT = "free_text"
CONTROL_CHARS = "control_chars"
PATH_LIKE = "path_like"
SECRET_LIKE = "secret_like"  # noqa: S105 - a refusal code, not a secret
BLOB_LIKE = "blob_like"
NESTED_ROWS = "nested_rows"
LIST_ITEM = "list_item_not_allowed"
RAW_VALUE = "raw_value"
INVALID_SCHEMA = "invalid_schema"
NON_FINITE = "non_finite"
INT_RANGE = "int_range"
ENCODING_NOT_ALLOWED = "encoding_not_allowed"
UNTYPED_MODEL = "untyped_model"

# ----------------------------------------------------------------------------- closed vocabularies

StageName = Literal["validate", "split", "features", "train", "predict_dev"]
StatusLiteral = Literal["ran", "hit", "failed", "cancelled"]
ProfileName = Literal["lite", "standard", "extended"]
Reason = Literal[
    "executed",
    "cache_hit",
    "unknown_stage",
    "spec_invalid",
    "params_missing",
    "input_missing",
    "pipeline_busy",
    "previous_attempt_unresolved",
    "already_attempted",
    "budget_denied",
    "kill_switch",
    "start_failed",
    "cancelled",
    "cancelled_before_start",
    "timeout",
    "resource_limit",
    "device_error",
    "not_implemented",
    "stage_failed",
    "output_missing",
    "owner_dead",
    "failed_unrecorded",
    "cache_record_failed",
    "inputs_changed",
    "internal_error",
    "payload_refused",
]
CacheState = Literal["hit", "recorded", "inputs_changed_during_run", "not_recorded"]
MissReason = Literal[
    "no_record", "key_changed", "outputs_mismatch", "output_missing", "output_changed", "record_unreadable"
]
BudgetState = Literal["none", "settled", "released", "denied"]
TRAINING_STAGES = ("train",)

KNOWN_CODES: frozenset[str] = frozenset(
    (
        *get_args(StageName),
        *get_args(StatusLiteral),
        *get_args(ProfileName),
        *get_args(Reason),
        *get_args(CacheState),
        *get_args(MissReason),
        *get_args(BudgetState),
    )
)

# substring match on the normalised (casefolded, `_`/`-`/`.` removed) field name
_FORBIDDEN_SUBSTRINGS = (
    "sms",
    "text",
    "body",
    "message",
    "msg",
    "image",
    "pixel",
    "histor",
    "label",
    "groundtruth",
    "secret",
    "token",
    "password",
    "passwd",
    "credential",
    "raw",
    "content",
    "customer",
    "transcript",
    "prompt",
    "key",
)
_FORBIDDEN_TOKENS = frozenset({"row", "rows", "img", "pwd", "truth", "payload", "blob"})
ALLOWED_FIELD_NAMES = frozenset({"cache_key", "idempotency_key"})

_SECRET_PATTERNS = tuple(
    re.compile(p)
    for p in (
        r"sk-[A-Za-z0-9_\-]{16,}",
        r"gh[pousr]_[A-Za-z0-9]{20,}",
        r"github_pat_[A-Za-z0-9_]{20,}",
        r"AKIA[0-9A-Z]{16}",
        r"xox[abprs]-[A-Za-z0-9\-]{10,}",
        r"AIza[0-9A-Za-z_\-]{30,}",
        r"eyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]*",
        r"-----BEGIN [A-Z ]*KEY-----",
        r"(?i)bearer\s+\S{8,}",
        r"(?i)(password|passwd|secret|token|api[_-]?key)\s*[=:]\s*\S+",
    )
)
_PATH_START = re.compile(r"^(?:/|~|[A-Za-z]:[\\/]|file:|\\\\)")
_PATH_EMBEDDED = re.compile(
    r"(?<![\w.])/(?:Users|home|private|var|tmp|etc|root|opt|Volumes|usr|mnt)\b|~/|\.\./|(?:^|\s)/[\w.\-]+/[\w.\-/]+"
)
_BLOB_PREFIXES = ("data:", "iVBORw0KGgo", "/9j/", "R0lGOD", "UEsDB", "JVBERi")
_HEX_RUN = re.compile(r"(?<!sha256:)(?<![0-9A-Fa-f])[0-9A-Fa-f]{24,}")
_DIGEST_FULL = re.compile(r"^sha256:[0-9a-f]{64}$")
_SAFE_KEY = re.compile(r"^[A-Za-z0-9_.\-/:\[\]]+$")
_SCOPE = re.compile(r"^[a-z]+:[a-z0-9]+(-[a-z0-9]+){0,7}$")
_NOTE = re.compile(r"^[a-z0-9_.:\-]*$")
_SEPARATORS = re.compile(r"[^A-Za-z0-9]+")


class PayloadRefused(ValueError):
    """A value was refused. `code` is a stable reason; `where` a sanitised location. Never the value."""

    def __init__(self, code: str, where: str = "$") -> None:
        super().__init__(f"payload refused: {code} at {where}")
        self.code = code
        self.where = where


def _safe_where(where: str) -> str:
    return where if len(where) <= 80 and _SAFE_KEY.match(where.replace("$", "S")) else "$.<key>"


def word_tokens(text: str) -> list[str]:
    """The word-like tokens of an identifier: separator-delimited, purely alphabetic, length >= 3."""
    return [t for t in _SEPARATORS.split(text) if t.isalpha() and len(t) >= 3]


def _not_wordlike(value: str) -> str:
    if len(word_tokens(value)) > MAX_VALUE_TOKENS:
        raise ValueError("identifier has word-like structure")
    return value


def _field_forbidden(name: str) -> bool:
    if name in ALLOWED_FIELD_NAMES:
        return False
    squashed = re.sub(r"[^a-z0-9]", "", name.casefold())
    if any(s in squashed for s in _FORBIDDEN_SUBSTRINGS):
        return True
    camel = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).casefold()
    return any(t in _FORBIDDEN_TOKENS for t in re.split(r"[^a-z0-9]+", camel) if t)


def _classes(token: str) -> int:
    return sum(
        (
            any(c.isupper() for c in token),
            any(c.islower() for c in token),
            any(c.isdigit() for c in token),
            any(c in "+/=" for c in token),
        )
    )


def _check_string(s: str) -> str | None:
    """The refusal code for a string value, or None."""
    if len(s) > MAX_STRING:
        return STRING_TOO_LONG
    if any(ord(c) < 32 or ord(c) == 127 for c in s):
        return CONTROL_CHARS
    if s in KNOWN_CODES or _DIGEST_FULL.match(s):
        return None
    if s.startswith(_BLOB_PREFIXES):
        return BLOB_LIKE
    if _PATH_START.match(s) or _PATH_EMBEDDED.search(s):
        return PATH_LIKE
    if any(p.search(s) for p in _SECRET_PATTERNS):
        return SECRET_LIKE
    words = s.split()
    if len(words) > MAX_WORDS:
        return FREE_TEXT
    for part in (c for w in words for c in w.split("/")):  # a path is judged component by component
        if _HEX_RUN.search(part):
            return SECRET_LIKE
        if len(part) >= 16 and _classes(part) >= 3:
            return SECRET_LIKE
        if len(part) > MAX_WORD and not re.search(r"[-_.:]", part):
            return BLOB_LIKE  # a long token with no separator is encoded data, not an identifier
    if len(word_tokens(s)) > MAX_VALUE_TOKENS:
        return FREE_TEXT
    return None


def _check_key(k: Any) -> str | None:
    if not isinstance(k, str) or len(k) > MAX_KEY or not _SAFE_KEY.match(k):
        return KEY_INVALID
    if _field_forbidden(k):
        return FORBIDDEN_FIELD
    if len(word_tokens(k)) > MAX_KEY_TOKENS:
        return FREE_TEXT
    return None


def _check_list_item(item: Any) -> str | None:
    if type(item) is int:
        return None if abs(item) < MAX_INT else INT_RANGE
    if type(item) is str and (item in KNOWN_CODES or _DIGEST_FULL.match(item) or _SCOPE.match(item)):
        return None
    if type(item) in (list, tuple, dict):
        return NESTED_ROWS
    return LIST_ITEM


def ensure_value_safe(value: Any, *, where: str = "$") -> None:
    """Refuse (raise `PayloadRefused`) any JSON-like value that could carry raw data or a secret."""
    code, at = _walk(value, where, 0)
    if code is None:
        try:
            size = len(json.dumps(value, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode())
        except (TypeError, ValueError):
            code, at = TYPE_NOT_ALLOWED, where
        else:
            if size > MAX_PAYLOAD_BYTES:
                code, at = SIZE_EXCEEDED, where
    if code is not None:
        raise PayloadRefused(code, _safe_where(at))


def _walk(value: Any, where: str, depth: int) -> tuple[str | None, str]:
    if depth > MAX_DEPTH:
        return DEPTH_EXCEEDED, where
    t = type(value)  # exact types only: a numpy scalar, an enum or a str subclass is not JSON-native
    if value is None or t is bool:
        return None, where
    if t is int:
        return (None, where) if abs(value) < MAX_INT else (INT_RANGE, where)
    if t is float:
        return (None, where) if math.isfinite(value) else (NON_FINITE, where)
    if t is str:
        return _check_string(value), where
    if t is list or t is tuple:
        if len(value) > MAX_ITEMS:
            return TOO_MANY_ITEMS, where
        if sum(1 for i in value if type(i) is str) > MAX_STR_ITEMS:
            return TOO_MANY_ITEMS, where
        for i, item in enumerate(value):
            code = _check_list_item(item)
            if code:
                return code, f"{where}[{i}]"
        return None, where
    if t is dict:
        if len(value) > MAX_ITEMS:
            return TOO_MANY_ITEMS, where
        for k, v in value.items():
            code = _check_key(k)
            if code:
                return code, f"{where}.{k}" if code == FORBIDDEN_FIELD else where
            code, at = _walk(v, f"{where}.{k}", depth + 1)
            if code:
                return code, at
        return None, where
    return TYPE_NOT_ALLOWED, where  # bytes, bytearray, sets, numpy/pandas scalars, objects, ...


class PayloadModel(BaseModel):
    """Base of everything that crosses the workflow/activity boundary."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, hide_input_in_errors=True)


M = TypeVar("M", bound=PayloadModel)


def ensure_payload_safe(model: PayloadModel) -> None:
    """Refuse a payload model that is not valid, or whose JSON form fails the guard."""
    if not isinstance(model, PayloadModel):
        raise PayloadRefused(UNTYPED_MODEL)
    dumped = model.model_dump(mode="json")
    ensure_value_safe(dumped)
    safe_validate(type(model), dumped)  # a model built with model_construct is re-checked


def safe_validate(model_cls: type[M], data: Mapping[str, Any]) -> M:  # noqa: UP047
    """`model_cls.model_validate(data)` whose failure never carries the input."""
    failed: list[str] | None = None
    result: M | None = None
    try:
        result = model_cls.model_validate(dict(data))
    except ValidationError as exc:
        failed = [".".join(str(p) for p in e["loc"]) or "$" for e in exc.errors()[:4]]
    if failed is not None or result is None:
        where = ",".join(failed or ["$"])
        raise PayloadRefused(INVALID_SCHEMA, _safe_where("$." + where))
    return result


# ----------------------------------------------------------------------------- models

SafeId = Annotated[
    str,
    StringConstraints(pattern=r"^[a-z0-9]+(-[a-z0-9]+){0,7}$", max_length=64),
    AfterValidator(_not_wordlike),
]
"""Case, job, request and workflow ids: `[a-z0-9]+(-[a-z0-9]+){0,7}`, at most 64 characters."""
StageId = Annotated[
    str,
    StringConstraints(pattern=r"^[a-z][a-z0-9]*(_[a-z0-9]+){0,3}$", max_length=32),
    AfterValidator(_not_wordlike),
]
ScopeId = Annotated[
    str,
    StringConstraints(pattern=_SCOPE.pattern, max_length=64),
    AfterValidator(_not_wordlike),
]
Note = Annotated[str, StringConstraints(pattern=_NOTE.pattern, max_length=MAX_NOTE)]
OutputPath = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.\-/]{1,128}$")]
QuarantinePath = Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.\-/]{1,80}$")]


class StageRequest(PayloadModel):
    """Input of the `run_stage` activity: which stage of which case, and who may be charged."""

    case: SafeId
    stage: StageId
    attempt: Annotated[int, Field(ge=1, le=1000)] = 1
    profile: ProfileName = "lite"
    budget_scopes: Annotated[list[ScopeId], Field(max_length=8)] = []
    request_id: SafeId | None = None
    workflow_id: SafeId | None = None


class StageResult(PayloadModel):
    """Output of the `run_stage` activity. A cache hit is never a new training run."""

    case: SafeId
    stage: StageId
    status: StatusLiteral
    reason: Reason
    cache_key: Digest | None = None
    cache: CacheState = "not_recorded"
    output_digests: Annotated[dict[OutputPath, Digest], Field(max_length=64)] = {}
    wall_seconds: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0.0
    peak_rss_mib: Annotated[float, Field(ge=0, allow_inf_nan=False)] = 0.0
    trained: bool = False
    miss_reason: MissReason | None = None
    job_id: SafeId | None = None
    quarantined: QuarantinePath | None = None
    budget: BudgetState = "none"
    note: Note = ""

    def model_post_init(self, _ctx: Any) -> None:
        expected = self.status == "ran" and self.stage in TRAINING_STAGES
        if self.trained != expected:
            raise ValueError("trained is true exactly for a stage that ran and is a training stage")
        if self.status == "hit" and self.cache != "hit":
            raise ValueError("a hit has cache state hit")
        if self.cache == "hit" and self.status != "hit":
            raise ValueError("only a hit has cache state hit")


class StageHeartbeat(PayloadModel):
    stage: StageId
    elapsed_seconds: Annotated[int, Field(ge=0, le=10**7)]


# ----------------------------------------------------------------------------- scrubbing


def scrub_text(text: str, limit: int = 160) -> str:
    """A short single-line text with paths, secrets and long tokens removed. Never raises."""
    t = re.sub(r"[\x00-\x1f\x7f]+", " ", str(text))
    t = re.sub(r"(?:~|(?<![\w.]))/[^\s'\"]*|[A-Za-z]:[\\/][^\s'\"]*|file:\S*", "<path>", t)
    for p in _SECRET_PATTERNS:
        t = p.sub("<redacted>", t)
    words = []
    for w in t.split():
        if _HEX_RUN.search(w) or (len(w) >= 24 and _classes(w) >= 3) or len(w) > 80:
            words.append("<redacted>")
        else:
            words.append(w)
    if len(words) > 12:
        words = [*words[:12], "..."]
    out = " ".join(words)
    out = re.sub(r"[^A-Za-z0-9 _.,:;=()<>/\-\[\]%+#'\"]", "?", out)
    return out[:limit]


def code_note(text: str, limit: int = MAX_NOTE) -> str:
    """`text` reduced to a short code (`[a-z0-9_.:-]`, at most 40 characters and three word-like
    tokens): enough to tell `exit_2` from `wall_time_exceeded`, never prose. Never raises."""
    cleaned = scrub_text(text, 400).replace("<path>", "path").replace("<redacted>", "redacted")
    cleaned = re.sub(r"[^a-z0-9_.:\-]+", "_", cleaned.lower()).strip("_")
    out: list[str] = []
    words = 0
    for part in cleaned.split("_"):
        if not part:
            continue
        if part.isalpha() and len(part) >= 3:
            words += 1
            if words > MAX_VALUE_TOKENS:
                break
        if len("_".join([*out, part])) > limit:
            break
        out.append(part)
    return "_".join(out)


# ----------------------------------------------------------------------------- Temporal converters


class GuardedPayloadConverter(PayloadConverter):
    """JSON payloads that pass `ensure_value_safe` on encode and on decode.

    Allowed top-level values: `PayloadModel`, None, bool/int/float/str and dict/list of those. Raw
    values (which would bypass the guard), bytes, dataclasses and other models are refused."""

    def to_payloads(self, values: Sequence[Any]) -> list[temporalio.api.common.v1.Payload]:
        out = []
        for value in values:
            if isinstance(value, temporalio.common.RawValue):
                raise PayloadRefused(RAW_VALUE)
            if isinstance(value, PayloadModel):
                ensure_payload_safe(value)
                jsonable: Any = value.model_dump(mode="json")
            elif isinstance(value, BaseModel):
                raise PayloadRefused(UNTYPED_MODEL)
            else:
                jsonable = value
                ensure_value_safe(jsonable)
            data = json.dumps(jsonable, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode()
            out.append(temporalio.api.common.v1.Payload(metadata={"encoding": JSON_ENCODING}, data=data))
        return out

    def from_payloads(
        self,
        payloads: Sequence[temporalio.api.common.v1.Payload],
        type_hints: list[type] | None = None,
    ) -> list[Any]:
        values: list[Any] = []
        for payload, hint in zip_longest(payloads, type_hints or []):
            if payload is None:
                break
            if hint is temporalio.common.RawValue:
                raise PayloadRefused(RAW_VALUE)
            encoding = payload.metadata.get("encoding", b"")
            if encoding == NULL_ENCODING:
                values.append(None)
                continue
            if encoding != JSON_ENCODING:
                raise PayloadRefused(ENCODING_NOT_ALLOWED)
            if len(payload.data) > MAX_PAYLOAD_BYTES:
                raise PayloadRefused(SIZE_EXCEEDED)
            parsed: Any = None
            bad = False
            try:
                parsed = json.loads(payload.data)
            except ValueError:
                bad = True
            if bad:
                raise PayloadRefused(INVALID_SCHEMA)
            ensure_value_safe(parsed)
            values.append(_to_hint(parsed, hint))
        return values


def _to_hint(parsed: Any, hint: Any) -> Any:
    if hint is None or hint is Any or hint is object:
        return parsed
    failed = False
    result: Any = None
    try:
        if isinstance(hint, type) and issubclass(hint, PayloadModel):
            result = hint.model_validate(parsed)
        else:
            result = TypeAdapter(hint).validate_python(parsed, strict=True)
    except ValidationError:
        failed = True
    if failed:
        raise PayloadRefused(INVALID_SCHEMA)
    return result


SAFE_FAILURE_TYPES = frozenset({"StageFailure"})
_TEMPORAL_EXCEPTIONS = frozenset(
    n for n, v in vars(temporalio.exceptions).items() if isinstance(v, type) and issubclass(v, BaseException)
)
_BUILTIN_EXCEPTIONS = frozenset(
    n for n, v in vars(builtins).items() if isinstance(v, type) and issubclass(v, BaseException)
)
KNOWN_FAILURE_TYPES = SAFE_FAILURE_TYPES | _TEMPORAL_EXCEPTIONS | _BUILTIN_EXCEPTIONS | {"PayloadRefused"}
_SHORT_MESSAGE = re.compile(r"^[A-Za-z][A-Za-z0-9 ._:\-]{0,59}$")
_FAILURE_CODE = re.compile(r"^\[([a-z_]{1,40})\]\s*(.*)$", re.DOTALL)


def _payloads_safe(payloads: Any) -> bool:
    try:
        for p in payloads.payloads:
            if p.metadata.get("encoding", b"") == NULL_ENCODING:
                continue
            if p.metadata.get("encoding", b"") != JSON_ENCODING or len(p.data) > MAX_PAYLOAD_BYTES:
                return False
            ensure_value_safe(json.loads(p.data))
    except (PayloadRefused, ValueError):
        return False
    return True


def _scrub_message(failure: temporalio.api.failure.v1.Failure) -> None:
    msg = failure.message
    if failure.HasField("application_failure_info"):
        info = failure.application_failure_info
        if info.type not in KNOWN_FAILURE_TYPES:
            info.type = "Error"  # a foreign class name can itself be text
        m = _FAILURE_CODE.match(msg)
        if info.type in SAFE_FAILURE_TYPES and m and m.group(1) in KNOWN_CODES:
            failure.message = f"[{m.group(1)}] {code_note(m.group(2))}".rstrip()
        else:
            failure.message = f"{info.type}: details withheld"
        return
    # a failure raised by Temporal itself ("Activity task failed", ...): keep it only when it is short
    failure.message = msg if _SHORT_MESSAGE.match(msg) and not _check_string(msg) else "details withheld"


def scrub_failure(failure: temporalio.api.failure.v1.Failure) -> None:
    """In place: no stack trace, a closed reason code with a 40-character code note, foreign exception
    text and class names withheld, unsafe details dropped, recursively over the cause chain."""
    failure.stack_trace = ""
    _scrub_message(failure)
    if failure.HasField("application_failure_info"):
        info = failure.application_failure_info
        if info.HasField("details") and not _payloads_safe(info.details):
            info.ClearField("details")
    if failure.HasField("canceled_failure_info"):
        c = failure.canceled_failure_info
        if c.HasField("details") and not _payloads_safe(c.details):
            c.ClearField("details")
    if failure.HasField("timeout_failure_info"):
        t = failure.timeout_failure_info
        if t.HasField("last_heartbeat_details") and not _payloads_safe(t.last_heartbeat_details):
            t.ClearField("last_heartbeat_details")
    if failure.HasField("cause"):
        scrub_failure(failure.cause)


class ScrubbingFailureConverter(DefaultFailureConverter):
    """Failures leave and enter the history with a reason code and a short code note only."""

    def to_failure(
        self,
        exception: BaseException,
        payload_converter: PayloadConverter,
        failure: temporalio.api.failure.v1.Failure,
    ) -> None:
        refused = False
        try:
            super().to_failure(exception, payload_converter, failure)
        except PayloadRefused:
            refused = True
        if refused:  # the exception's details failed the guard: report that, not the details
            failure.Clear()
            super().to_failure(
                ApplicationError("[payload_refused]", type="StageFailure", non_retryable=True),
                payload_converter,
                failure,
            )
        scrub_failure(failure)

    def from_failure(
        self,
        failure: temporalio.api.failure.v1.Failure,
        payload_converter: PayloadConverter,
    ) -> BaseException:
        clean = temporalio.api.failure.v1.Failure()
        clean.CopyFrom(failure)
        scrub_failure(clean)
        return super().from_failure(clean, payload_converter)


def guarded_data_converter() -> DataConverter:
    """The data converter every Factory client and worker uses (J02, J03)."""
    return DataConverter(
        payload_converter_class=GuardedPayloadConverter,
        failure_converter_class=ScrubbingFailureConverter,
    )


__all__ = [
    "KNOWN_CODES",
    "MAX_PAYLOAD_BYTES",
    "GuardedPayloadConverter",
    "PayloadModel",
    "PayloadRefused",
    "ScrubbingFailureConverter",
    "StageHeartbeat",
    "StageRequest",
    "StageResult",
    "code_note",
    "ensure_payload_safe",
    "ensure_value_safe",
    "guarded_data_converter",
    "safe_validate",
    "scrub_failure",
    "scrub_text",
    "word_tokens",
]
