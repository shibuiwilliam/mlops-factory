"""Online local explanations of the served candidate (E04, docs/dev/adr/0046-online-explanations.md).

    log = ExplanationLog.for_paths(paths, store.digester)          # the PredictionStore's pinned key
    explainer = explainer_for(paths, loaded, log=log)               # OnlineExplainer | UnavailableExplainer
    create_app(loaded.predictor, recorder=store, explainer=explainer)   # POST /v1/explain

What is explained: the records of one `POST /v1/explain` request, with the predictor object the app
serves (the app hands its own `Predictor` to `run`; nothing is loaded per request, so no other
candidate or bundle can answer), through E01's `explain.report.explain_requests`: exact Shapley for
at most 6 units, seeded sampled Shapley beyond, single-unit ablation and the counterfactual cue. The
case's trusted-side `CaseSpec` (`explain.registry.CASE_SPECS`) gives the units and their dev
references, the explained output field, the threshold and the request builder; there is no
case-specific code here. A case without a spec, or whose references cannot be built, gets an
`UnavailableExplainer`: the endpoint answers 501 `explanation_unavailable`, never an empty result.

In the explanation thread, after the app's own checks (readiness, media type, body size, strict JSON,
`{"records": [...]}`, the predictor's `max_batch`, `ExplainLimits.max_records`, the explanation lane):

| step | refusal |
|---|---|
| keyed input digests (with a log): the record-digest key must be usable | 503 `record_unavailable` |
| the candidate's `validate`, the same gate as `/v1/predict` | 422 `invalid_input` + its errors |
| the case's trusted request builder | 422 `invalid_input` |
| evaluations planned per record over `max_evaluations` (no call made) | 413 `explanation_budget_exceeded` |
| before each predictor call: deadline (`timeout_s` on `clock`) not passed, request open | 504 `timeout` |
| the predictor or explainer misbehaves | 500 `explanation_failed` |
| the audit record is not durable | 503 `record_unavailable`, explanation withheld |

The candidate's `validate` output is never explained (E01): the explained request is the case
builder's, and `validate` only accepts or rejects. No request is cut short to fit a limit (it is
refused); a unit set that covers only part of a request by definition (E02, e.g. the first 64 words)
says so in `truncated` and `truncation_note`, and the record keeps the flag.

Records (`ExplanationLog`): one JSON line per *answered* explanation request in
`.factory/events/explanations/<UTC date>.jsonl` (`OnlineExplanationRecord`; directory 0700, file 0600,
both tightened if they exist with group/other access; fsynced under an exclusive lock before the
response, and a 503 leaves no line). A line holds identifiers (candidate, case, model id and version,
explainer, unit set and unit-definition digests, method and seed), counts (records, predictor calls,
evaluations, limits), the latency, and per record its keyed input digest (`hmac-sha256:<key id>:<hex>`,
the same HMAC as the prediction event's `input_ref.digest` of that record, ADR-0047) and the numbers
of its explanation (prediction, reference prediction, threshold, contributions and ablations in unit
order, completeness residual, evaluations, truncation flag). Never a raw record, value, text, unit
name (an nlp unit can be a word), header, request id, plain digest or predictor error text. Refused,
failed and timed-out requests write nothing. Explanations never touch the prediction records
(`prediction_requests`/`prediction_events`).

Imports (P05, ADR-0079): the record's types come from the kernel (`contracts.explanation_base`); `explain` is
imported where an explainer is built or runs, not when this module is imported (`explain.report` imports
`serving.loader`, so a module-level import here closed an import-time cycle between the two packages).
"""

from __future__ import annotations

import contextlib
import fcntl
import logging
import math
import os
import stat
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, Protocol

from pydantic import Field, StringConstraints, model_validator

from mlops_factory.contracts.base import (
    Digest,
    FactoryModel,
    Identifier,
    NonEmptyStr,
    NonNegFloat,
    NonNegInt,
    PosInt,
    RecordCaseId,
    UtcDateTime,
)
from mlops_factory.contracts.explanation_base import FiniteFloat, MethodRef
from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.interfaces.predictor import Predictor, PredictorInfo
from mlops_factory.paths import FactoryPaths
from mlops_factory.serving.app import (
    MAX_ERROR_CHARS,
    MAX_PUBLIC_ERRORS,
    RecordUnavailable,
    Rejected,
    encode_json,
)
from mlops_factory.serving.loader import LoadedCandidate
from mlops_factory.serving.records import RecordDigester

if TYPE_CHECKING:
    from mlops_factory.explain.contracts import LocalExplanation
    from mlops_factory.explain.scoring import LocalBudget
    from mlops_factory.explain.specs import CaseContext, CaseSpec
    from mlops_factory.explain.units import UnitSet

logger = logging.getLogger("mlops_factory.serving")

DEFAULT_EXPLAIN_RECORDS = 4
DEFAULT_EXPLAIN_EVALUATIONS = 2048
DEFAULT_EXPLAIN_TIMEOUT_S = 10.0
DEFAULT_EXPLAIN_CONCURRENCY = 1
MAX_EXPLAIN_CONCURRENCY = 2
MAX_EXPLAIN_TIMEOUT_S = 120.0
DEFAULT_WRITE_TIMEOUT_S = 2.0
EXPLANATIONS_SUBDIR = "explanations"
RECORD_SCHEMA = "factory.explanation.online/v1"
KEYED_FORM = r"^hmac-sha256:[0-9a-f]{16}:[0-9a-f]{64}$"
MAX_REASON_CHARS = 300
EXPLAIN_OFF = "explanations are switched off for this worker (--explain off)"


class Ticket(Protocol):
    """The app's per-request ticket: open until the request is answered; `begin_commit` claims it."""

    def is_open(self) -> bool: ...

    def begin_commit(self) -> bool: ...


# ----------------------------------------------------------------------------- limits


@dataclass(frozen=True)
class ExplainLimits:
    """Limits of `POST /v1/explain`: records per request, predictor evaluations per record, the deadline
    and the number of explanations running at once (a lane of its own, apart from the prediction
    slots). The record and evaluation limits cannot exceed E01's fixed ceilings."""

    max_records: int = DEFAULT_EXPLAIN_RECORDS
    max_evaluations: int = DEFAULT_EXPLAIN_EVALUATIONS
    timeout_s: float = DEFAULT_EXPLAIN_TIMEOUT_S
    max_concurrency: int = DEFAULT_EXPLAIN_CONCURRENCY

    def __post_init__(self) -> None:
        from mlops_factory.explain.scoring import MAX_LOCAL_EVALUATIONS, MAX_LOCAL_RECORDS

        for name, value, ceiling in (
            ("max_records", self.max_records, MAX_LOCAL_RECORDS),
            ("max_evaluations", self.max_evaluations, MAX_LOCAL_EVALUATIONS),
            ("max_concurrency", self.max_concurrency, MAX_EXPLAIN_CONCURRENCY),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= ceiling:
                raise ValueError(f"explanation {name} must be an integer in 1..{ceiling}, got {value!r}")
        t = self.timeout_s
        if isinstance(t, bool) or not isinstance(t, int | float) or not math.isfinite(t):
            raise ValueError(f"explanation timeout_s must be a finite number, got {t!r}")
        if not 0 < t <= MAX_EXPLAIN_TIMEOUT_S:
            raise ValueError(f"explanation timeout_s must be in (0, {MAX_EXPLAIN_TIMEOUT_S:g}], got {t!r}")

    def budget(self) -> LocalBudget:
        from mlops_factory.explain.scoring import LocalBudget

        return LocalBudget(max_records=self.max_records, max_evaluations=self.max_evaluations)

    def public(self) -> dict[str, Any]:
        return {
            "max_records": self.max_records,
            "max_evaluations": self.max_evaluations,
            "timeout_s": float(self.timeout_s),
            "max_concurrency": self.max_concurrency,
        }


# ----------------------------------------------------------------------------- audit records

KeyedDigest = Annotated[str, StringConstraints(pattern=KEYED_FORM)]


class ExplainedInput(FactoryModel):
    """The numbers of one record's explanation; the record itself is only a keyed digest."""

    index: NonNegInt
    input_digest: KeyedDigest
    """HMAC-SHA256 of the record as received, under the project's record-digest key (ADR-0047)."""
    method: MethodRef
    prediction: FiniteFloat
    reference_prediction: FiniteFloat
    threshold: FiniteFloat | None
    contributions: Annotated[list[FiniteFloat], Field(min_length=1)]
    """In the order of the explanation's units (a fixed set: its definition's order; request-dependent
    units such as words: their position in the request). Unit names are not recorded."""
    ablations: list[FiniteFloat | None]
    completeness_residual: FiniteFloat
    evaluations: PosInt
    max_evaluations: PosInt
    truncated: bool

    @model_validator(mode="after")
    def _consistent(self) -> ExplainedInput:
        if len(self.ablations) != len(self.contributions):
            raise ValueError("one ablation per contribution")
        if self.evaluations > self.max_evaluations:
            raise ValueError("evaluations exceed the budget")
        return self


class OnlineExplanationRecord(FactoryModel):
    """One answered `POST /v1/explain` (`factory.explanation.online/v1`): identifiers and numbers only."""

    schema_version: Literal["factory.explanation.online/v1"]
    explanation_id: Identifier
    recorded_at: UtcDateTime
    candidate: Digest
    case: RecordCaseId
    model_id: Identifier
    model_version: int | None
    explainer: Digest
    unit_set: NonEmptyStr
    units: Digest
    seed: NonNegInt
    max_records: PosInt
    max_evaluations: PosInt
    timeout_s: Annotated[float, Field(gt=0, allow_inf_nan=False)]
    predict_calls: NonNegInt
    evaluations: NonNegInt
    latency_ms: NonNegFloat
    truncated: bool
    inputs: Annotated[list[ExplainedInput], Field(min_length=1)]

    @model_validator(mode="after")
    def _consistent(self) -> OnlineExplanationRecord:
        if [i.index for i in self.inputs] != list(range(len(self.inputs))):
            raise ValueError("inputs must be indexed 0..n-1 in request order")
        if len(self.inputs) > self.max_records:
            raise ValueError("more inputs than the record limit")
        if self.truncated != any(i.truncated for i in self.inputs):
            raise ValueError("truncated must say whether any input was truncated")
        return self


def explanations_dir(paths: FactoryPaths) -> Path:
    return paths.events / EXPLANATIONS_SUBDIR


_fsync = os.fsync  # one seam for the durability calls (tests make them fail)


def _fsync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_RDONLY)
    try:
        _fsync(fd)
    finally:
        os.close(fd)


def _private_dir(directory: Path) -> None:
    """The log directory, private to this user: missing components are created 0700 (whatever the
    umask) and their entries fsynced; an existing log directory loses group/other access. A symlink,
    a non-directory or another user's directory is refused (OSError). Existing parents (e.g. the
    shared `.factory/events`) are not changed."""
    missing: list[Path] = []
    p = directory
    while not os.path.lexists(p):
        missing.append(p)
        p = p.parent
    for d in reversed(missing):
        with contextlib.suppress(FileExistsError):  # another worker made it meanwhile
            os.mkdir(d, 0o700)
        os.chmod(d, 0o700)
        _fsync_dir(d.parent)
    st = os.lstat(directory)
    if not stat.S_ISDIR(st.st_mode):
        raise NotADirectoryError(f"{directory} is not a directory (symlinks are refused)")
    if st.st_uid != os.getuid():
        raise PermissionError(f"{directory} belongs to another user")
    if st.st_mode & 0o077:
        os.chmod(directory, stat.S_IMODE(st.st_mode) & 0o700)  # checked above: not a symlink


_APPEND = os.O_WRONLY | os.O_APPEND | os.O_NOFOLLOW | os.O_CLOEXEC


def _open_log(path: Path) -> tuple[int, bool]:
    """(fd, created): the day's log file, created 0600 if missing; an existing one must be this
    user's regular file and loses group/other access."""
    try:
        return os.open(path, _APPEND | os.O_CREAT | os.O_EXCL, 0o600), True
    except FileExistsError:
        pass
    fd = os.open(path, _APPEND)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_uid != os.getuid():
            raise PermissionError(f"{path} is not this user's regular file")
        if st.st_mode & 0o077:
            os.fchmod(fd, 0o600)
    except OSError:
        os.close(fd)
        raise
    return fd, False


class ExplanationLog:
    """Append-only JSONL audit records of answered explanations (one file per UTC day).

    `input_digests` raises `DigestKeyUnavailable` (a `RecordUnavailable`) when the record-digest key
    cannot be used; it never creates a key (pass the `PredictionStore`'s pinned `digester`). `append`
    writes one line under an exclusive `flock` (shared by every worker of the project), fsyncs it and
    the directory, and raises `RecordUnavailable` when that is not possible within `write_timeout_s`
    (a partly written line is cut off again)."""

    def __init__(
        self, directory: Path, digester: RecordDigester, *, write_timeout_s: float = DEFAULT_WRITE_TIMEOUT_S
    ) -> None:
        if not (math.isfinite(write_timeout_s) and write_timeout_s > 0):
            raise ValueError("write_timeout_s must be positive")
        self.directory = Path(directory)
        self.digester = digester
        self.write_timeout_s = float(write_timeout_s)

    @classmethod
    def for_paths(cls, paths: FactoryPaths, digester: RecordDigester | None = None) -> ExplanationLog:
        return cls(explanations_dir(paths), digester or RecordDigester.for_paths(paths))

    def input_digests(self, records: Sequence[Mapping[str, Any]]) -> list[str]:
        key = self.digester.current()  # one checked key for the whole request
        return [f"hmac-sha256:{key.key_id}:{key.record_digest(r).removeprefix('sha256:')}" for r in records]

    def path_for(self, when: datetime) -> Path:
        return self.directory / f"{when.astimezone(UTC):%Y-%m-%d}.jsonl"

    def append(self, entry: OnlineExplanationRecord) -> Path:
        """Write one line durably, or raise RecordUnavailable with no line left behind.

        Everything that can fail after the line is written is done first: the directories and the
        new file's directory entry are fsynced before the line is written, so the line's own fsync is
        the last step that can fail - and then the line is cut off again. Hence 200 if and only if
        the line is durable (a failing `ftruncate` after a failed write is the remaining exception)."""
        line = entry.model_dump_json().encode("utf-8") + b"\n"
        path = self.path_for(entry.recorded_at)
        deadline = time.monotonic() + self.write_timeout_s
        try:
            _private_dir(self.directory)
            fd, created = _open_log(path)
        except OSError as exc:
            raise RecordUnavailable(f"explanation record not written ({type(exc).__name__})") from exc
        try:
            if created:
                _fsync_dir(self.directory)  # the new file's entry is durable before any line is in it
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise RecordUnavailable("the explanation log stayed locked") from None
                    time.sleep(0.01)
            start = os.fstat(fd).st_size
            try:
                view = memoryview(line)
                while view:
                    view = view[os.write(fd, view) :]
                _fsync(fd)
            except OSError:
                with contextlib.suppress(OSError):
                    os.ftruncate(fd, start)  # no torn or unsynced line stays behind
                raise
        except OSError as exc:
            raise RecordUnavailable(f"explanation record not written ({type(exc).__name__})") from exc
        finally:
            with contextlib.suppress(OSError):  # the line is durable already; closing releases the lock
                os.close(fd)
        return path

    def read(self) -> list[OnlineExplanationRecord]:
        return _read_dir(self.directory)


def _read_dir(directory: Path) -> list[OnlineExplanationRecord]:
    """Every record, oldest file first (strict: a line that is not a valid record raises)."""
    if not directory.is_dir():
        return []
    return [
        OnlineExplanationRecord.model_validate_json(line)
        for f in sorted(directory.glob("*.jsonl"))
        for line in f.read_text(encoding="utf-8").splitlines()
    ]


def read_explanation_records(paths: FactoryPaths) -> list[OnlineExplanationRecord]:
    """The project's online explanation records (no key needed: they hold no payload)."""
    return _read_dir(explanations_dir(paths))


# ----------------------------------------------------------------------------- the served predictor


def _deadline_rejection(timeout_s: float) -> Rejected:
    return Rejected(
        504,
        "timeout",
        f"the explanation did not finish within {timeout_s:g} s; refused (nothing is truncated or recorded)",
    )


class _Guarded:
    """The served predictor as the explainer sees it: before every call, the deadline and the request
    (still open, i.e. not answered 504) are checked, so an explanation past its deadline stops at its
    next call instead of running on. Calls and evaluated records are counted."""

    def __init__(self, inner: Predictor, stop: Callable[[], bool], timeout_s: float) -> None:
        self._inner = inner
        self._stop = stop
        self._timeout_s = timeout_s
        self.calls = 0
        self.evaluations = 0

    @property
    def info(self) -> PredictorInfo:
        return self._inner.info

    def _check(self) -> None:
        if self._stop():
            raise _deadline_rejection(self._timeout_s)

    def validate(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        self._check()
        return self._inner.validate(records)

    def predict(self, records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
        self._check()
        out = self._inner.predict(records)
        self.calls += 1
        self.evaluations += len(records)
        return out

    def warmup(self) -> None:
        from mlops_factory.explain.scoring import ExplanationError

        raise ExplanationError("the explainer never warms the served predictor up")


# ----------------------------------------------------------------------------- explainers


class OnlineExplainer:
    """Local explanations of the requests of `POST /v1/explain`, for one candidate (`bind`)."""

    available = True
    reason = ""

    def __init__(
        self,
        spec: CaseSpec,
        context: CaseContext,
        info: PredictorInfo,
        *,
        limits: ExplainLimits | None = None,
        log: ExplanationLog | None = None,
        seed: int = 0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if spec.case != info.case:
            raise ValueError(f"the explanation spec is for case {spec.case}, the candidate for {info.case}")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer")
        self.spec = spec
        self.context = context
        self.identity = (info.candidate, info.case, info.model_id)
        self.limits = limits or ExplainLimits()
        self.log = log
        self.seed = seed
        self.clock = clock

    @classmethod
    def for_candidate(
        cls,
        paths: FactoryPaths,
        loaded: LoadedCandidate,
        *,
        limits: ExplainLimits | None = None,
        log: ExplanationLog | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> OnlineExplainer:
        """The case spec of the verified candidate and its dev references (ExplanationError if the
        case has no explanation units or its references cannot be built). `clock` (monotonic seconds)
        drives the deadline, in the app's wait and in the explanation thread."""
        from mlops_factory.explain.registry import spec_for
        from mlops_factory.explain.report import V2_UNSUPPORTED
        from mlops_factory.explain.scoring import ExplanationError

        info = loaded.predictor.info
        if not isinstance(loaded.manifest, CandidateManifest):
            raise ExplanationError(V2_UNSUPPORTED)
        spec = spec_for(info.case)
        return cls(spec, spec.context(paths, loaded.manifest), info, limits=limits, log=log, clock=clock)

    @property
    def candidate(self) -> str:
        return self.identity[0]

    @property
    def max_records(self) -> int:
        return self.limits.max_records

    @property
    def timeout_s(self) -> float:
        return float(self.limits.timeout_s)

    @property
    def max_concurrency(self) -> int:
        return self.limits.max_concurrency

    def public_limits(self) -> dict[str, Any]:
        return {"available": True, **self.limits.public(), "recorded": self.log is not None}

    def now(self) -> float:
        return self.clock()

    def bind(self, info: PredictorInfo) -> None:
        """Refuse (ValueError) to explain for a predictor that is not this explainer's candidate."""
        served = (info.candidate, info.case, info.model_id)
        if served != self.identity:
            raise ValueError(
                f"the explainer was built for candidate {self.identity[0]} ({self.identity[1]}, "
                f"{self.identity[2]}), not the served {served[0]} ({served[1]}, {served[2]})"
            )

    def _request(self, record: Mapping[str, Any]) -> dict[str, Any]:
        return self.spec.request(self.context, record)

    def _units(self) -> UnitSet:
        """The local units, exactly as `explain.report.explain_local` chooses them (E02's
        `CaseContext.local_units` when the case has request-dependent local units)."""
        local = getattr(self.context, "local_units", None)
        return local if local is not None else self.context.units

    def _case_options(self) -> dict[str, Any]:
        """The case's optional local-explanation hooks, as `explain_local` passes them (E02:
        `anchor`, `local_detail`); absent hooks are not passed."""
        out: dict[str, Any] = {}
        for attribute, keyword in (("anchor", "anchor"), ("local_detail", "detail")):
            value = getattr(self.context, attribute, None)
            if value is not None:
                out[keyword] = value
        return out

    def _check_requests(self, records: Sequence[Mapping[str, Any]]) -> None:
        """The case's trusted builder must accept every record (after the candidate's validate)."""
        from mlops_factory.explain.scoring import ExplanationError

        errors: list[dict[str, Any]] = []
        for i, record in enumerate(records):
            try:
                self._request(record)
            except (ExplanationError, ValueError, TypeError) as exc:
                text = f"the record cannot be explained ({type(exc).__name__}: {exc})"
                errors.append({"index": i, "field": "*", "error": text[:MAX_ERROR_CHARS]})
        if errors:
            raise Rejected(
                422,
                "invalid_input",
                "records do not match the explanation request of this case",
                errors=errors[:MAX_PUBLIC_ERRORS],
            )

    def run(
        self, predictor: Predictor, records: Sequence[Mapping[str, Any]], *, ticket: Ticket
    ) -> tuple[bytes, dict[str, str]]:
        """Runs in the explanation thread; returns the 200 body and extra headers, or raises (the app
        maps Rejected, InvalidInput, RecordUnavailable; anything else is 500 `explanation_failed`)."""
        from mlops_factory.explain.report import explain_requests
        from mlops_factory.explain.scoring import BudgetExceeded, ExplanationError, check_inputs

        t0 = time.perf_counter()  # latency
        timeout_s = self.timeout_s
        deadline = self.clock() + timeout_s  # a backstop: the app answers 504 at its own (earlier) deadline
        info = predictor.info
        if (info.candidate, info.case, info.model_id) != self.identity:
            raise ExplanationError("the predictor is not the candidate this explainer is bound to")
        digests = self.log.input_digests(records) if self.log is not None else None
        guarded = _Guarded(predictor, lambda: not ticket.is_open() or self.clock() > deadline, timeout_s)
        check_inputs(guarded, records)  # the same validate as /v1/predict: InvalidInput -> 422
        self._check_requests(records)
        try:
            docs = explain_requests(
                guarded,
                self._units(),
                records,
                score=self.spec.score,
                threshold=self.spec.threshold,
                seed=self.seed,
                budget=self.limits.budget(),
                request=self._request,
                **self._case_options(),
            )
        except BudgetExceeded as exc:  # refused before any predictor call
            raise Rejected(413, "explanation_budget_exceeded", str(exc)[:MAX_ERROR_CHARS]) from None
        if len(docs) != len(records):
            raise ExplanationError("the explainer did not return one explanation per record")
        # a unit set that covers only part of a request (nlp: the first 64 words) says so explicitly
        # (`truncated` with its note); nothing is dropped silently here
        if any(d.truncated != (d.truncation_note is not None) for d in docs):
            raise ExplanationError("a truncated explanation without its note")
        explanation_id = uuid.uuid4().hex if self.log is not None else None
        body: dict[str, Any] = {"candidate": info.candidate, "model_version": info.model_version}
        if explanation_id is not None:
            body["explanation_id"] = explanation_id
        body["explanations"] = [d.model_dump(mode="json") for d in docs]
        encoded = encode_json(body)
        if not ticket.begin_commit():  # answered 504 meanwhile: nothing is recorded or returned
            raise _deadline_rejection(timeout_s)
        headers: dict[str, str] = {}
        if self.log is not None and digests is not None and explanation_id is not None:
            entry = self._entry(explanation_id, info, docs, digests, guarded, t0)
            self.log.append(entry)
            headers["X-Explanation-ID"] = explanation_id
        return encoded, headers

    def _entry(
        self,
        explanation_id: str,
        info: PredictorInfo,
        docs: Sequence[LocalExplanation],
        digests: Sequence[str],
        guarded: _Guarded,
        t0: float,
    ) -> OnlineExplanationRecord:
        first = docs[0]
        return OnlineExplanationRecord(
            schema_version=RECORD_SCHEMA,
            explanation_id=explanation_id,
            recorded_at=datetime.now(UTC),
            candidate=info.candidate,
            case=info.case,  # ty: ignore[invalid-argument-type]
            model_id=info.model_id,
            model_version=info.model_version,
            explainer=first.explainer,
            unit_set=first.unit_set,
            units=first.units,
            seed=first.seed,
            max_records=self.limits.max_records,
            max_evaluations=self.limits.max_evaluations,
            timeout_s=float(self.limits.timeout_s),
            predict_calls=guarded.calls,
            evaluations=guarded.evaluations,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            truncated=any(d.truncated for d in docs),
            inputs=[
                ExplainedInput(
                    index=i,
                    input_digest=digests[i],
                    method=d.method,
                    prediction=d.prediction,
                    reference_prediction=d.reference_prediction,
                    threshold=d.threshold,
                    contributions=[c.contribution for c in d.contributions],
                    ablations=[c.ablation for c in d.contributions],
                    completeness_residual=d.completeness_residual,
                    evaluations=d.evaluations,
                    max_evaluations=d.max_evaluations,
                    truncated=d.truncated,
                )
                for i, d in enumerate(docs)
            ],
        )


@dataclass(frozen=True)
class UnavailableExplainer:
    """No explanations for this worker (no explanation units for the case, references unavailable, or
    none configured): `POST /v1/explain` answers 501 `explanation_unavailable` with the reason."""

    reason: str
    limits: ExplainLimits = field(default_factory=ExplainLimits)

    @property
    def available(self) -> bool:
        return False

    @property
    def max_records(self) -> int:
        return self.limits.max_records

    @property
    def timeout_s(self) -> float:
        return float(self.limits.timeout_s)

    @property
    def max_concurrency(self) -> int:
        return self.limits.max_concurrency

    def public_limits(self) -> dict[str, Any]:
        return {"available": False, "reason": self.reason}

    def now(self) -> float:
        return time.monotonic()

    def bind(self, info: PredictorInfo) -> None:
        return None

    def run(
        self, predictor: Predictor, records: Sequence[Mapping[str, Any]], *, ticket: Ticket
    ) -> tuple[bytes, dict[str, str]]:
        raise Rejected(501, "explanation_unavailable", self.reason)


def explainer_for(
    paths: FactoryPaths,
    loaded: LoadedCandidate,
    *,
    limits: ExplainLimits | None = None,
    log: ExplanationLog | None = None,
    enabled: bool = True,
) -> OnlineExplainer | UnavailableExplainer:
    """The worker's explainer: an `OnlineExplainer` of the verified candidate, or an
    `UnavailableExplainer` saying why not (predictions are served either way). `enabled=False` (the
    operator's `--explain off`) builds nothing: the worker then serves exactly as without E04."""
    from mlops_factory.explain.scoring import ExplanationError

    if not enabled:
        return UnavailableExplainer(EXPLAIN_OFF, limits or ExplainLimits())
    case = loaded.predictor.info.case
    try:
        return OnlineExplainer.for_candidate(paths, loaded, limits=limits, log=log)
    except ExplanationError as exc:  # our text: case names, contract and file references, no request data
        reason = f"explanations are unavailable for case {case}: {exc}"
    except Exception as exc:  # noqa: BLE001 - predictions are still served; the class name says why
        reason = f"explanations are unavailable for case {case} ({type(exc).__name__})"
    reason = reason[:MAX_REASON_CHARS]
    logger.warning("%s", reason)
    return UnavailableExplainer(reason, limits or ExplainLimits())


__all__ = [
    "DEFAULT_EXPLAIN_CONCURRENCY",
    "DEFAULT_EXPLAIN_EVALUATIONS",
    "DEFAULT_EXPLAIN_RECORDS",
    "DEFAULT_EXPLAIN_TIMEOUT_S",
    "EXPLAIN_OFF",
    "ExplainLimits",
    "ExplainedInput",
    "ExplanationLog",
    "OnlineExplainer",
    "OnlineExplanationRecord",
    "UnavailableExplainer",
    "explainer_for",
    "explanations_dir",
    "read_explanation_records",
]
