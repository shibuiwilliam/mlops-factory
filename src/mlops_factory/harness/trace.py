"""Bounded harness traces (H05): what happened, as identifiers, codes, digests and counts.

A trace records one piece of Factory work for later diagnosis and for the factory-improvement
loop (docs/design/08-harness-loops.md: failure trace -> harness change -> fixed regression set):

- `ids`: the task, the development loop, the request, the jobs, the contracts (`task` is the task
  definition's digest, the others the case contracts' digests) and the candidates involved;
- `spans`: one per event (development-loop ledger events, jobs, verify evidence, evaluator
  verdicts and stored evaluation reports) with a name, state, code, time, duration, digests
  (`refs`), numbers (`counts`) and identifier-only `items`;
- `failures` and `outcome`: classifications from `harness.failures` (kind and subject).

It never carries raw data: there is no free-text field, and what is kept is allowlisted.

- A span's `name`, `state` and `code` must belong to the known vocabularies (dev-loop event kinds and
  states, job states, verdicts, the codes of the failure table). Anything else is not kept; free text
  in a `reason` (a person's `human-resume` or `abandon` reason) is kept only as its SHA-256 in
  `refs.reason_text`.
- An item is `<prefix>:<parts>` and must fit the grammar of its prefix (`item`): scenario ids,
  statuses, check names, exit codes, node ids under `tests/`, paths under the project's code and
  report directories, and codes from the failure table. A part that does not fit (whitespace, `=`,
  an unknown code, a secret-looking word) is replaced by `#` and the first 12 hex digits of its
  SHA-256; an item that fits no shape is replaced whole. Every `[...]` group is digested wherever it
  appears (an SMS text can be a parametrize id), and secret-looking values are redacted first
  (`obs.log.redact`). The model accepts only items `item` leaves unchanged.
- Command output, logs, row values, labels, prompts and Claude's text are not read at all. Numbers
  are kept as `counts`: the sources put harness numbers there (attempts, exit codes, durations,
  costs, limits), never data values.

A trace is a local, unsigned artifact. Its content address (`write_trace`/`read_trace`) detects
accidental change, not forgery: model-performance counts are never computed from a trace's stored
records. `harness.failures.summarize(..., paths=...)` re-derives verdicts from the report store.

Limits (`build` enforces them and counts what it removed in `dropped`; the model refuses more):
at most `MAX_SPANS` spans (the first `HEAD_SPANS` and the latest ones are kept), per span
`MAX_ITEMS` items of at most `MAX_ITEM_CHARS` characters, `MAX_REFS` refs and `MAX_COUNTS` counts,
`MAX_FAILURES` failures, `MAX_JOBS` jobs, `MAX_CANDIDATES` candidates, `MAX_CONTRACTS` contracts,
and `MAX_TRACE_BYTES` bytes of canonical JSON for the whole trace.

    python -m mlops_factory.harness.trace loop TASK    write the trace of the task's latest loop
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from datetime import UTC, datetime
from functools import cache, partial
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, StringConstraints, model_validator

from mlops_factory.canonical import canonical_bytes, digest_bytes, digest_json, is_digest, sha256_hex
from mlops_factory.contracts.base import (
    OPEN_CASE_ID_PATTERN,
    RESERVED_CASE_IDS,
    Digest,
    FactoryModel,
    Identifier,
    UtcDateTime,
)
from mlops_factory.contracts.case_descriptors import is_case
from mlops_factory.harness.failures import (
    CODE_PATTERN,
    GATE_INFORMATIONAL,
    STOP_RULES,
    Classification,
    Signal,
    UnclassifiedFailure,
    classify,
    classify_gate,
    classify_report,
    codes_of,
    failure_signal,
    gate_code,
    job_signal,
    loop_outcome,
)
from mlops_factory.obs.log import redact
from mlops_factory.paths import FactoryPaths

TRACE_SCHEMA = "factory.harness-trace/v1"
MAX_SPANS = 64
HEAD_SPANS = 8
MAX_ITEMS = 8
MAX_ITEM_CHARS = 160
MAX_REFS = 12
MAX_COUNTS = 12
MAX_FAILURES = 32
MAX_JOBS = 16
MAX_CANDIDATES = 8
MAX_CONTRACTS = 8
MAX_TRACE_BYTES = 64 * 1024

ITEM_PATTERN = r"^[A-Za-z0-9_./:\[\]\-#]+$"
Code = Annotated[str, StringConstraints(pattern=CODE_PATTERN, max_length=80)]
Item = Annotated[str, StringConstraints(pattern=ITEM_PATTERN, max_length=MAX_ITEM_CHARS)]
TaskId = Annotated[str, StringConstraints(pattern=r"^[A-Z][0-9]{2}$")]
LoopId = Annotated[str, StringConstraints(pattern=r"^devloop-[A-Z][0-9]{2}-[0-9]{1,6}$")]

# ----------------------------------------------------------------------------------- vocabularies

LOOP_STATES = (
    "selected",
    "implementing",
    "fast_checks",
    "scenarios",
    "diff_checks",
    "fixing",
    "waiting_human",
    "stopped",
    "done",
    "abandoned",
)
JOB_STATES = ("planned", "reserved", "running", "succeeded", "failed", "cancelled", "lost")
STATES = frozenset({*LOOP_STATES, *JOB_STATES, "pass", "fail", "inconclusive"})
EVENT_KINDS = frozenset(
    {
        # loops.dev / loops.store events of entity `dev_loop`
        "created",
        "transition",
        "claude_started",
        "claude_child",
        "claude_result",
        "checks",
        "evidence",
        "claim_refused",
        "baseline_reset",
        "human_resume",
        "resumed",
        "orphan_stopped",
        "crash_settled",
        # spans of the other sources
        "job",
        "verify",
        "evaluation_gate",
        "report",
        "event",
    }
)
FAILURE_KINDS = frozenset({"fast", "scenario", "diff", "claude"})
PAUSE_REASONS = frozenset(
    {c.removeprefix("pause:") for c in codes_of("dev_loop") if c.startswith("pause:")} | set(STOP_RULES)
)
CLAUDE_ERRORS = codes_of("claude")
GATE_CODES = frozenset(codes_of("evaluation_gate") | set(GATE_INFORMATIONAL) | {"gate_unexplained"})
REFUSAL_CODES = frozenset(codes_of("evaluation_refusal") | {"evidence_unknown", "unrecognized_problem"})
SPAN_CODES = frozenset(
    PAUSE_REASONS
    | FAILURE_KINDS
    | CLAUDE_ERRORS
    | GATE_CODES
    | REFUSAL_CODES
    | codes_of("job")
    | {"fast_checks", "scenarios", "diff_checks"}
)
SCENARIO_STATUSES = frozenset({"pass", "fail", "not_passed", "no_test_ran", "unmatched"})
PROTECTED_GROUPS = frozenset({"evaluator", "acceptance", "prompts", "hooks", "tasks", "harness"})
PATH_ROOTS = (
    "src/",
    "tests/",
    "docs/",
    "contracts/",
    "tasks/",
    "pipelines/",
    "scripts/",
    "prompts/",
    ".claude/",
    ".factory/evidence/",
    ".factory/reports/",
    ".factory/runtime/dev_loop/",
)
TOP_FILES = frozenset(
    {
        "CLAUDE.md",
        "CLAUDE.local.md",
        "README.md",
        "Makefile",
        "pyproject.toml",
        "uv.lock",
        "conftest.py",
        "pytest.ini",
        "tox.ini",
        "setup.cfg",
        ".python-version",
        ".gitignore",
        ".dvcignore",
    }
)
# phrases the development loop puts into failure items (loops.checks / loops.dev): kept as codes
PHRASES = {
    "not passed": "not_passed",
    "no test ran": "no_test_ran",
    "changed outside the allowed paths": "outside_allowed_paths",
    "forbidden bytecode, extension or path-hook file, remove it": "forbidden_file",
    "no passing evidence from this loop's own verify run": "no_own_evidence",
    "protected digest changed": "protected_changed",
}

_HASHED = re.compile(r"^#[0-9a-f]{12}$")
_BRACKETS = re.compile(r"\[[^\[\]]*\]")
_DIGESTED_PARAM = re.compile(r"^\[[0-9a-f]{12}\]$")
_EXIT_PHRASE = re.compile(r"^exit (-?[0-9]{1,4})$")
_EXIT = re.compile(r"^exit_-?[0-9]{1,4}$")
_SCENARIO_ID = re.compile(r"^[A-Z][0-9]{2}-S[0-9]{1,3}$")
_NAME = re.compile(r"^[a-z][a-z0-9_\-]{0,40}$")
_LINT_RULE = re.compile(r"^(?:[A-Z]{1,4}[0-9]{1,4}|syntax)$")
# a type-check rule code: ty's rule names (the longest in ty 1.0.0 has 50 characters) and mypy's error codes
# of traces recorded before I11 (ADR-0078); the development loop cuts a code at 64 characters
_TYPE_RULE = re.compile(r"^[a-z][a-z0-9\-]{1,63}$")
_SEG = r"\.?[A-Za-z0-9_\-]+(?:\.[A-Za-z0-9_\-]+)*"
_PATH = re.compile(rf"^(?:{_SEG}/)*{_SEG}$")
_NODE = re.compile(
    r"^tests/(?:[A-Za-z0-9_\-]+/)*[A-Za-z0-9_\-]+\.py(?:::[A-Za-z_][A-Za-z0-9_]*){1,2}(?:\[[0-9a-f]{12}\])?$"
)
# words that make a part secret-looking even when `redact` does not recognise the value
_SECRETISH = re.compile(
    r"(?i)(passw|secret|token|api[_-]?key|credential|bearer|private[_-]?key|sk-|ghp_|akia)"
)
_SINGLE_COLON = re.compile(r"(?<!:):(?!:)")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_IDENT = re.compile(r"^[a-z0-9][a-z0-9_.:\-]{0,127}$")  # contracts.base.Identifier
_SKIP_NUMBERS = frozenset({"pid", "previous_pid", "create_time", "pid_create_time"})


def _hash(text: str) -> str:
    return "#" + sha256_hex(text.encode("utf-8"))[:12]


@cache
def _operations() -> frozenset[str]:
    from mlops_factory.control.operations import registry

    return frozenset(registry())


Matcher = Callable[[str], bool]


def _vocab(words: Iterable[str]) -> Matcher:
    allowed = frozenset(words)
    return lambda p: p in allowed


_CASE_ID = re.compile(OPEN_CASE_ID_PATTERN)


def _case_shape(part: str) -> bool:
    """The shape of a case id (`OpenCaseId`: the pattern, not a reserved name). A stored item is checked by
    this shape only, so a trace written while a plugin case was registered reads in any process."""
    return bool(_CASE_ID.match(part)) and part not in RESERVED_CASE_IDS


def _rx(rx: re.Pattern[str]) -> Matcher:
    return lambda p: bool(rx.match(p)) and not _SECRETISH.search(p)


def _path(p: str) -> bool:
    ok = p in TOP_FILES or (p.startswith(PATH_ROOTS) and bool(_PATH.match(p)))
    return ok and len(p) <= 140 and not _SECRETISH.search(p)


_node = _rx(_NODE)
_unspecified = _vocab({"unspecified"})
_exit = _rx(_EXIT)
_lint_tail: list[list[Matcher]] = [[_exit], [_unspecified]]
# the type check (kind `ty`, and `mypy`, the contract-v1 word of the same kind): a rule on a path, an exit
# code, or `no_config` (the project has no type-check configuration: a failure, never a skip; I11)
_type_check: list[list[Matcher]] = [
    [_path, _rx(_TYPE_RULE)],
    [lambda p: _exit(p) or p in {"unspecified", "no_config"}],
]
# the shapes each item prefix may take (alternatives by number of parts after the prefix)
SHAPES: dict[str, list[list[Matcher]]] = {
    "scenario": [
        [_vocab({"none", "unspecified"})],
        [_rx(_SCENARIO_ID), _vocab(SCENARIO_STATUSES)],
        [_rx(_SCENARIO_ID), _vocab(SCENARIO_STATUSES), _node],
    ],
    "not_passed": [[_node]],
    "command": [[_rx(_NAME), _exit]],
    "check": [[_rx(_NAME), _exit]],
    "ref": [[_path]],
    "file": [[_path]],
    "protected": [[_vocab(PROTECTED_GROUPS), _path]],
    "protected_changed": [[_path]],
    "outside_allowed_paths": [[_path]],
    "forbidden_file": [[_path]],
    "no_own_evidence": [[]],
    "operation": [[lambda p: p in _operations()]],
    "case": [[_case_shape]],  # the shape of a case id; `item` keeps only a registered one (V10)
    "reason": [[_vocab(GATE_CODES)]],
    "evidence": [[_vocab(REFUSAL_CODES)]],
    "claude": [[_vocab(CLAUDE_ERRORS | {"unspecified"})]],
    "ruff-lint": [[_path, _rx(_LINT_RULE)], *_lint_tail],
    "ruff-format": [[_path], *_lint_tail],
    "ty": _type_check,
    "mypy": _type_check,
    "pytest": _lint_tail,
    "fast": [[_unspecified]],
    "diff": [[_unspecified]],
}
ITEM_PREFIXES = frozenset(SHAPES)


def item(value: object) -> str:
    """The identifier-only form of an item: redacted, every `[...]` digested, each part checked
    against the grammar of the item's prefix (`SHAPES`); a part that does not fit is digested, an
    item that fits no shape is digested whole. Idempotent: `item(item(x)) == item(x)`.

    Writing side: the case of a `case:<id>` item is kept only when it is a case of the case registry of
    this process (the built-ins and the registered plugin cases, V10); any other case-shaped word is
    digested. A stored item is read with `stored_item`, which checks shapes only."""
    out = stored_item(value)
    head, sep, case = out.partition(":")
    if head == "case" and sep and not _HASHED.match(case) and not is_case(case):
        return f"case:{_hash(case)}"
    return out


def stored_item(value: object) -> str:
    """`item` without the registry: the form a stored item must already have (the Span validator). A case
    is checked by its shape only, so the reading process need not have registered it. Idempotent."""
    s = str(redact(str(value))).strip()
    if _HASHED.match(s):
        return s

    def bracket(m: re.Match[str]) -> str:
        g = m.group(0)
        return g if _DIGESTED_PARAM.match(g) else "[" + sha256_hex(g.encode())[:12] + "]"

    s = _BRACKETS.sub(bracket, s)
    parts = [p.strip() for p in _SINGLE_COLON.split(s)]
    prefix = PHRASES.get(parts[0], parts[0])
    rest = [PHRASES.get(p, p) for p in parts[1:]]
    rest = [f"exit_{m.group(1)}" if (m := _EXIT_PHRASE.match(p)) else p for p in rest]
    sized = [sh for sh in SHAPES.get(prefix, []) if len(sh) == len(rest)]
    if not sized:
        return _hash(s)
    # the first alternative every part fits, else the first of that size (its misfits get digested); before
    # the I11 review only the first was tried, so `ruff-format:exit 1` (a path shape first) lost its exit code
    shape = next(
        (sh for sh in sized if all(_HASHED.match(p) or ok(p) for p, ok in zip(rest, sh, strict=True))),
        sized[0],
    )
    kept = [p if (_HASHED.match(p) or ok(p)) else _hash(p) for p, ok in zip(rest, shape, strict=True)]
    out = ":".join([prefix, *kept])
    if not re.match(ITEM_PATTERN, out) or len(out) > MAX_ITEM_CHARS:
        return _hash(s)
    return out


def code(value: object) -> str | None:
    """A code of the span vocabulary, or None."""
    return value if isinstance(value, str) and value in SPAN_CODES else None


def _key(value: object) -> str:
    s = str(value)
    return s if re.match(CODE_PATTERN, s) and len(s) <= 80 else "k" + _hash(s)[1:]


def _digest(value: object) -> str | None:
    if isinstance(value, str):
        if is_digest(value):
            return value
        if _HEX64.match(value):
            return "sha256:" + value
    return None


def _flat(detail: Mapping[str, Any], prefix: str = "", depth: int = 0) -> Iterable[tuple[str, Any]]:
    for k, v in detail.items():
        key = f"{prefix}{k}"
        if isinstance(v, Mapping) and depth < 1:
            yield from _flat(v, key + ".", depth + 1)
        else:
            yield key, v


def _seconds(value: Any) -> float | None:
    if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value) and value >= 0:
        return round(float(value), 3)
    return None


def _at(value: Any) -> datetime | None:
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo is not None else None


# ----------------------------------------------------------------------------------- models


class Span(FactoryModel):
    seq: Annotated[int, Field(ge=0)]
    name: Code
    at: UtcDateTime | None = None
    state: Code | None = None
    code: Code | None = None
    seconds: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    refs: Annotated[dict[Code, Digest], Field(max_length=MAX_REFS)] = {}
    counts: Annotated[
        dict[Code, Annotated[float, Field(allow_inf_nan=False)]], Field(max_length=MAX_COUNTS)
    ] = {}
    items: Annotated[list[Item], Field(max_length=MAX_ITEMS)] = []

    @model_validator(mode="after")
    def _only_the_vocabulary(self) -> Span:
        if self.name not in EVENT_KINDS:
            raise ValueError(f"span name {self.name!r} is not an event kind")
        if self.state is not None and self.state not in STATES:
            raise ValueError(f"span state {self.state!r} is not a known state")
        if self.code is not None and self.code not in SPAN_CODES:
            raise ValueError(f"span code {self.code!r} is not a known code")
        for it in self.items:
            if stored_item(it) != it:
                raise ValueError(f"item {it[:20]!r}... is not in its identifier-only form")
        return self


class TraceIds(FactoryModel):
    task: TaskId | None = None
    loop: LoopId | None = None
    request: Identifier | None = None
    jobs: Annotated[list[Identifier], Field(max_length=MAX_JOBS)] = []
    contracts: Annotated[dict[Code, Digest], Field(max_length=MAX_CONTRACTS)] = {}
    candidates: Annotated[list[Digest], Field(max_length=MAX_CANDIDATES)] = []


class TraceFailure(FactoryModel):
    classification: Classification
    span: Annotated[int, Field(ge=0)] | None = None  # seq of the span it was observed in
    attempt: Annotated[int, Field(ge=0)] | None = None
    signature: Digest | None = None  # the development loop's failure signature
    items: Annotated[int, Field(ge=0)] = 0  # how many identifier items the failure had


class Trace(FactoryModel):
    schema_version: Literal["factory.harness-trace/v1"]
    ids: TraceIds
    spans: Annotated[list[Span], Field(max_length=MAX_SPANS)]
    failures: Annotated[list[TraceFailure], Field(max_length=MAX_FAILURES)] = []
    outcome: Classification | None = None
    dropped: dict[Code, Annotated[int, Field(ge=0)]] = {}
    created_at: UtcDateTime

    @model_validator(mode="after")
    def _bounded(self) -> Trace:
        size = len(canonical_bytes(self.model_dump(mode="python")))
        if size > MAX_TRACE_BYTES:
            raise ValueError(f"trace is {size} bytes > {MAX_TRACE_BYTES}")
        return self


# ----------------------------------------------------------------------------------- building


class TraceBuilder:
    """Collects spans, ids and failures; `build()` applies the limits and returns a `Trace`."""

    def __init__(self, *, task: str | None = None, request: str | None = None) -> None:
        self.ids: dict[str, Any] = {
            "task": task,
            "loop": None,
            "request": request,
            "jobs": [],
            "contracts": {},
            "candidates": [],
        }
        self.spans: list[dict[str, Any]] = []
        self.failures: list[dict[str, Any]] = []
        self.outcome: Classification | None = None
        self.dropped: dict[str, int] = {}

    def _drop(self, what: str, n: int = 1) -> None:
        if n > 0:
            self.dropped[what] = self.dropped.get(what, 0) + n

    def _seq(self) -> int:
        seq: int = (self.spans[-1]["seq"] + 1) if self.spans else 0
        return seq

    def span(
        self,
        name: str,
        *,
        seq: int | None = None,
        at: Any = None,
        state: Any = None,
        code_: Any = None,
        seconds: Any = None,
        refs: Mapping[str, Any] | None = None,
        counts: Mapping[str, Any] | None = None,
        items: Iterable[Any] = (),
    ) -> int:
        """Add one span from loose values: a name, state or code outside the vocabulary, a ref that
        is not a digest or a count that is not a finite number is dropped (and counted); items are
        put in their identifier-only form. Returns the span's seq."""
        s = self._seq() if seq is None else max(int(seq), 0)
        r: dict[str, str] = {}
        for k, v in (refs or {}).items():
            d = _digest(v)
            if d is None:
                self._drop("fields")
            elif len(r) < MAX_REFS:
                r[_key(k)] = d
            else:
                self._drop("refs")
        c: dict[str, float] = {}
        for k, v in (counts or {}).items():
            if isinstance(v, bool):
                v = int(v)
            if not isinstance(v, int | float) or not math.isfinite(v):
                self._drop("fields")
            elif len(c) < MAX_COUNTS:
                c[_key(k)] = round(float(v), 6)
            else:
                self._drop("counts")
        its: list[str] = []
        for x in items:
            if len(its) < MAX_ITEMS:
                its.append(item(x))
            else:
                self._drop("items")
        if state is not None and state not in STATES:
            self._drop("fields")
            state = None
        if code_ is not None and code(code_) is None:
            self._drop("fields")
            code_ = None
        self.spans.append(
            {
                "seq": s,
                "name": name if name in EVENT_KINDS else "event",
                "at": _at(at) if at is not None else None,
                "state": state,
                "code": code_,
                "seconds": _seconds(seconds),
                "refs": r,
                "counts": c,
                "items": its,
            }
        )
        return s

    # -------------------------------------------------------------- ids

    def job_id(self, job_id: str) -> None:
        if job_id in self.ids["jobs"]:
            return
        if len(self.ids["jobs"]) < MAX_JOBS and _IDENT.match(job_id):
            self.ids["jobs"].append(job_id)
        else:
            self._drop("jobs")

    def candidate(self, digest: str) -> TraceBuilder:
        if not is_digest(digest):
            self._drop("candidates")
        elif digest not in self.ids["candidates"]:
            if len(self.ids["candidates"]) < MAX_CANDIDATES:
                self.ids["candidates"].append(digest)
            else:
                self._drop("candidates")
        return self

    def contract(self, kind: str, digest: str) -> TraceBuilder:
        k = _key(kind)
        if not is_digest(digest):
            self._drop("contracts")
        elif k in self.ids["contracts"] or len(self.ids["contracts"]) < MAX_CONTRACTS:
            self.ids["contracts"][k] = digest
        else:
            self._drop("contracts")
        return self

    def _classify(self, fn: Callable[[], Classification | None]) -> Classification | None:
        """A class, or None counted as `dropped.unclassified` (never a guessed class)."""
        try:
            return fn()
        except UnclassifiedFailure:
            self._drop("unclassified")
            return None

    def failure(
        self,
        cls: Classification,
        *,
        span: int | None = None,
        attempt: int | None = None,
        signature: str | None = None,
        items: int = 0,
    ) -> None:
        self.failures.append(
            {
                "classification": cls,
                "span": span,
                "attempt": attempt,
                "signature": signature if signature and is_digest(signature) else None,
                "items": max(int(items), 0),
            }
        )

    # -------------------------------------------------------------- sources

    def job(self, job: Any) -> TraceBuilder:
        """A W01 job (`control.ledger.Job`): id, state, failure class, attempt, exit code, payload digest."""
        self.job_id(str(job.job_id))
        if job.request_id and self.ids["request"] is None and _IDENT.match(str(job.request_id)):
            self.ids["request"] = job.request_id
        result: Mapping[str, Any] = job.result if isinstance(job.result, Mapping) else {}
        raw = result.get("resources")
        resources: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
        seq = self.span(
            "job",
            at=job.ended_at or job.updated_at,
            state=job.state,
            code_=job.failure_class,
            seconds=resources.get("wall_seconds"),
            refs={"payload": job.payload_digest},
            counts={
                "attempt": job.attempt,
                **({"exit_code": job.exit_code} if job.exit_code is not None else {}),
                **{k: v for k, v in resources.items() if k in ("peak_rss_mib", "log_bytes")},
            },
            items=[f"operation:{job.operation}"] + ([f"case:{job.case_id}"] if job.case_id else []),
        )
        cls = self._classify(lambda: classify(sig) if (sig := job_signal(job)) else None)
        if cls is not None:
            self.failure(cls, span=seq)
        return self

    def evaluation(
        self,
        result: Any,
        *,
        candidate: str,
        contracts: Mapping[str, str],
        baseline: str | None = None,
    ) -> TraceBuilder:
        """An in-memory evaluator verdict (a `GateResult`, e.g. a dev-side gate): candidate and
        contract ids, the verdict and its reason codes (never the reasons' text). Its evidence is
        `unverified`; acceptance evidence comes only from a stored report (`report`)."""
        self.candidate(candidate)
        if baseline:
            self.candidate(baseline)
        for kind, digest in contracts.items():
            self.contract(kind, digest)
        codes = [r.split(":", 1)[0].strip() for r in result.reasons]
        cls = classify_gate(result)
        seq = self.span(
            "evaluation_gate",
            state=result.verdict,
            code_=cls.code if cls else None,
            refs={"candidate": candidate, **({"baseline": baseline} if baseline else {})},
            counts={"reasons": len(codes)},
            items=[f"reason:{c}" for c in codes],
        )
        if cls is not None:
            self.failure(cls, span=seq)
        return self

    def report(self, paths: FactoryPaths, digest: str) -> TraceBuilder:
        """A stored evaluation report (`interfaces.evaluation` store): its candidate, baseline and
        evaluation contract ids, verdict and reason codes, and its class derived by
        `failures.classify_report` (G02's `evidence_problems` decides current or stale)."""
        from mlops_factory.interfaces.evaluation import ReportStoreError, load_report

        try:
            rep = load_report(paths, digest)
        except ReportStoreError:
            seq = self.span("report", code_="report_unavailable", refs={"report": digest})
            self.failure(classify(Signal("evaluation_refusal", "report_unavailable")), span=seq)
            return self
        self.candidate(rep.candidate)
        if rep.baseline_candidate:
            self.candidate(rep.baseline_candidate)
        self.contract("evaluation", rep.evaluation_contract)
        cls = classify_report(paths, digest)
        codes = [r.split(":", 1)[0].strip() for r in rep.reasons]
        seq = self.span(
            "report",
            at=rep.created_at,
            state=rep.verdict,
            code_=cls.code if cls else gate_code(rep.verdict, rep.reasons),
            refs={
                "report": digest,
                "candidate": rep.candidate,
                "evaluator": rep.evaluator,
                "predictions": rep.predictions,
                "data_manifest": rep.data_manifest,
                **({"baseline": rep.baseline_candidate} if rep.baseline_candidate else {}),
            },
            counts={"reasons": len(codes), "evidence_problems": len(cls.problems) if cls else 0},
            items=[f"reason:{c}" for c in codes] + [f"evidence:{p}" for p in (cls.problems if cls else [])],
        )
        if cls is not None:
            self.failure(cls, span=seq)
        return self

    def evidence(self, record: Any, *, digest: str | None = None) -> TraceBuilder:
        """An H01 verify evidence record: task, task definition digest, source digest, command exit
        codes and durations, scenario results (never `output_tail` or logs)."""
        if self.ids["task"] is None and re.match(r"^[A-Z][0-9]{2}$", str(record.task)):
            self.ids["task"] = record.task
        if record.task_spec_digest:
            self.contract("task", record.task_spec_digest)
        refs = {"source": record.source_digest, **({"evidence": digest} if digest else {})}
        self.span(
            "verify",
            at=record.ended_at,
            state=record.status,
            seconds=sum(c.duration_seconds for c in record.commands),
            refs=refs,
            counts={
                "commands": len(record.commands),
                "scenarios": len(record.scenarios),
                "scenarios_passed": sum(s.status == "pass" for s in record.scenarios),
            },
            items=[f"command:{c.name}:exit {c.exit_code}" for c in record.commands]
            + [f"scenario:{s.id}:{s.status}" for s in record.scenarios]
            + [f"not passed:{n}" for s in record.scenarios for n in s.not_passed],
        )
        return self

    def loop_events(self, events: Sequence[Mapping[str, Any]]) -> TraceBuilder:
        """Spans from the development loop's ledger events (`events` rows of entity `dev_loop`).

        A `reason` outside the code vocabulary is a person's free text (`human-resume`, `abandon`):
        only its SHA-256 is kept (`refs.reason_text`). Actor names are never kept."""
        for e in events:
            d = e.get("detail") or {}
            if not isinstance(d, Mapping):
                d = {}
            kind = str(e.get("kind", "event"))
            if kind == "created":
                if self.ids["loop"] is None and isinstance(e.get("entity_id"), str):
                    lid = e["entity_id"]
                    self.ids["loop"] = lid if re.match(r"^devloop-[A-Z][0-9]{2}-[0-9]{1,6}$", lid) else None
                if (
                    self.ids["task"] is None
                    and isinstance(d.get("task"), str)
                    and re.match(r"^[A-Z][0-9]{2}$", d["task"])
                ):
                    self.ids["task"] = d["task"]
                if d.get("task_spec_digest"):
                    self.contract("task", str(d["task_spec_digest"]))
            failure = d.get("failure") if isinstance(d.get("failure"), Mapping) else None
            flat = dict(_flat(d))
            refs = {k: v for k, v in flat.items() if _digest(v) is not None}
            counts = {
                k: v
                for k, v in flat.items()
                if isinstance(v, int | float)
                and k not in _SKIP_NUMBERS
                and k.rsplit(".", 1)[-1] not in _SKIP_NUMBERS
            }
            reason = d.get("reason")
            if isinstance(reason, str) and code(reason) is None:
                refs["reason_text"] = digest_bytes(reason.encode("utf-8"))
            candidates = (
                reason,
                (failure or {}).get("kind"),
                d.get("error_class"),
                d.get("step"),
                d.get("decides"),
            )
            code_ = next((c for c in candidates if code(c) is not None), None)
            items: list[str] = []
            if failure:
                items += [str(i) for i in failure.get("items") or []]
            for group, paths in (
                (d.get("groups") or {}).items() if isinstance(d.get("groups"), Mapping) else []
            ):
                items += [f"protected:{group}:{p}" for p in (paths or [])]
            items += [f"file:{p}" for p in d.get("files") or [] if isinstance(p, str)]
            for s in d.get("scenarios") or []:
                if isinstance(s, Mapping):
                    items.append(f"scenario:{s.get('id')}:{s.get('status')}")
            for r in d.get("results") or []:
                if isinstance(r, Mapping) and r.get("applicable"):
                    items.append(f"check:{r.get('name')}:exit {r.get('exit_code')}")
            if isinstance(d.get("ref"), str):
                items.append(f"ref:{d['ref']}")
            seq = self.span(
                kind,
                seq=e.get("seq"),
                at=e.get("ts"),
                state=e.get("to_state"),
                code_=code_,
                seconds=d.get("duration_seconds"),
                refs=refs,
                counts=counts,
                items=items,
            )
            if failure is not None and e.get("to_state") == "fixing":  # the fold's failure records
                cls = self._classify(partial(_failure_class, failure))
            else:
                cls = None
            if cls is not None and failure is not None:
                self.failure(
                    cls,
                    span=seq,
                    attempt=failure.get("attempt") if isinstance(failure.get("attempt"), int) else None,
                    signature=failure.get("signature"),
                    items=len(failure.get("items") or []),
                )
        return self

    def loop(self, led: Any, loop_id: str) -> TraceBuilder:
        """The development loop `loop_id` from the control ledger: its events and its outcome."""
        from mlops_factory.loops import store

        rows = led.conn.execute(
            "SELECT seq, ts, kind, from_state, to_state, entity_id, detail_json FROM events"
            " WHERE entity=? AND entity_id=? ORDER BY seq",
            (store.ENTITY, loop_id),
        ).fetchall()
        self.loop_events([dict(r) | {"detail": json.loads(r["detail_json"])} for r in rows])
        view = store.fold(led, loop_id)
        self.ids["loop"] = loop_id
        self.ids["task"] = self.ids["task"] or view.task_id
        self.outcome = self._classify(lambda: loop_outcome(view))
        return self

    # -------------------------------------------------------------- limits

    def build(self, *, created_at: datetime | None = None) -> Trace:
        """Apply the limits (on copies: building twice gives the same trace) and validate."""
        dropped = dict(self.dropped)

        def drop(what: str, n: int = 1) -> None:
            dropped[what] = dropped.get(what, 0) + n

        spans = [dict(s) for s in sorted(self.spans, key=lambda s: s["seq"])]
        if len(spans) > MAX_SPANS:
            drop("spans", len(spans) - MAX_SPANS)
            spans = spans[:HEAD_SPANS] + spans[len(spans) - (MAX_SPANS - HEAD_SPANS) :]
        failures = self.failures
        if len(failures) > MAX_FAILURES:  # keep the latest ones: they explain where it stopped
            drop("failures", len(failures) - MAX_FAILURES)
            failures = failures[-MAX_FAILURES:]
        at = created_at or datetime.now(UTC)

        def make() -> dict[str, Any]:
            return {
                "schema_version": TRACE_SCHEMA,
                "ids": self.ids,
                "spans": spans,
                "failures": failures,
                "outcome": self.outcome,
                "dropped": dict(sorted(dropped.items())),
                "created_at": at,
            }

        # the byte limit: shed items, then counts, then refs (oldest spans first), then middle spans.
        # Each span's size is computed once and kept up to date (an upper bound: separators and the
        # growing `dropped` counts are covered by the slack); the exact size is checked at the end.
        slack = 512
        base = _size({**make(), "spans": []})
        sizes = [_size(sp) + 1 for sp in spans]
        total = base + sum(sizes)
        for field in ("items", "counts", "refs"):
            for i, sp in enumerate(spans):
                if total + slack <= MAX_TRACE_BYTES:
                    break
                if sp[field]:
                    drop(field, len(sp[field]))
                    sp[field] = [] if field == "items" else {}
                    new_size = _size(sp) + 1
                    total += new_size - sizes[i]
                    sizes[i] = new_size
        while total + slack > MAX_TRACE_BYTES and len(spans) > HEAD_SPANS + 1:
            spans.pop(HEAD_SPANS)
            total -= sizes.pop(HEAD_SPANS)
            drop("spans")
        while _size(make()) > MAX_TRACE_BYTES and len(spans) > HEAD_SPANS + 1:  # exact safety net
            spans.pop(HEAD_SPANS)
            drop("spans")
        return Trace.model_validate(make())


def _failure_class(failure: Mapping[str, Any]) -> Classification:
    return classify(failure_signal(failure))


def _size(body: Mapping[str, Any]) -> int:
    def plain(v: Any) -> Any:
        if isinstance(v, FactoryModel):
            return v.model_dump(mode="python")
        if isinstance(v, Mapping):
            return {k: plain(x) for k, x in v.items()}
        if isinstance(v, list):
            return [plain(x) for x in v]
        return v

    return len(canonical_bytes(plain(dict(body))))


# ----------------------------------------------------------------------------------- storage


def trace_digest(trace: Trace) -> str:
    return digest_json(trace.model_dump(mode="python"))


def write_trace(paths: FactoryPaths, trace: Trace) -> Path:
    """Content-addressed: `.factory/reports/traces/<task or _>/<sha256 hex>.json` (canonical JSON)."""
    digest = trace_digest(trace)
    d = paths.reports / "traces" / (trace.ids.task or "_")
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{digest.removeprefix('sha256:')}.json"
    path.write_bytes(canonical_bytes(trace.model_dump(mode="python")))
    return path


def read_trace(path: Path) -> Trace:
    """Load a written trace; refused if its content no longer matches its name. This detects an
    accidental change, not a forgery (anyone can re-save an edited trace under its new digest)."""
    trace = Trace.model_validate_json(path.read_text(encoding="utf-8"))
    if trace_digest(trace).removeprefix("sha256:") != path.stem:
        raise ValueError(f"{path.name}: the trace does not match its digest")
    return trace


def loop_trace(root: Path, task_id: str) -> Trace | None:
    """The trace of the task's latest development loop (None when it has none)."""
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.loops import store

    paths = FactoryPaths(root)
    if not paths.control_db.exists():
        return None
    with Ledger(paths.control_db) as led:
        view = store.latest(led, task_id)
        if view is None:
            return None
        return TraceBuilder(task=task_id).loop(led, view.loop_id).build()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mlops_factory.harness.trace")
    sub = ap.add_subparsers(dest="cmd", required=True)
    lp = sub.add_parser("loop", help="write the trace of a task's latest development loop")
    lp.add_argument("task")
    args = ap.parse_args(argv)
    from mlops_factory.paths import find_project_root

    if not re.match(r"^[A-Z][0-9]{2}$", args.task):
        print(f"not a task id: {args.task!r}", file=sys.stderr)
        return 64
    root = find_project_root()
    trace = loop_trace(root, args.task)
    if trace is None:
        print(f"{args.task}: no development loop", file=sys.stderr)
        return 1
    path = write_trace(FactoryPaths(root), trace)
    print(path.relative_to(root).as_posix())
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
