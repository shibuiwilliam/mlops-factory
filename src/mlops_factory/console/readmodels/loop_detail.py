"""One experiment loop for the console (Y34, ADR-0077, design 17 section 8.4): per proposal the hypothesis,
what became of it and why the loop stopped, and the loop's parameter search. View only.

Source of truth: the events of the loop in the control ledger (`loops.experiment.store`, entity
`experiment_loop`). The ledger is opened read-only (`mode=ro`, `query_only`) and an authorizer allows only
the columns of `ALLOWED`; the database, its sidecar files and the directories above it must be regular
files and real directories (a link or a pipe is not opened), else the loop is `unreadable` (503), never "no
such loop". The Optuna study database is judged by the search read model's own read-only check.

The events are folded here with the rules of the owner's `store.fold` (a test compares the two on loops the
real controller ran), one event at a time: an event that cannot be read (too long, not UTF-8, not a JSON
object, a wrong type) is counted and refuses only what rests on it. A field that is stored but is not what
its owner writes (`loop_fields`) counts its event too and is named as unreadable where it is shown, never as
"not recorded". What the loop's record can then no
longer establish is said to be so: counts are not measured, a proposal with no recorded outcome is
`unknown` (never "open"), the parameter search is not summarised. The number of events read and of
proposals listed is bounded, and a cut is said.

A hypothesis is untrusted free text. Its sentences are never returned (marker and length only), and of its
machine-readable part a value is returned only when it passes the owner's bounds (`scope.TUNABLES`): a
number inside the range, one of the choices, or the seed of a trial the loop admitted. The detail of a
refusal, the proposer's claim, actors, process ids and paths are not read into the answer.
"""

from __future__ import annotations

import contextlib
import re
import sqlite3
import stat
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, get_args

from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.paths import FactoryPaths

from . import loop_detail_models as lm
from . import loop_fields, search, vocab
from .build import Sources, marker, measured_value, missing_value, refused_measure, utcnow
from .dashboard import ReadModels, StoreUnreadable
from .evaluations_models import METRIC_NAMES
from .models import Measure, Reason
from .quick import when
from .wf_common import as_int, as_number, json_object, literal_words, word_or, word_or_none
from .wf_models import DimensionItem, LoopItem, Optimism, ParamItem, SearchItem

EXPERIMENT = search.EXPERIMENT
PIPELINE = "pipeline_workflow"
LOOP_RX = re.compile(lm.LOOP_ID_PATTERN)
SEED = "train.seed"
MAX_SEED = 99_999  # a longer number in the place of a seed is not shown
MAX_EVENTS = 4000  # events of one loop read at most
MAX_DETAIL_BYTES = 256 * 1024  # a longer stored detail is not read (the event is unreadable)
MAX_TOTAL_BYTES = 16 * 1024 * 1024  # details read for one loop at most
MAX_FIELD_BYTES = 200
MAX_ITERATIONS = 100  # the newest proposals listed
MAX_PARAMS = 16  # parameters or ranges of one hypothesis listed
MAX_CHOICES = 16  # a proposed range with more choices is not listed (it is withheld, with their number)
MAX_NUMBER = loop_fields.MAX_NUMBER  # a metric value beyond this is not a value the console shows
MAX_EFFECT = 1e6  # a predicted minimum effect beyond this is not shown
BUSY_MS = 2000
SIDECARS = ("-journal", "-wal", "-shm")
# the table and the columns of the ledger this reader may read; nothing else can be (see `_authorize`)
ALLOWED: dict[str, tuple[str, ...]] = {
    "events": ("seq", "ts", "entity", "entity_id", "kind", "to_state", "detail_json")
}
ALLOWED_FUNCTIONS = frozenset({"count", "length"})

NOTE_VALUE = "dev value of a loop trial: optimistic after selection, not an acceptance result"
NOTE_CUT = "the loop has more events than were read"
NOTE_BAD = "an event of this loop cannot be read: this number may be incomplete"
NOTE_BOUND = "a stored value outside what the console shows"
NOTE_INVALID = "the proposal holds a value that a hypothesis may not hold"

# event kinds whose loss makes a fact of the loop uncertain
OUTCOME_KINDS = frozenset(
    {
        "trial_admitted",
        "trial_result",
        "trial_failed",
        "decision",
        "proposal_refused",
        "range_admitted",
    }
)
ATTEMPT_KINDS = frozenset(
    {"trial_admitted", "attempt_reserved", "trial_started", "trial_result", "orphan_stopped"}
)
STAGNATION_KINDS = frozenset({"trial_admitted", "trial_failed", "decision"})
SEARCH_KINDS = frozenset(
    {"proposal", "range_admitted", "range_closed", "tuning_trial", "trial_admitted", "observed", "decision"}
)
# every kind `store.fold` reads (a test compares): an event of one of them that cannot be used is counted
FOLDED_KINDS = frozenset(
    {
        "created",
        "transition",
        "observed",
        "claude_started",
        "claude_child",
        "claude_result",
        "proposal",
        "range_admitted",
        "range_closed",
        "tuning_trial",
        "tuning_sync_failed",
        "proposal_refused",
        "claim_refused",
        "trial_admitted",
        "attempt_reserved",
        "trial_started",
        "trial_result",
        "orphan_stopped",
        "trial_failed",
        "decision",
        "resumed",
    }
)
NOT_A_LOOP_KINDS = frozenset({"start_refused"})  # recorded under a request's name before a loop exists

_CASES = frozenset(CASES)
_REFUSALS = literal_words(lm.LoopRefusalCode)
_VERDICTS = literal_words(lm.LoopVerdict)
_OUTCOMES = literal_words(lm.LoopOutcome)
_SOURCES = ("deterministic", "claude", "optuna")
_ACTIONS = ("propose", "stop", "invalid")
_SENTENCES = ("observation", "change", "mechanism", "refute_if")


# ----------------------------------------------------------------------------- the ledger


def _check_files(paths: FactoryPaths) -> None:
    """Raises `StoreUnreadable` unless the ledger is a regular file below real directories, with regular
    sidecar files (SQLite opens an existing one: a pipe would block the reader for ever)."""
    db = paths.control_db
    chain = [paths.factory]
    for part in db.parent.relative_to(paths.factory).parts:
        chain.append(chain[-1] / part)
    try:
        for directory in chain:
            if not stat.S_ISDIR(directory.lstat().st_mode):  # a link is not a directory to `lstat`
                raise StoreUnreadable("a directory of the ledger is not a directory")
        if not stat.S_ISREG(db.lstat().st_mode):
            raise StoreUnreadable("the ledger is not a regular file")
        for suffix in SIDECARS:
            sidecar = db.with_name(db.name + suffix)
            try:
                mode = sidecar.lstat().st_mode
            except FileNotFoundError:
                continue
            if not stat.S_ISREG(mode):
                raise StoreUnreadable("a file beside the ledger is not a regular file")
    except OSError:
        raise StoreUnreadable("the ledger cannot be read") from None


def _authorize(action: int, first: str | None, second: str | None, _db: str | None, _src: str | None) -> int:
    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and str(second).lower() in ALLOWED_FUNCTIONS:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ and first in ALLOWED and (not second or second in ALLOWED[str(first)]):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def _decode(raw: bytes) -> str | bytes:
    """A stored TEXT value; one that is not UTF-8 stays bytes (and is refused where it is used)."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw


@contextmanager
def open_ledger(paths: FactoryPaths) -> Generator[sqlite3.Connection]:
    """A read-only connection restricted to the allowlisted columns; `StoreUnreadable` when it cannot be."""
    _check_files(paths)
    conn: sqlite3.Connection | None = None
    try:
        try:
            conn = sqlite3.connect(
                paths.control_db.resolve().as_uri() + "?mode=ro",
                uri=True,
                timeout=BUSY_MS / 1000,
                check_same_thread=False,
            )
            conn.text_factory = _decode
            conn.execute("PRAGMA query_only=1")
            conn.execute(f"PRAGMA busy_timeout={BUSY_MS}")
            for table, columns in ALLOWED.items():
                have = {str(r[1]) for r in conn.execute(f'PRAGMA table_info("{table}")')}
                if not set(columns) <= have:
                    raise StoreUnreadable("the ledger lacks a table or a column")
            conn.execute("BEGIN")  # every query of one answer reads the same state of the ledger
            conn.set_authorizer(_authorize)
        except sqlite3.Error:
            raise StoreUnreadable("the ledger cannot be read") from None
        yield conn
    finally:
        if conn is not None:
            with contextlib.suppress(sqlite3.Error):
                conn.close()


def _bounded(column: str, limit: int = MAX_FIELD_BYTES) -> str:
    """A column read only up to `limit` bytes; a longer one reads as a blob (refused)."""
    return f"CASE WHEN length(CAST({column} AS BLOB)) > {limit} THEN X'00' ELSE {column} END"


_SELECT = (
    f"SELECT seq, {_bounded('ts')}, {_bounded('kind')}, {_bounded('to_state')},"  # noqa: S608 - this module's SQL
    f" length(CAST(detail_json AS BLOB)), {_bounded('detail_json', MAX_DETAIL_BYTES)} FROM events"
    " WHERE entity = ? AND entity_id = ?"
)


@dataclass(frozen=True)
class Event:
    seq: int
    ts: object
    kind: str | None  # None: the kind cannot be read
    to_state: object
    detail: dict[str, Any] | None  # None: the detail cannot be read


def _event(row: Sequence[Any]) -> Event:
    seq, ts, kind, to_state, _size, detail = row
    return Event(
        int(seq),
        ts,
        kind if isinstance(kind, str) else None,
        to_state,
        json_object(detail) if isinstance(detail, str) else None,
    )


@dataclass(frozen=True)
class Read:
    events: list[Event]
    truncated: bool
    last_ts: object
    last_transition: Event | None  # read apart, so a cut loop still has its latest recorded state


def _read(conn: sqlite3.Connection, loop: str) -> Read:
    args = (EXPERIMENT, loop)
    events: list[Event] = []
    truncated = False
    total = 0
    try:
        cursor = conn.execute(f"{_SELECT} ORDER BY seq LIMIT ?", (*args, MAX_EVENTS + 1))
        for row in cursor:
            total += min(int(row[4] or 0), MAX_DETAIL_BYTES)
            if len(events) >= MAX_EVENTS or total > MAX_TOTAL_BYTES:
                truncated = True
                break
            events.append(_event(row))
        cursor.close()
        last = conn.execute(
            f"SELECT {_bounded('ts')} FROM events WHERE entity = ? AND entity_id = ?"  # noqa: S608
            " ORDER BY seq DESC LIMIT 1",
            args,
        ).fetchone()
        row = (
            conn.execute(f"{_SELECT} AND kind = 'transition' ORDER BY seq DESC LIMIT 1", args).fetchone()
            if truncated
            else None
        )
    except (sqlite3.Error, OverflowError, ValueError, TypeError):
        raise StoreUnreadable("the events of the loop cannot be read") from None
    return Read(events, truncated, None if last is None else last[0], None if row is None else _event(row))


# ----------------------------------------------------------------------------- the fold


@dataclass
class Folded:
    """The loop as its readable events say it is, and what could not be read."""

    view: Any  # `store.ExpView`
    created_readable: bool = True
    proposals: list[dict[str, Any] | None] = field(default_factory=list)
    refused: dict[int, list[str]] = field(default_factory=dict)
    claims: set[int] = field(default_factory=set)
    observed: dict[str, Any] | None = None
    final: dict[str, Any] | None = None
    reason_readable: bool = True
    status_uncertain: bool = False
    bad: set[str | None] = field(default_factory=set)  # the kinds of the events that cannot be used
    bad_count: int = 0
    shifted_from: int | None = None  # proposals from this index on may be numbered wrongly
    truncated: bool = False
    flawed: set[int] = field(default_factory=set)  # used events with a part that cannot be read (their seq)
    loop_flaws: set[str] = field(default_factory=set)  # of the `created` event
    end_flaws: frozenset[str] = frozenset()  # of the latest state transition
    start_flaws: frozenset[str] = frozenset()  # of the measurement of trial 0
    proposal_flaws: dict[int, set[str]] = field(default_factory=dict)  # "<kind>:<field>" by proposal

    @property
    def unreadable_count(self) -> int:
        return self.bad_count + len(self.flawed)

    def proposal_part(self, kind: str) -> bool:
        """Whether any proposal's events of this kind have an unreadable part."""
        return any(name.startswith(kind) for names in self.proposal_flaws.values() for name in names)

    def uncertain(self, kinds: frozenset[str]) -> bool:
        return self.truncated or None in self.bad or bool(self.bad & kinds)


def _index(value: object, low: int = 0) -> int | None:
    return as_int(value, low, 10**6)


def _transition(f: Folded, e: Event) -> bool:
    from mlops_factory.loops.experiment import store

    to = e.to_state
    if not isinstance(to, str) or to not in store.STATES:
        f.status_uncertain = True
        return False
    f.view.state = to
    f.status_uncertain = False
    ends = to in store.PAUSED or to in store.FINAL
    detail = e.detail
    f.view.reason = None if detail is None or not ends else detail.get("reason")
    f.reason_readable = detail is not None or not ends
    f.final = detail if to in store.FINAL else None
    f.end_flaws = frozenset() if detail is None else loop_fields.flaws("transition", detail)
    return detail is not None


def _apply(f: Folded, e: Event) -> bool:
    """One event folded with the owner's rules; False when it cannot be used."""
    from mlops_factory.loops.experiment import store

    view, kind, d = f.view, e.kind, e.detail
    if kind is None:
        f.status_uncertain = True
        if f.shifted_from is None:  # it may have been a proposal: later numbers cannot be trusted
            f.shifted_from = len(f.proposals)
        return False
    if kind == "transition":
        return _transition(f, e)
    if kind == "proposal":  # its place counts also when it cannot be read: later events name it by number
        f.proposals.append(d)
        tuning = None if d is None else d.get("tuning")
        if isinstance(tuning, dict):
            r = _index(tuning.get("range"))
            if r is not None and r in view.ranges:
                view.ranges[r]["points"].append(len(f.proposals) - 1)
        return d is not None
    if kind == "resumed":
        view.resumes += 1
        return d is not None
    if kind not in FOLDED_KINDS or kind == "created":
        return True
    if d is None:
        return False
    if kind == "observed":
        if not isinstance(d.get("metric"), dict):
            return False
        f.observed = d
        view.incumbent = {"trial": 0}
        if 0 in view.trials:
            view.trials[0].decision = {"outcome": "observed"}
    elif kind in ("range_admitted", "range_closed", "tuning_trial", "proposal_refused", "claim_refused"):
        proposal = _index(d.get("proposal"))
        if proposal is None:
            return False
        if kind == "range_admitted":
            if not isinstance(d.get("dimensions"), list):
                return False
            view.ranges[proposal] = {**d, "points": [], "closed": False}
        elif kind == "range_closed":
            if proposal in view.ranges:
                view.ranges[proposal]["closed"] = True
        elif kind == "tuning_trial":
            if not isinstance(d.get("record"), dict):
                return False
            view.tuned[proposal] = dict(d)
        elif kind == "proposal_refused":
            codes = d.get("refusals")
            if not isinstance(codes, list):
                return False
            f.refused[proposal] = list(
                dict.fromkeys(
                    word_or(x.get("code") if isinstance(x, dict) else None, _REFUSALS) for x in codes
                )
            )
        else:
            f.claims.add(proposal)
    elif kind == "trial_admitted":
        n, proposal = _index(d.get("trial")), _index(d.get("proposal"), -1)
        if n is None or proposal is None:
            return False
        view.trials[n] = store.Trial(n=n, proposal=proposal, admitted=dict(d))
    elif kind in ("attempt_reserved", "trial_started", "trial_result", "orphan_stopped"):
        n, attempt = _index(d.get("trial")), _index(d.get("attempt"))
        if n is None or attempt is None or n not in view.trials:
            return False
        trial = view.trials[n]
        trial.attempts.setdefault(attempt, {})[kind] = d
        if kind == "trial_result" and d.get("ok") is True:
            trial.result = dict(d)
    elif kind in ("trial_failed", "decision"):
        n = _index(d.get("trial"))
        if n is None or n not in view.trials:
            return False
        trial = view.trials[n]
        if kind == "trial_failed":
            trial.failed = dict(d)
            if trial.n >= 1:
                view.stagnation += 1
        else:
            outcome = d.get("outcome")
            if outcome not in ("adopted", "kept"):
                return False
            trial.decision = dict(d)
            if outcome == "adopted":
                view.stagnation = 0
                view.incumbent = {"trial": trial.n}
            else:
                view.stagnation += 1
    return True


def _note_flaws(f: Folded, e: Event) -> None:
    """Records the parts of a used event that cannot be read, where the screen shows them."""
    kind, d = e.kind, e.detail
    if kind is None or d is None:
        return
    found = loop_fields.flaws(kind, d)
    if not found:
        return
    f.flawed.add(e.seq)
    if kind == "observed":
        f.start_flaws = found
        return
    proposal: int | None = None
    if kind == "proposal":
        proposal = len(f.proposals) - 1
    elif kind in ("proposal_refused", "tuning_trial", "range_admitted"):
        proposal = _index(d.get("proposal"))
    elif kind in ("decision", "trial_failed", "trial_result"):
        n = _index(d.get("trial"))
        trial = None if n is None else f.view.trials.get(n)
        proposal = None if trial is None else trial.proposal
    if proposal is not None and proposal >= 0:
        f.proposal_flaws.setdefault(proposal, set()).update(f"{kind}:{name}" for name in found)


def fold(loop: str, read: Read) -> Folded | None:
    """The loop of these events; None when they are no loop (a start that was refused), `StoreUnreadable`
    when they are not none but no `created` event can be read among them."""
    from mlops_factory.loops.experiment import store

    events = [e for e in read.events if e.kind not in NOT_A_LOOP_KINDS]
    if not events and not read.truncated:
        return None
    created = next((e for e in events if e.kind == "created"), None)
    if created is None:
        raise StoreUnreadable("the loop's first event cannot be read")
    request, generation = loop.removeprefix("exploop-").rsplit("-", 1)
    detail = created.detail
    case = None if detail is None else word_or_none(detail.get("case"), _CASES)
    view = store.ExpView(loop, request, case or "", int(generation), 0)
    view.created = dict(detail or {})
    f = Folded(view, created_readable=detail is not None, truncated=read.truncated)
    for e in events:
        if e is created:
            if detail is None:
                f.bad.add("created")
                f.bad_count += 1
            else:
                f.loop_flaws = set(loop_fields.flaws("created", detail))
                if f.loop_flaws:
                    f.flawed.add(e.seq)
            continue
        try:
            used = _apply(f, e)
            if used:
                _note_flaws(f, e)
        except Exception:  # noqa: BLE001 - one event that cannot be folded is counted, not the whole loop
            used = False
        if not used:
            f.bad.add(e.kind)
            f.bad_count += 1
    if read.truncated:  # the latest recorded state, read apart from the cut list of events
        if read.last_transition is None:
            f.status_uncertain = True
        else:
            _transition(f, read.last_transition)
    return f


# ----------------------------------------------------------------------------- values


def _number(value: object) -> float | int | None:
    n = as_number(value)
    return n if n is not None and -MAX_NUMBER <= n <= MAX_NUMBER else None


class _Values:
    """Where the measures of one answer come from: the events of the loops."""

    def __init__(self, src: Sources) -> None:
        self.src = src
        self.sid = src.book.rows("events", {"entity": EXPERIMENT})
        src.use([self.sid])


# (the metric name is the first argument of each: the glossary check reads the names from these calls)


def _loop_missing(metric: str, v: _Values, reason: Reason, unit: str, note: str | None = None) -> Measure:
    return missing_value(metric, reason, unit, [v.sid], v.src, note=note)


def _loop_refused(metric: str, v: _Values, unit: str, note: str | None = None) -> Measure:
    return refused_measure(metric, "unreadable", unit, [v.sid], note=note, src=v.src)


def _loop_measured(
    metric: str, v: _Values, value: float | int, unit: str, note: str | None = None
) -> Measure:
    return measured_value(metric, value, unit, [v.sid], v.src, note=note)


def _loop_count(metric: str, v: _Values, n: int, f: Folded, kinds: frozenset[str]) -> Measure:
    """A count of the events: not measured when the loop was cut, refused when one that it counts cannot be
    read (never a smaller number as if it were the number)."""
    if f.truncated:
        return _loop_missing(metric, v, "unavailable", "count", NOTE_CUT)
    if f.uncertain(kinds):
        return _loop_refused(metric, v, "count", NOTE_BAD)
    return _loop_measured(metric, v, n, "count")


def _loop_recorded(
    metric: str,
    v: _Values,
    holder: object,
    key: str,
    absent: Reason,
    note: str | None = NOTE_VALUE,
) -> Measure:
    """The number `holder[key]`: `absent` when there is no holder or no value, refused when the holder or the
    value is not what it must be."""
    unit = "dev_metric"
    if holder is None:
        return _loop_missing(metric, v, absent, unit)
    if not isinstance(holder, dict):
        return _loop_refused(metric, v, unit)
    value = holder.get(key)
    if value is None:
        return _loop_missing(metric, v, "not_recorded" if absent == "not_applicable" else absent, unit)
    n = _number(value)
    if n is None:
        return _loop_refused(metric, v, unit, NOTE_BOUND)
    return _loop_measured(metric, v, n, unit, note)


def _metric_name(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    return value if value in METRIC_NAMES else marker(value)


def _tunables(case: str | None) -> dict[str, Any]:
    from mlops_factory.loops.experiment import scope

    return {} if case is None else scope.tunables(case)


def _model_name(case: str | None, value: object) -> str | None:
    """A model of the loop's case by its directory key or contract id; anything else as its marker."""
    if not isinstance(value, str):
        return None
    known = () if case is None else (*lm.CASE_MODEL_KEYS[case], *vocab.CASE_MODELS[case])
    return value if value in known else marker(value)


def _seed_ok(value: object) -> bool:
    return as_int(value, 0, MAX_SEED) is not None


def judge(table: dict[str, Any], path: str, value: object, *, admitted: bool) -> tuple[Any, str | None]:
    """(the value as the console may show it, None) or (None, why it is withheld). Only the owner's bounds
    admit a value: `Tunable.problem`; the seed only when the loop admitted the change that names it."""
    if path == SEED:
        if admitted and _seed_ok(value):
            return value, None
        return None, "seed_not_admitted"
    tunable = table.get(path)
    if tunable is None:
        return None, "not_tunable"
    try:
        problem = tunable.problem(value)
    except Exception:  # noqa: BLE001 - a value the owner cannot even compare
        return None, "wrong_type"
    if problem is not None:
        return None, "wrong_type" if problem[0] == "wrong_type" else "outside_range"
    if tunable.kind == "choice":
        if not isinstance(value, str):
            return None, "wrong_type"
        return value, None
    return (value, None) if _number(value) is not None else (None, "wrong_type")


def _path_name(table: dict[str, Any], path: str) -> str:
    return path if path in table or path == SEED else marker(path)


def _param(table: dict[str, Any], path: str, value: object, admitted: bool) -> lm.LoopParamItem:
    name = _path_name(table, path)
    try:
        shown, why = judge(table, path, value, admitted=admitted)
        return lm.LoopParamItem(path=name, setting=shown, withheld=why)  # ty: ignore[invalid-argument-type]
    except Exception:  # noqa: BLE001 - one parameter that cannot be shown is withheld alone
        return lm.LoopParamItem(path=name, withheld="wrong_type")


def _range(table: dict[str, Any], path: str, spec: object, admitted: bool) -> lm.LoopRangeItem:
    name = _path_name(table, path)

    def withheld(why: str) -> lm.LoopRangeItem:
        return lm.LoopRangeItem(path=name, withheld=why)  # ty: ignore[invalid-argument-type]

    if not isinstance(spec, dict):
        return withheld("wrong_type")
    tunable = table.get(path)
    if tunable is None and path != SEED:
        return withheld("not_tunable")
    low, high, choices = spec.get("low"), spec.get("high"), spec.get("choices")
    if choices is not None and not isinstance(choices, list):
        return withheld("wrong_type")
    numeric = tunable is not None and tunable.kind != "choice"
    if (numeric and choices is not None) or (not numeric and (low is not None or high is not None)):
        return withheld("wrong_type")
    if choices is not None and len(choices) > MAX_CHOICES:  # (duplicates count: a list is listed or not)
        return lm.LoopRangeItem(path=name, withheld="too_long", choices_not_listed=len(choices))
    try:
        for value in [v for v in (low, high) if v is not None] + list(choices or []):
            _shown, why = judge(table, path, value, admitted=admitted)
            if why is not None:
                return withheld(why)
        return lm.LoopRangeItem(path=name, low=low, high=high, choices=list(choices or []))
    except Exception:  # noqa: BLE001
        return withheld("wrong_type")


def _sentence(part: str, value: object, wrong: str = "invalid") -> lm.LoopSentence:
    """`wrong`: what a stored value that is no text means: a hypothesis may not hold it (`invalid`), or the
    controller, which writes its own note as a text, did not write it (`unreadable`)."""
    if value is None:
        return lm.LoopSentence(part=part, availability="not_recorded")  # ty: ignore[invalid-argument-type]
    if not isinstance(value, str):
        return lm.LoopSentence(part=part, availability=wrong)  # ty: ignore[invalid-argument-type]
    return lm.LoopSentence(
        part=part,  # ty: ignore[invalid-argument-type]
        availability="marked",
        text_digest=marker(value),
        text_length=len(value),
    )


# a part of a hypothesis the screen shows -> where it is stored below `hypothesis`
_HYPOTHESIS_PARTS = (
    ("model_name", "model"),
    ("expected_metric", "expected.metric"),
    ("expected_direction", "expected.direction"),
    ("params", "scope.params"),
    ("ranges", "scope.ranges"),
    ("scope_paths", "scope.paths"),
    ("min_effect", "expected.min_effect"),
)


def _object(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _unreadable_hypothesis(values: _Values) -> lm.LoopHypothesis:
    """Of a proposal whose record cannot be read: every part of its hypothesis cannot be read."""
    return lm.LoopHypothesis(
        availability="unreadable",
        unreadable_fields=list(literal_words(lm.LoopHypothesisField)),  # ty: ignore[invalid-argument-type]
        min_effect=_loop_refused("min_effect", values, "dev_metric"),
    )


def _unreadable_sentences() -> list[lm.LoopSentence]:
    return [
        lm.LoopSentence(part=part, availability="unreadable")  # ty: ignore[invalid-argument-type]
        for part in literal_words(lm.LoopSentencePart)
    ]


def _hypothesis(
    raw: object, action: str | None, case: str | None, admitted: bool, values: _Values
) -> tuple[lm.LoopHypothesis | None, list[lm.LoopSentence]]:
    absent = _loop_missing("min_effect", values, "not_recorded", "dev_metric")
    if raw is None:
        if action != "propose":
            return None, []
        return lm.LoopHypothesis(availability="not_recorded", min_effect=absent), []
    if not isinstance(raw, dict):  # read, and no hypothesis at all
        absent = _loop_missing("min_effect", values, "not_applicable", "dev_metric", NOTE_INVALID)
        every = list(literal_words(lm.LoopHypothesisField))
        return lm.LoopHypothesis(availability="invalid", invalid_fields=every, min_effect=absent), []  # ty: ignore[invalid-argument-type]
    found = loop_fields.hypothesis_invalid(raw)
    invalid = [name for name, path in _HYPOTHESIS_PARTS if loop_fields.under(found, path)]
    sentences = [_sentence(part, raw.get(part)) for part in _SENTENCES]
    expected = _object(raw.get("expected"))
    scope_part = raw.get("scope")
    scope_doc = _object(scope_part)
    params, ranges, paths = (scope_doc.get(k) for k in ("params", "ranges", "paths"))
    table = _tunables(case)
    shown_params: list[lm.LoopParamItem] = []
    shown_ranges: list[lm.LoopRangeItem] = []
    params_more = ranges_more = 0
    if isinstance(params, dict):
        entries = sorted(params.items())
        shown_params = [
            _param(table, str(p), v, admitted)
            if case is not None
            else lm.LoopParamItem(path=marker(str(p)), withheld="case_unknown")
            for p, v in entries[:MAX_PARAMS]
        ]
        params_more = max(0, len(entries) - MAX_PARAMS)
    if isinstance(ranges, dict):
        entries = sorted(ranges.items())
        shown_ranges = [
            _range(table, str(p), v, admitted)
            if case is not None
            else lm.LoopRangeItem(path=marker(str(p)), withheld="case_unknown")
            for p, v in entries[:MAX_PARAMS]
        ]
        ranges_more = max(0, len(entries) - MAX_PARAMS)
    effect = expected.get("min_effect")
    number = None if "min_effect" in invalid else _number(effect)
    too_large = "min_effect" not in invalid and effect is not None and (number is None or number > MAX_EFFECT)
    if "min_effect" in invalid:
        min_effect = _loop_missing("min_effect", values, "not_applicable", "dev_metric", NOTE_INVALID)
    elif too_large:
        min_effect = _loop_missing("min_effect", values, "not_applicable", "dev_metric", NOTE_BOUND)
    elif number is None:
        min_effect = absent
    else:
        min_effect = _loop_measured("min_effect", values, number, "dev_metric")
    named_paths = 0 if paths is None else len(paths) if isinstance(paths, list) else None
    hypothesis = lm.LoopHypothesis(
        availability="invalid" if found else "read",
        invalid_fields=invalid,  # ty: ignore[invalid-argument-type]
        min_effect_withheld=too_large,
        model_name=_model_name(case, raw.get("model")),
        expected_metric=_metric_name(expected.get("metric")),
        expected_direction=word_or_none(expected.get("direction"), loop_fields.EFFECT_DIRECTIONS),  # ty: ignore[invalid-argument-type]
        min_effect=min_effect,
        params=shown_params,
        params_not_listed=params_more,
        ranges=shown_ranges,
        ranges_not_listed=ranges_more,
        scope_paths=None if "scope_paths" in invalid else named_paths,
    )
    return hypothesis, sentences


# ----------------------------------------------------------------------------- one proposal


_VALUE_FIELDS = (
    ("dev_value", "loop_dev_value"),
    ("dev_lower", "loop_dev_lower_bound"),
    ("dev_upper", "loop_dev_upper_bound"),
    ("incumbent_value", "loop_incumbent_value"),
    ("delta", "loop_delta"),
    ("delta_lower", "loop_delta_lower_bound"),
    ("delta_upper", "loop_delta_upper_bound"),
    ("threshold", "loop_adopt_threshold"),
)


def _decision_values(decision: dict[str, Any] | None, absent: Reason, values: _Values) -> dict[str, Measure]:
    if decision is None:
        unit = "dev_metric"
        return {name: _loop_missing(metric, values, absent, unit) for name, metric in _VALUE_FIELDS}
    own, ref, delta = (decision.get(k) for k in ("metric", "incumbent_metric", "delta"))
    gone: Reason = "not_recorded"
    return {
        "dev_value": _loop_recorded("loop_dev_value", values, own, "value", gone),
        "dev_lower": _loop_recorded("loop_dev_lower_bound", values, own, "low", gone),
        "dev_upper": _loop_recorded("loop_dev_upper_bound", values, own, "high", gone),
        "incumbent_value": _loop_recorded("loop_incumbent_value", values, ref, "value", gone),
        "delta": _loop_recorded("loop_delta", values, delta, "value", gone),
        "delta_lower": _loop_recorded("loop_delta_lower_bound", values, delta, "low", gone),
        "delta_upper": _loop_recorded("loop_delta_upper_bound", values, delta, "high", gone),
        # the adoption criterion of the evaluation contract: not a dev value, so not noted as optimistic
        "threshold": _loop_recorded("loop_adopt_threshold", values, decision, "threshold", gone, None),
    }


def _refused_iteration(index: int, values: _Values) -> lm.LoopIteration:
    return lm.LoopIteration(
        proposal=index,
        integrity="unreadable",
        unreadable_fields=list(literal_words(lm.LoopIterationField)),  # ty: ignore[invalid-argument-type]
        progress="unknown",
        hypothesis=_unreadable_hypothesis(values),
        sentences=_unreadable_sentences(),
        attempt_count=_loop_refused("attempts", values, "count"),
        **{name: _loop_refused(metric, values, "dev_metric") for name, metric in _VALUE_FIELDS},  # ty: ignore[invalid-argument-type]
    )


def _workflow_of(event: dict[str, Any] | None) -> str | None:
    link = None if event is None else event.get("workflow")
    found = link.get("workflow_id") if isinstance(link, dict) else None
    return found if isinstance(found, str) and search.WORKFLOW_RX.fullmatch(found) else None


_RUN_RX = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def _workflow_run_of(event: dict[str, Any] | None) -> str | None:
    """The Temporal run id of a trial's workflow link (`trial_link.TrialWorkflow.run_id`), only when the link
    names a workflow of the `temporal` engine and the id is a run id; anything else is not a run."""
    link = None if event is None else event.get("workflow")
    if not isinstance(link, dict) or link.get("engine") not in (None, "temporal"):
        return None
    found = link.get("run_id")
    return found if isinstance(found, str) and _RUN_RX.fullmatch(found) else None


# a fact of a proposal -> the stored fields it is read from ("<event kind>:<field>")
_ITERATION_PARTS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("proposer", "proposal", ("source",)),
    ("action", "proposal", ("action",)),
    ("range_point", "proposal", ("tuning.range",)),
    ("study_trial", "proposal", ("tuning.trial_number",)),
    ("refusal_codes", "proposal_refused", ("refusals",)),
    ("verdict", "decision", ("verdict",)),
    ("metric_name", "decision", ("metric.name",)),
    ("incumbent_trial", "decision", ("incumbent_trial",)),
    ("failure_class", "trial_failed", ("failure_class",)),
    ("study_status", "tuning_trial", ("record.state",)),
    ("workflow", "tuning_trial", ("workflow.workflow_id",)),
)


# the facts of an iteration that are read from the proposal's own record
_PROPOSAL_FIELDS = tuple(name for name, kind, _paths in _ITERATION_PARTS if kind == "proposal")


def _unreadable_parts(found: set[str]) -> list[str]:
    out = []
    for name, kind, paths in _ITERATION_PARTS:
        own = frozenset(f.partition(":")[2] for f in found if f.startswith(kind + ":"))
        if loop_fields.under(own, *paths):
            out.append(name)
    return out


def _iteration(f: Folded, index: int, workflows: set[str], values: _Values) -> lm.LoopIteration:
    view = f.view
    if f.shifted_from is not None and index >= f.shifted_from:
        return _refused_iteration(index, values)
    prop = f.proposals[index]
    case = view.case or None
    unreadable = _unreadable_parts(f.proposal_flaws.get(index, set()))
    source = action = None
    if prop is not None:
        raw_source, raw_action = prop.get("source"), prop.get("action")
        source = None if not isinstance(raw_source, str) else word_or(raw_source, _SOURCES)
        # a point the study drew is a proposal to run it (the controller records `propose`)
        action = None if not isinstance(raw_action, str) else word_or(raw_action, _ACTIONS)
    trial = next((t for t in view.trials.values() if t.n >= 1 and t.proposal == index), None)
    uncertain = f.uncertain(OUTCOME_KINDS)
    decision = None if trial is None else trial.decision
    if index in f.refused:
        progress = "refused"
    elif index in view.ranges:
        progress = "range_admitted"
    elif trial is not None and decision is not None:
        progress = str(decision["outcome"])
    elif trial is not None and trial.failed is not None:
        progress = "failed"
    elif trial is None and action == "stop":  # a request to stop is never checked into a trial or refused
        progress = "proposer_stop"
    elif uncertain or "action" in unreadable:  # (an action that cannot be read may have been a stop)
        progress = "unknown"
    elif trial is not None:
        progress = "open"
    else:
        progress = "not_checked"
    if progress == "unknown" and trial is not None and decision is None:
        # the metric is named by the decision, which may be in an event that cannot be read
        own = {*unreadable, "metric_name"}
        unreadable = [name for name in literal_words(lm.LoopIterationField) if name in own]
    absent: Reason = (
        "unavailable"
        if progress == "unknown"
        else "not_recorded"
        if progress in ("open", "not_checked")
        else "not_applicable"
    )
    hypothesis: lm.LoopHypothesis | None
    if prop is None:  # the proposal's own record cannot be read: nothing of it is "not recorded"
        hypothesis, sentences = _unreadable_hypothesis(values), _unreadable_sentences()
        own = {*unreadable, *_PROPOSAL_FIELDS}
        unreadable = [name for name in literal_words(lm.LoopIterationField) if name in own]
    else:
        hypothesis, sentences = _hypothesis(
            prop.get("hypothesis"), action, case, trial is not None or index in view.ranges, values
        )
        if prop.get("reason") not in (None, ""):
            sentences = [*sentences, _sentence("proposer_note", prop.get("reason"), "unreadable")]
    if trial is None:
        attempts = _loop_missing(
            "attempts", values, "unavailable" if uncertain else "not_applicable", "count"
        )
    else:
        attempts = _loop_count("attempts", values, trial.attempt, f, ATTEMPT_KINDS)
    tuning = None if prop is None else prop.get("tuning")
    tuned = view.tuned.get(index)
    record = None if tuned is None else tuned.get("record")
    info = view.ranges.get(index)
    metric = None if decision is None else decision.get("metric")
    workflow = _workflow_of(tuned)
    return lm.LoopIteration(
        proposal=index,
        integrity="ok" if prop is not None else "unreadable",
        proposer=source,  # ty: ignore[invalid-argument-type]
        action=action,  # ty: ignore[invalid-argument-type]
        progress=progress,  # ty: ignore[invalid-argument-type]
        refusal_codes=f.refused.get(index, []),  # ty: ignore[invalid-argument-type]
        claim_differs=True
        if index in f.claims
        else None
        if f.uncertain(frozenset({"claim_refused"}))
        else False,
        hypothesis=hypothesis,
        sentences=sentences,
        loop_trial=None if trial is None else trial.n,
        attempt_count=attempts,
        verdict=None if decision is None else word_or_none(decision.get("verdict"), _VERDICTS),  # ty: ignore[invalid-argument-type]
        failure_class=None  # ty: ignore[invalid-argument-type]
        if trial is None or trial.failed is None or not isinstance(trial.failed.get("failure_class"), str)
        else word_or(trial.failed.get("failure_class"), search._TRIAL_REASONS),
        metric_name=_metric_name(metric.get("name")) if isinstance(metric, dict) else None,
        incumbent_trial=None if decision is None else _index(decision.get("incumbent_trial")),
        range_proposal=_index(tuning.get("range")) if isinstance(tuning, dict) else None,
        # a point or a closing that cannot be read: the count and the openness of the range are not known
        range_points=None
        if info is None or f.uncertain(frozenset({"proposal"})) or f.proposal_part("proposal:tuning")
        else len(info["points"]),
        range_closed=None
        if info is None or (not info["closed"] and f.uncertain(frozenset({"range_closed"})))
        else bool(info["closed"]),
        study_trial=_index(tuning.get("trial_number")) if isinstance(tuning, dict) else None,
        study_status=None  # ty: ignore[invalid-argument-type]
        if not isinstance(record, dict) or "study_status" in unreadable
        else word_or(record.get("state"), search._TRIAL_STATUS, "not_recorded"),
        unreadable_fields=unreadable,  # ty: ignore[invalid-argument-type]
        workflow_id=workflow,
        workflow_run_id=None if workflow is None else _workflow_run_of(tuned),
        workflow_recorded=workflow in workflows,
        **_decision_values(decision, absent, values),
    )


def _start(f: Folded, values: _Values) -> lm.LoopStart:
    metric = None if f.observed is None else f.observed.get("metric")
    if isinstance(metric, dict):
        availability = "recorded"
        absent: Reason = "not_recorded"
    elif f.uncertain(frozenset({"observed"})):
        availability, absent = "unreadable", "unavailable"
    else:
        availability, absent = "not_recorded", "not_recorded"
    rows = None if not isinstance(metric, dict) else metric.get("rows")
    # the name of the metric is in the same record as the values: unreadable with it, never "not recorded"
    unnamed = availability == "unreadable" or loop_fields.under(f.start_flaws, "metric.name")
    return lm.LoopStart(
        availability=availability,
        unreadable_fields=["metric_name"] if unnamed else [],
        metric_name=_metric_name(metric.get("name")) if isinstance(metric, dict) else None,
        dev_value=_loop_recorded("loop_dev_value", values, metric, "value", absent),
        dev_lower=_loop_recorded("loop_dev_lower_bound", values, metric, "low", absent),
        dev_upper=_loop_recorded("loop_dev_upper_bound", values, metric, "high", absent),
        row_count=_loop_missing("loop_dev_row_count", values, absent, "count")
        if rows is None
        else _loop_refused("loop_dev_row_count", values, "count", NOTE_BOUND)
        if as_int(rows, 0, 10**12) is None
        else _loop_measured("loop_dev_row_count", values, int(rows), "count"),
    )


# ----------------------------------------------------------------------------- the search of the loop


def _bounded_search(item: SearchItem, case: str | None) -> tuple[SearchItem, int, int]:
    """The search as this screen may show it: every parameter value, range and seed outside the owner's
    bounds listed as withheld. Returns it with the number of values withheld and the number of parameters
    and dimensions that the list bounds cut off."""
    table = _tunables(case)
    withheld = 0
    cut = 0
    seed, seed_withheld = item.seed, False
    if seed is not None and not _seed_ok(seed):  # a long number in the place of a seed is not shown
        seed, seed_withheld = None, True
        withheld += 1
    trials = []
    for trial in item.trials:
        params: list[ParamItem] = []
        for p in trial.params:
            why = p.withheld
            if why is None:  # a name the search card writes out: only a value inside its bounds is shown
                why = judge(table, p.path, p.setting, admitted=True)[1]  # type: ignore[assignment]
            if why is not None:
                withheld += 1
                p = ParamItem(path=p.path, withheld=why)  # ty: ignore[invalid-argument-type]
            params.append(p)
        cut += trial.params_not_listed
        trials.append(trial.model_copy(update={"params": params}))
    ranges = []
    for r in item.ranges:
        dims: list[DimensionItem] = []
        for d in r.dimensions:
            why = d.withheld
            if why is None:
                spec: dict[str, Any] = {}
                if d.low is not None:
                    spec["low"] = d.low
                if d.high is not None:
                    spec["high"] = d.high
                if d.choices:
                    spec["choices"] = list(d.choices)
                why = _range(table, d.path, spec, True).withheld
            if why is not None:
                withheld += 1
                d = DimensionItem(
                    path=d.path, kind=d.kind, withheld=why, choices_not_listed=d.choices_not_listed
                )
            dims.append(d)
        cut += r.dimensions_not_listed
        ranges.append(r.model_copy(update={"dimensions": dims}))
    update = {"trials": trials, "ranges": ranges, "seed": seed, "seed_withheld": seed_withheld}
    return item.model_copy(update=update), withheld, cut


def _search(f: Folded, paths: FactoryPaths, src: Sources) -> tuple[str, SearchItem | None, int, int]:
    """(what can be said of the loop's search, its card, values withheld, items cut)."""
    searched = search._searched(f.view.created) if f.created_readable else None
    if searched is None:
        return "unknown", None, 0, 0
    if not searched:
        return "not_a_search", None, 0, 0
    # a point that cannot be placed in its range would be missing from the range's count
    if f.uncertain(SEARCH_KINDS) or f.shifted_from is not None or f.proposal_part("proposal:tuning"):
        return "incomplete", None, 0, 0
    try:
        found = search._search_item(f.view, paths, src)
        item, withheld, cut = _bounded_search(found, f.view.case or None)
    except Exception:  # noqa: BLE001 - a search that cannot be summarised; the proposals are still shown
        return "unreadable", None, 0, 0
    return "read", item, withheld, cut


# ----------------------------------------------------------------------------- the loop


def _recorded_workflows(conn: sqlite3.Connection, ids: list[str]) -> set[str]:
    """The workflows among `ids` that have events (only those get a link); `StoreUnreadable` when they cannot
    be looked up (a workflow is never said to be absent because the read failed)."""
    if not ids:
        return set()
    marks = ",".join("?" for _ in ids)
    try:
        rows = conn.execute(
            f"SELECT entity_id FROM events WHERE entity = ? AND entity_id IN ({marks})",  # noqa: S608
            [PIPELINE, *ids],
        )
        return {r[0] for r in rows if isinstance(r[0], str)}
    except sqlite3.Error:
        raise StoreUnreadable("the workflows of the loop cannot be looked up") from None


def _time(value: object) -> tuple[datetime | None, bool]:
    shown = when(value)
    return shown, value is not None and shown is None


# facts of the loop -> the field of the `created` event
_LOOP_PARTS = (
    ("case", "case"),
    ("model_name", "model"),
    ("proposer", "proposer"),
    ("primary_metric", "primary_metric"),
    ("metric_direction", "metric_direction"),
    ("search_setting", "tuning.enabled"),
)
_RESULT_PARTS = (("outcome", "outcome"), ("best_trial", "best_trial"))  # of a final transition


def _stop(f: Folded, status: str) -> tuple[str, str | None]:
    from mlops_factory.loops.experiment import store

    if status == "unreadable":
        return "unreadable", None
    if status not in store.PAUSED and status not in store.FINAL:
        return "not_stopped", None
    if not f.reason_readable or loop_fields.under(f.end_flaws, "reason"):
        return "unreadable", None
    reason = search._stop_reason(f.view)
    return ("not_recorded" if reason is None else "recorded"), reason


def loop_detail(rm: ReadModels, loop: str) -> lm.LoopDetailResponse | None:
    """One experiment loop. None (404): the ledger was read and holds no loop of this id. Raises
    `StoreUnreadable` (503) when the ledger or the loop's first event cannot be read."""
    from mlops_factory.loops.experiment import store

    if LOOP_RX.fullmatch(loop) is None or len(loop) > lm.MAX_LOOP_ID:
        return None
    paths = rm.paths
    with open_ledger(paths) as conn:
        read = _read(conn, loop)
        f = fold(loop, read)
        if f is None:
            return None
        count = len(f.proposals)
        listed = range(max(0, count - MAX_ITERATIONS), count)
        named = [_workflow_of(f.view.tuned.get(i)) for i in listed]
        workflows = _recorded_workflows(conn, sorted({w for w in named if w is not None}))
    src = Sources()
    values = _Values(src)
    view = f.view
    case = view.case or None
    created = view.created
    first = next((e.ts for e in read.events if e.kind == "created"), None)
    created_at, first_bad = _time(first)
    updated_at, last_bad = _time(read.last_ts)
    status = "unreadable" if f.status_uncertain or view.state not in store.STATES else view.state
    stop_state, reason = _stop(f, status)
    stagnation_known = not f.uncertain(STAGNATION_KINDS | {"observed"})
    incumbent = _index((view.incumbent or {}).get("trial")) if stagnation_known else None
    summary = LoopItem(
        loop_id=loop,
        kind="experiment",
        integrity="ok" if f.created_readable else "unreadable",
        case=case,
        status=status,
        stop_reason=reason,  # ty: ignore[invalid-argument-type]
        stop_state=stop_state,  # ty: ignore[invalid-argument-type]
        created_at=created_at,
        updated_at=updated_at,
        trials=_loop_count("trials", values, view.trial_count, f, frozenset({"trial_admitted"})),
        hypotheses=_loop_count("hypotheses", values, count, f, frozenset()),
        attempts=_loop_count(
            "attempts", values, sum(t.attempt for t in view.trials.values()), f, ATTEMPT_KINDS
        ),
        fixes=_loop_missing("fixes", values, "not_applicable", "count"),
        stagnation=_loop_count("stagnation", values, view.stagnation, f, STAGNATION_KINDS),
        resumes=_loop_count("resumes", values, view.resumes, f, frozenset()),
        incumbent_trial=incumbent,
        incumbent_unreadable=not stagnation_known,
        searched=search._searched(created) if f.created_readable else None,
        source_ids=[values.sid],
    )
    search_state, item, withheld, cut = _search(f, paths, src)
    if item is not None:  # the card says of the loop's state and stop what the facts above say
        update = {"status": status, "stop_reason": reason, "stop_state": stop_state}
        item = item.model_copy(update=update)
    iterations = []
    for index in listed:
        try:
            iterations.append(_iteration(f, index, workflows, values))
        except Exception:  # noqa: BLE001 - one proposal that cannot be shown is refused, not the page
            iterations.append(_refused_iteration(index, values))
    final = f.final if status in store.FINAL else None
    outcome = None if final is None else final.get("outcome")
    unreadable = [name for name, path in _LOOP_PARTS if loop_fields.under(frozenset(f.loop_flaws), path)]
    ended = status in store.PAUSED or status in store.FINAL
    if ended and loop_fields.under(f.end_flaws, "reason"):
        unreadable.append("stop_reason")
    if final is not None:
        unreadable += [name for name, path in _RESULT_PARTS if loop_fields.under(f.end_flaws, path)]
    return lm.LoopDetailResponse(
        generated_at=utcnow(),
        sources=src.items(),
        loop_id=loop,
        integrity="ok" if f.created_readable else "unreadable",
        unreadable_fields=unreadable,  # ty: ignore[invalid-argument-type]
        summary=summary,
        case=case,
        model_name=_model_name(case, created.get("model")),
        proposer=None  # ty: ignore[invalid-argument-type]
        if not isinstance(created.get("proposer"), str)
        else word_or(created.get("proposer"), ("deterministic", "claude")),
        primary_metric=_metric_name(created.get("primary_metric")),
        metric_direction=word_or_none(created.get("metric_direction"), search._DIRECTIONS),  # ty: ignore[invalid-argument-type]
        stop_state=stop_state,  # ty: ignore[invalid-argument-type]
        outcome=None if not isinstance(outcome, str) else word_or(outcome, _OUTCOMES),  # ty: ignore[invalid-argument-type]
        best_trial=None if final is None else _index(final.get("best_trial")),
        time_refused=first_bad or last_bad,
        unreadable_events=_loop_missing("unreadable_events", values, "unavailable", "count", NOTE_CUT)
        if f.truncated
        else _loop_measured("unreadable_events", values, f.unreadable_count, "count"),
        events_truncated=f.truncated,
        start=_start(f, values),
        iteration_count=_loop_count("iteration_count", values, count, f, frozenset()),
        iterations=iterations,
        iterations_not_listed=count - len(listed),
        search_state=search_state,  # ty: ignore[invalid-argument-type]
        search=item,
        withheld_values=_loop_measured("withheld_values", values, withheld, "count")
        if item is not None
        else _loop_missing("withheld_values", values, "not_applicable", "count"),
        not_listed_values=_loop_measured("not_listed_values", values, cut, "count")
        if item is not None
        else _loop_missing("not_listed_values", values, "not_applicable", "count"),
        optimism_notice=get_args(Optimism)[0],
    )


__all__ = ["ALLOWED", "fold", "judge", "loop_detail", "open_ledger"]
