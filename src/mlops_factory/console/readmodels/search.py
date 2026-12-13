"""The parameter search and the loops (Y05): study, ranges, trials, best and adopted trials, stop reasons.

Source of truth: the control ledger. A search is an experiment loop whose `created` event enables tuning;
its trials are the loop's `tuning_trial` events (the study's typed record of each trial), folded by the
loop's own `store.fold` over a read-only connection. The Optuna study database
(`.factory/tuning/<case>.db`) is only a working store: it is never opened with Optuna here (opening a
study can create tables and write) and never unpickled; it is checked read-only with the same rules the
search applies (SQLite header, integrity, an Optuna study, no binary value, no pickle header) and its
study and trial counts are read with plain SQL.

Every dev value shown here is the dev primary metric of a trial a search selected from: optimistic once
a best trial is picked. No acceptance (holdout) value is read, and no field could hold one.
"""

from __future__ import annotations

import contextlib
import re
import sqlite3
import stat
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, get_args

from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.paths import FactoryPaths

from . import loop_fields
from .build import Sources, marker, measured_value, missing_value, refused_measure, utcnow
from .dashboard import ReadModels
from .ledger import LedgerReader, open_reader
from .models import Measure
from .scope import scope_of, select
from .vocab import CASE_RECORD_NAMES, NAME_PATTERN, case_names, case_word
from .wf_common import (
    SQLITE_MAGIC,
    as_int,
    as_number,
    as_time,
    count_of,
    json_object,
    literal_words,
    open_sqlite_ro,
    query,
    shaped,
    shaped_or_none,
    word_or,
    word_or_none,
)
from .wf_models import (
    PARAM_CHOICES,
    DimensionItem,
    Direction,
    LoopItem,
    LoopQuery,
    LoopReason,
    LoopsResponse,
    LoopStatus,
    Optimism,
    ParamItem,
    RangeItem,
    SearchesResponse,
    SearchItem,
    SearchQuery,
    StudyDb,
    StudyInfo,
    StudyRefusal,
    TrialItem,
    TrialReason,
    TrialStatus,
)

EXPERIMENT = "experiment_loop"
DEV = "dev_loop"
MAX_TRIALS_SHOWN = 100
MAX_DIMENSIONS = 16  # parameters of a trial, dimensions of a range and choices of a dimension listed
MAX_RANGES = 100  # the newest search ranges listed
SEED_PATH = "train.seed"  # no tunable parameter, and the one other name that is written out
MAX_STUDY_BYTES = 16 * 1024 * 1024  # a larger study database is not scanned (`too_large`), only reported
STUDY_SIDECARS = ("-journal", "-wal", "-shm")
UNREADABLE = "the table or the ledger cannot be read"
OPTIMISM_NOTE = "dev value of a search trial: optimistic after selection, not an acceptance result"
PICKLE_HEADERS = tuple(bytes([0x80, p]) for p in range(2, 6))
PARAM_PATH_RX = re.compile(r"train(?:\.[A-Za-z0-9_]{1,32}){1,3}")
DIGEST_RX = re.compile(r"sha256:[0-9a-f]{64}")
EXP_LOOP_RX = re.compile(rf"exploop-{NAME_PATTERN}-[0-9]{{1,4}}")
DEV_LOOP_RX = re.compile(r"devloop-[A-Z][0-9]{2}-[0-9]{1,4}")
WORKFLOW_RX = loop_fields.WORKFLOW_RX
_CASES = frozenset(CASES)
_STATUSES = frozenset(literal_words(LoopStatus)) - {"unreadable"}
_LOOP_REASONS = literal_words(LoopReason)
_TRIAL_STATUS = tuple(w for w in literal_words(TrialStatus) if w != "not_recorded")
_TRIAL_REASONS = literal_words(TrialReason)
_DIRECTIONS = literal_words(Direction)
_STUDY_REFUSALS = literal_words(StudyRefusal)
_KINDS = ("int", "float", "choice")


def _ledger(led: LedgerReader) -> Any:
    """What the loops' own `fold` needs of a ledger: a connection (read-only here)."""
    return SimpleNamespace(conn=led.conn)


# ----------------------------------------------------------------------------- the study database


_STUDY_CACHE: dict[tuple[str, int, int], tuple[StudyDb, str | None, int | None, int | None]] = {}


def _scan_study(db: Path) -> tuple[StudyDb, str | None, int | None, int | None]:
    """(state, refusal code, studies, trials) of a study database, opened read-only."""
    with open_sqlite_ro(db) as conn:
        if conn is None:
            with db.open("rb") as fh:
                head = fh.read(len(SQLITE_MAGIC))
            return (
                ("refused", "corrupt_db", None, None)
                if head != SQLITE_MAGIC
                else ("unreadable", None, None, None)
            )
        try:
            if [r[0] for r in conn.execute("PRAGMA integrity_check")] != ["ok"]:
                return "refused", "corrupt_db", None, None
            tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
            if tables and "studies" not in tables:
                return "refused", "not_a_study_db", None, None
            for table in tables:
                if re.fullmatch(r"[A-Za-z0-9_]+", table) is None:
                    return "refused", "not_a_study_db", None, None
                for row in conn.execute(f'SELECT * FROM "{table}"'):  # noqa: S608 - name checked above
                    for value in row:
                        if isinstance(value, bytes):  # the schema stores numbers and JSON only
                            code = "pickle_in_db" if value.startswith(PICKLE_HEADERS) else "binary_in_db"
                            return "refused", code, None, None
                        if isinstance(value, str) and (
                            value.encode("utf-8", "ignore").startswith(PICKLE_HEADERS)
                            or value.encode("latin-1", "ignore").startswith(PICKLE_HEADERS)
                        ):
                            return "refused", "pickle_in_db", None, None
            studies = conn.execute("SELECT COUNT(*) FROM studies").fetchone()[0] if "studies" in tables else 0
            trials = conn.execute("SELECT COUNT(*) FROM trials").fetchone()[0] if "trials" in tables else 0
            return "present", None, int(studies), int(trials)
        except sqlite3.Error:
            return "unreadable", None, None, None


def inspect_study_db(paths: FactoryPaths, case: str) -> tuple[StudyDb, str | None, int | None, int | None]:
    """The state of the case's study database. It is opened read-only (an Optuna study is journal-mode, so not
    even a sidecar is made; a WAL database would get SQLite's own `-wal`/`-shm` for any reader); a result is
    cached by (path, mtime, size) so a poll does not scan an unchanged file again. It is opened only below
    real directories and with regular sidecar files (SQLite opens an existing one: a pipe would block the
    reader); `missing` means there is no such file, never that it cannot be reached."""
    directory = paths.factory / "tuning"
    db = directory / f"{case}.db"
    sidecars = [db.with_name(db.name + s) for s in STUDY_SIDECARS]
    chain = [paths.factory, directory, db, db.with_name(db.name + ".lock"), *sidecars]
    # `?`, `#` and `%` in the project path are safe here: the file is opened by a percent-encoded `file:` URI
    # (the search refuses them because it builds an SQLAlchemy URL; this check never does)
    if any(p.is_symlink() for p in chain):
        return "refused", "symlink_in_path", None, None
    try:
        for parent in (paths.factory, directory):
            if not stat.S_ISDIR(parent.lstat().st_mode):
                return "unreadable", None, None, None
        st = db.lstat()
    except FileNotFoundError:
        return "missing", None, None, None
    except OSError:
        return "unreadable", None, None, None
    if not stat.S_ISREG(st.st_mode):
        return "unreadable", None, None, None
    for sidecar in sidecars:
        try:
            if not stat.S_ISREG(sidecar.lstat().st_mode):
                return "unreadable", None, None, None
        except FileNotFoundError:
            continue
        except OSError:
            return "unreadable", None, None, None
    if st.st_size > MAX_STUDY_BYTES:
        return "too_large", None, None, None
    if st.st_size == 0:
        return "present", None, 0, 0
    key = (str(db), st.st_mtime_ns, st.st_size)
    hit = _STUDY_CACHE.get(key)
    if hit is None:
        if len(_STUDY_CACHE) > 64:
            _STUDY_CACHE.clear()
        hit = _STUDY_CACHE[key] = _scan_study(db)
    return hit


def _study_info(paths: FactoryPaths, case: str | None, sid: str, src: Sources) -> StudyInfo:
    if case not in _CASES:
        state: Any = ("unreadable", None, None, None)
    else:
        state = inspect_study_db(paths, str(case))
    db, refusal, studies, trials = state
    why: Any = "unavailable" if db in ("missing", "unreadable", "too_large") else "not_measured"
    if db == "refused":
        return StudyInfo(
            db=db,
            refusal=word_or_none(refusal, _STUDY_REFUSALS),  # ty: ignore[invalid-argument-type]
            studies=refused_measure("studies", "unreadable", "count", [sid], src=src),
            db_trials=refused_measure("db_trials", "unreadable", "count", [sid], src=src),
        )
    return StudyInfo(
        db=db,
        studies=missing_value("studies", why, "count", [sid], src)
        if studies is None
        else measured_value("studies", studies, "count", [sid], src),
        db_trials=missing_value("db_trials", why, "count", [sid], src)
        if trials is None
        else measured_value("db_trials", trials, "count", [sid], src),
    )


# ----------------------------------------------------------------------------- values


def _param_value(v: object) -> int | float | bool | str | None:
    if isinstance(v, bool):
        return v
    if loop_fields.number(v):
        return as_number(v)
    if isinstance(v, str):
        return v if v in PARAM_CHOICES else marker(v)
    return None


def _tunable_table(case: object) -> dict[str, Any] | None:
    """The tunable parameters of the case; None when the case is not known."""
    from mlops_factory.loops.experiment import scope

    return scope.tunables(case) if isinstance(case, str) and case in _CASES else None


def _name(path: object, table: dict[str, Any] | None) -> tuple[str, str | None]:
    """(the parameter's name as shown, why nothing of it is shown): only the name of a tunable parameter of
    the loop's case, and the seed's, is written out; any other name is free text and shown as its marker."""
    text = str(path)
    if table is not None and (text in table or text == SEED_PATH):
        return text, None
    return marker(text), "case_unknown" if table is None else "not_tunable"


def _params(raw: object, table: dict[str, Any] | None) -> tuple[list[ParamItem], int]:
    """(the parameters of a trial, how many are not listed): a value that cannot be shown stays listed as
    withheld, never dropped."""
    out: list[ParamItem] = []
    if not isinstance(raw, dict):
        return out, 0
    for path, value in list(raw.items())[:MAX_DIMENSIONS]:
        name, why = _name(path, table)
        shown = None if why is not None else _param_value(value)
        if why is None and shown is None:  # a finite number past the display bound is outside every range
            why = "outside_range" if as_number(value) is not None else "unreadable"
        out.append(ParamItem(path=name, setting=shown, withheld=why))  # ty: ignore[invalid-argument-type]
    return out, max(0, len(raw) - MAX_DIMENSIONS)


def _dimension(d: object, table: dict[str, Any] | None) -> DimensionItem:
    raw = d if isinstance(d, dict) else {}
    path, why = _name(raw.get("path"), table)
    if not loop_fields.dimension_ok(d):
        return DimensionItem(path=path, withheld="unreadable")
    choices = raw.get("choices") or []
    cut = len(choices) if len(choices) > MAX_DIMENSIONS else 0
    if why is None and cut:
        why = "too_long"
    shown = [] if why is not None else [_param_value(c) for c in choices]
    if any(c is None for c in shown):  # a choice that cannot be shown withholds the whole dimension
        large = all(s is not None or as_number(c) is not None for s, c in zip(shown, choices, strict=True))
        why = "outside_range" if large else "unreadable"
    if why is not None:
        return DimensionItem(path=path, kind=raw["kind"], withheld=why, choices_not_listed=cut)  # ty: ignore[invalid-argument-type]
    return DimensionItem(
        path=path,
        kind=raw["kind"],
        low=as_number(raw.get("low")),
        high=as_number(raw.get("high")),
        choices=[c for c in shown if c is not None],
        log=raw.get("log") is True,
    )


def _dimensions(raw: object, table: dict[str, Any] | None) -> tuple[list[DimensionItem], int]:
    every = raw if isinstance(raw, list) else []
    return [_dimension(d, table) for d in every[:MAX_DIMENSIONS]], max(0, len(every) - MAX_DIMENSIONS)


def _stop_reason(view: Any) -> str | None:
    if view.state in ("stopped", "frozen", "kept", "halted", "waiting_human", "abandoned"):
        raw = view.reason
        return None if raw is None else word_or(raw, _LOOP_REASONS)
    return None


def _searched(created: dict[str, Any]) -> bool | None:
    """Whether the loop searches parameters; None when that cannot be read."""
    if loop_fields.flaws("created", {"tuning": created.get("tuning")}) & {"tuning", "tuning.enabled"}:
        return None
    return _dict(created.get("tuning")).get("enabled") is True


def stop_state(view: Any) -> str:
    """Whether the loop stopped and records why; `unreadable` when its state or its reason cannot be read."""
    if view.state not in _STATUSES:
        return "unreadable"
    if view.state not in ("stopped", "frozen", "kept", "halted"):
        return "not_stopped"
    if view.reason is None:
        return "not_recorded"
    return "recorded" if isinstance(view.reason, str) else "unreadable"


def unreadable_decisions(view: Any) -> set[int]:
    """The trials whose recorded decision cannot be read (the owner's fold takes it as "not adopted"). What
    rests on a decision (the adopted trials, the incumbent, the stagnation) is then not known."""
    return {
        t.n
        for t in view.trials.values()
        if t.decision is not None
        and t.decision.get("outcome") not in (("observed",) if t.n == 0 else ("adopted", "kept"))
    }


def _dict(value: object) -> dict[str, Any]:
    """`value` when it is a JSON object, else an empty one (a stored document has no promised shape)."""
    return value if isinstance(value, dict) else {}


# ----------------------------------------------------------------------------- one search


def _trial_item(proposal: int, event: dict[str, Any], view: Any, sid: str, src: Sources) -> TrialItem:
    rec = _dict(event.get("record"))
    tuning = _dict(rec.get("tuning"))
    status = word_or(rec.get("state"), _TRIAL_STATUS, "not_recorded")
    value = as_number(rec.get("value")) if status == "complete" else None
    loop_trial = as_int(event.get("trial"), 0, 10**6)
    decided = view.trials.get(loop_trial) if loop_trial is not None else None
    outcome = (decided.decision or {}).get("outcome") if decided is not None else None
    link = _dict(event.get("workflow"))
    reason = rec.get("outcome_reason")
    if isinstance(reason, str) and reason.startswith("refused_"):
        reason = "proposal_refused"  # the scope code after `refused_` is not shown
    if value is None:
        dev = missing_value(
            "dev_objective_value",
            "not_applicable" if status in ("failed", "cancelled", "pruned") else "not_recorded",
            "dev_metric",
            [sid],
            src,
        )
    else:
        dev = measured_value("dev_objective_value", value, "dev_metric", [sid], src, note=OPTIMISM_NOTE)
    stored = rec.get("params")
    params, params_more = _params(stored, _tunable_table(view.case))
    params_state = "read" if isinstance(stored, dict) else "not_recorded" if stored is None else "unreadable"
    return TrialItem(
        study_trial=as_int(tuning.get("trial_number"), 0, 10**6),  # None when the record has no number
        loop_trial=loop_trial,
        proposal=proposal,
        status=status,  # ty: ignore[invalid-argument-type]
        reason=None if reason is None else word_or(reason, _TRIAL_REASONS),  # ty: ignore[invalid-argument-type]
        params=params,
        params_state=params_state,
        params_not_listed=params_more,
        dev_value=dev,
        decision=word_or_none(outcome, ("adopted", "kept")),  # ty: ignore[invalid-argument-type]
        decision_unreadable=decided is not None and decided.n in unreadable_decisions(view),
        workflow_id=shaped(link.get("workflow_id"), [WORKFLOW_RX]),
    )


def _safe_trial_item(
    proposal: int, event: dict[str, Any], view: Any, sid: str, src: Sources
) -> tuple[TrialItem, bool]:
    """(the trial, whether it was read): a record with an unreadable part, or one that cannot be shown,
    refuses that trial only."""
    if not loop_fields.trial_flaws(event):
        with contextlib.suppress(Exception):  # one trial that cannot be shown must not hide the others
            return _trial_item(proposal, event, view, sid, src), True
    number = _dict(_dict(event.get("record")).get("tuning")).get("trial_number")
    item = TrialItem(
        study_trial=as_int(number, 0, 10**6),
        proposal=proposal,
        integrity="unreadable",
        status="not_recorded",
        params=[],
        params_state="unreadable",
        dev_value=refused_measure("dev_objective_value", "unreadable", "dev_metric", [sid], src=src),
    )
    return item, False


def _could_be_best(t: TrialItem) -> bool:
    """Whether a trial that has no value here may have had one: its state, or a completed one's value."""
    return t.status == "not_recorded" or (t.status == "complete" and t.dev_value.value is None)


def _best(
    trials: list[TrialItem], direction: str | None, sid: str, src: Sources
) -> tuple[int | None, Measure]:
    done = [(t, as_number(t.dev_value.value)) for t in trials if t.status == "complete"]
    scored = [(t, v) for t, v in done if v is not None]
    if direction not in _DIRECTIONS or not scored:
        return None, missing_value("best_dev_value", "not_recorded", "dev_metric", [sid], src, note=None)
    pick = max(scored, key=lambda tv: tv[1]) if direction == "maximize" else min(scored, key=lambda tv: tv[1])
    if pick[0].study_trial is None:  # the best trial cannot be named: its value is not shown as "the best"
        return None, missing_value("best_dev_value", "unknown", "dev_metric", [sid], src)
    return pick[0].study_trial, measured_value(
        "best_dev_value", pick[1], "dev_metric", [sid], src, n=len(scored), note=OPTIMISM_NOTE
    )


# a setting a search card shows -> where the loop's first event stores it
_CARD_SETTINGS = (
    ("case", "case"),
    ("sampler", "tuning.sampler"),
    ("seed", "tuning.seed"),
    ("trials_per_range", "tuning.trials_per_range"),
)


def _search_item(view: Any, paths: FactoryPaths, src: Sources) -> SearchItem:
    sid = src.book.rows("events", {"entity": EXPERIMENT})
    src.use([sid])
    created = _dict(view.created)
    tuning = _dict(created.get("tuning"))
    case = case_word(view.case)
    events = [(i, e) for i, e in sorted(view.tuned.items())]
    read = [_safe_trial_item(i, e, view, sid, src) for i, e in events]  # the best is over ALL trials
    every = [item for item, _ok in read]
    trials = every[:MAX_TRIALS_SHOWN]
    directions = [_dict(_dict(e.get("record")).get("tuning")).get("direction") for _i, e in events]
    direction = word_or_none(next((d for d in directions if d in _DIRECTIONS), None), _DIRECTIONS)
    best_trial, best_value = _best(every, direction, sid, src)
    if not all(ok for _item, ok in read):  # the trial that cannot be read could be the best one
        best_trial, best_value = (
            None,
            refused_measure("best_dev_value", "unreadable", "dev_metric", [sid], src=src),
        )
    elif any(_could_be_best(t) for t in every):
        # a trial whose state or value is not recorded could be the best one: none is named
        best_trial = None
        best_value = missing_value("best_dev_value", "not_recorded", "dev_metric", [sid], src)
    admitted = sorted(view.ranges.items())
    ranges = []
    for r, info in admitted[-MAX_RANGES:]:
        dimensions, more = _dimensions(info.get("dimensions"), _tunable_table(view.case))
        limit = info.get("trials_per_range")
        ranges.append(
            RangeItem(
                proposal=int(r),
                space_digest=shaped_or_none(info.get("space_digest"), [DIGEST_RX]),
                dimensions=dimensions,
                dimensions_not_listed=more,
                points=len(info.get("points", [])),
                closed=bool(info.get("closed")),
                trials_per_range=as_int(limit, 1, 10**4),
                limit_unreadable=limit is not None and as_int(limit, 1, 10**4) is None,
            )
        )
    flawed = loop_fields.flaws("created", created)
    unreadable = [name for name, stored in _CARD_SETTINGS if stored in flawed]
    if direction is None and not all(ok for _item, ok in read):  # the trials that hold it cannot be read
        unreadable.append("direction")
    chain = [
        t.n
        for t in sorted(view.trials.values(), key=lambda t: t.n)
        if (t.decision or {}).get("outcome") == "adopted"
    ]
    undecided = bool(unreadable_decisions(view))
    return SearchItem(
        loop_id=shaped(view.loop_id, [EXP_LOOP_RX]) or marker(view.loop_id),
        searched=_searched(created),
        decisions_unreadable=undecided,
        case=case,  # ty: ignore[invalid-argument-type]
        status=word_or(view.state, _STATUSES, "unreadable"),  # ty: ignore[invalid-argument-type]
        stop_reason=None if stop_state(view) == "unreadable" else _stop_reason(view),  # ty: ignore[invalid-argument-type]
        stop_state=stop_state(view),  # ty: ignore[invalid-argument-type]
        unreadable_fields=unreadable,  # ty: ignore[invalid-argument-type]
        sampler="tpe" if tuning.get("sampler") == "tpe" else None,
        seed=as_int(tuning.get("seed"), 0, 2**63),
        direction=direction,  # ty: ignore[invalid-argument-type]
        trials_per_range=as_int(tuning.get("trials_per_range"), 1, 10**4),
        trial_count=measured_value("trial_count", len(events), "count", [sid], src, n=len(events)),
        trials_truncated=len(events) > MAX_TRIALS_SHOWN,
        study=_study_info(paths, case, sid, src),
        ranges=ranges,
        ranges_not_listed=len(admitted) - len(ranges),
        trials=trials,
        best_trial=best_trial,
        best_dev_value=best_value,
        incumbent_trial=None if undecided else as_int((view.incumbent or {}).get("trial"), 0, 10**6),
        adopted_chain=[] if undecided else chain,
        source_ids=[sid],
    )


def _refused_search(loop_id: str, src: Sources, searched: bool | None = True) -> SearchItem:
    sid = src.book.rows("events", {"entity": EXPERIMENT})
    src.use([sid])
    bad = refused_measure("trial_count", "unreadable", "count", [sid], src=src)
    return SearchItem(
        loop_id=shaped(loop_id, [EXP_LOOP_RX]) or marker(loop_id),
        integrity="unreadable",
        searched=searched,
        status="unreadable",
        stop_state="unreadable",
        trial_count=bad,
        study=StudyInfo(
            db="unreadable",
            studies=refused_measure("studies", "unreadable", "count", [sid], src=src),
            db_trials=refused_measure("db_trials", "unreadable", "count", [sid], src=src),
        ),
        ranges=[],
        trials=[],
        best_dev_value=refused_measure("best_dev_value", "unreadable", "dev_metric", [sid], src=src),
        adopted_chain=[],
        source_ids=[sid],
    )


_CASE_OF = "CASE WHEN json_valid(e.detail_json) THEN json_extract(e.detail_json, '$.case') END"
# whether a loop's first event says that it searches parameters: `yes`, `no`, or `unknown` when that cannot
# be read (`_searched` in SQL; a test compares the two)
_SEARCH_STATE = (
    "CASE WHEN COALESCE(json_valid(e.detail_json), 0) = 0 THEN 'unknown'"
    " WHEN json_type(e.detail_json) != 'object' THEN 'unknown'"
    " WHEN COALESCE(json_type(e.detail_json, '$.tuning'), 'null') = 'null' THEN 'no'"
    " WHEN json_type(e.detail_json, '$.tuning') != 'object' THEN 'unknown'"
    " WHEN COALESCE(json_type(e.detail_json, '$.tuning.enabled'), 'null') IN ('null', 'false') THEN 'no'"
    " WHEN json_type(e.detail_json, '$.tuning.enabled') = 'true' THEN 'yes'"
    " ELSE 'unknown' END"
)


def searches(rm: ReadModels, q: SearchQuery) -> SearchesResponse:
    """The loops that search parameters, and those whose first event cannot say whether they do: the latter
    are listed as unreadable, and the number of searches is then not measured."""
    from mlops_factory.loops.experiment import store

    paths = rm.paths
    src = Sources()
    table_sid = src.book.rows("events", {"entity": EXPERIMENT})
    src.use([table_sid])
    sel = select(rm, q)
    base = [f"e.entity = '{EXPERIMENT}'", "e.kind = 'created'"]
    base_args: list[Any] = []
    if q.loop is not None:
        base.append("e.entity_id = ?")
        base_args.append(q.loop)
    where, args = [*base, f"{_SEARCH_STATE} != 'no'"], list(base_args)
    # the loops that may be searches of the selection although it cannot be told
    unsure, unsure_args = [*base, f"{_SEARCH_STATE} = 'unknown'"], list(base_args)
    if sel.project is not None:
        names = case_names(sel.project)  # a loop of the old name belongs to the same case
        mine = ",".join("?" for _ in names)
        where.append(f"{_CASE_OF} IN ({mine})")
        args.extend(names)
        known = ",".join(f"'{case}'" for case in CASE_RECORD_NAMES)
        unsure.append(f"({_CASE_OF} IN ({mine}) OR COALESCE({_CASE_OF}, '') NOT IN ({known}))")
        unsure_args.extend(names)
    clause = " AND ".join(where)
    items: list[SearchItem] | None = None
    bad = 0
    with open_reader(paths) as led:
        n = led.count(f"SELECT COUNT(*) FROM events e WHERE {clause}", args) if led.has("events") else None  # noqa: S608
        unknown = (
            led.count(f"SELECT COUNT(*) FROM events e WHERE {' AND '.join(unsure)}", unsure_args)  # noqa: S608
            if n is not None
            else None
        )
        heads = (
            led.query(
                f"SELECT e.entity_id AS loop_id, {_SEARCH_STATE} AS searches,"  # noqa: S608
                " (SELECT MAX(x.seq) FROM events x WHERE x.entity = e.entity"
                f" AND x.entity_id = e.entity_id) AS last FROM events e WHERE {clause}"
                " ORDER BY last DESC LIMIT ? OFFSET ?",
                [*args, q.limit, q.offset],
            )
            if n is not None
            else None
        )
        if heads is not None:
            items = []
            for h in heads:
                lid = str(h["loop_id"])
                if h["searches"] == "unknown":
                    items.append(_refused_search(lid, src, searched=None))
                    bad += 1
                    continue
                try:
                    items.append(_search_item(store.fold(_ledger(led), lid), paths, src))
                except Exception:  # noqa: BLE001 - one unreadable loop must not hide the others
                    items.append(_refused_search(lid, src))
                    bad += 1
    total = (
        missing_value("total", "unavailable", "count", [table_sid], src, note=UNREADABLE)
        if heads is None or n is None
        else measured_value("total", n, "count", [table_sid], src, n=n)
    )
    count = total.model_copy(update={"metric": "search_count"})
    if unknown != 0 and heads is not None:  # (None: how many cannot be told apart is itself not known)
        count = refused_measure("search_count", "unreadable", "count", [table_sid], src=src)
    return SearchesResponse(
        generated_at=utcnow(),
        sources=src.items(),
        scope=scope_of(sel, model_attributed=False),  # a search names its case, not a model
        total=total,
        offset=q.offset,
        limit=q.limit,
        refused=count_of("refused", bad, table_sid, src),
        optimism_notice=get_args(Optimism)[0],
        search_count=count,
        items=items,
    )


# ----------------------------------------------------------------------------- loops


@dataclass
class DevLoopView:
    """What the console shows of a development loop (a fold of its events)."""

    state: str = "selected"
    reason: str | None = None
    attempts: int = 0
    fixes: int = 0
    resumes: int = 0


_DEV_PAUSED = ("waiting_human", "stopped")


def fold_dev_loop(led: LedgerReader, loop_id: str) -> DevLoopView:
    """A development loop's state from its events. The development loop's own store is a development module
    that a product module may not import, so this reads the same events with the same rules (a test compares
    the two on a loop that went through every transition). Raises ValueError when it cannot be read."""
    rows = led.query(
        "SELECT kind, from_state, to_state, detail_json FROM events WHERE entity = ? AND entity_id = ?"
        " ORDER BY seq",
        [DEV, loop_id],
    )  # one statement, so one snapshot of the loop
    if not rows or rows[0]["kind"] != "created":
        raise ValueError("not a development loop")
    view = DevLoopView()
    for r in rows:
        if r["kind"] != "transition":
            continue
        d = json_object(r["detail_json"])
        if d is None:
            raise ValueError("a transition cannot be read")
        frm, to = r["from_state"], r["to_state"]
        view.state = str(to)
        if to == "implementing":
            view.attempts += 1
            if frm == "fixing":
                view.fixes += 1
        if to in _DEV_PAUSED:
            view.reason = d.get("reason")
        elif frm in _DEV_PAUSED:
            view.reason = None
    view.resumes = sum(1 for r in rows if r["kind"] == "resumed")
    return view


def _loop_item(
    entity: str, lid: str, first: str | None, last: str | None, led: LedgerReader, src: Sources
) -> LoopItem:
    from mlops_factory.loops.experiment import store as exp_store

    sid = src.book.rows("events", {"entity": entity})
    src.use([sid])
    na: Any = "not_applicable"

    def count(metric: str, n: int | None) -> Measure:
        if n is None:
            return missing_value(metric, na, "count", [sid], src)
        return measured_value(metric, n, "count", [sid], src)

    if entity == EXPERIMENT:
        view = exp_store.fold(_ledger(led), lid)
        created = _dict(view.created)
        state = stop_state(view)
        undecided = bool(unreadable_decisions(view))
        stagnation = (
            refused_measure("stagnation", "unreadable", "count", [sid], src=src)
            if undecided
            else count("stagnation", view.stagnation)
        )
        return LoopItem(
            loop_id=shaped(lid, [EXP_LOOP_RX]) or marker(lid),
            kind="experiment",
            case=case_word(view.case),  # ty: ignore[invalid-argument-type]
            status=word_or(view.state, _STATUSES, "unreadable"),  # ty: ignore[invalid-argument-type]
            stop_reason=None if state == "unreadable" else _stop_reason(view),  # ty: ignore[invalid-argument-type]
            stop_state=state,  # ty: ignore[invalid-argument-type]
            created_at=as_time(first),
            updated_at=as_time(last),
            trials=count("trials", view.trial_count),
            hypotheses=count("hypotheses", len(view.proposals)),
            attempts=count("attempts", sum(t.attempt for t in view.trials.values())),
            fixes=count("fixes", None),
            stagnation=stagnation,
            resumes=count("resumes", view.resumes),
            incumbent_trial=None if undecided else as_int((view.incumbent or {}).get("trial"), 0, 10**6),
            incumbent_unreadable=undecided,
            searched=_searched(created),
            source_ids=[sid],
        )
    dview = fold_dev_loop(led, lid)
    return LoopItem(
        loop_id=shaped(lid, [DEV_LOOP_RX]) or marker(lid),
        kind="development",
        status=word_or(dview.state, _STATUSES, "unreadable"),  # ty: ignore[invalid-argument-type]
        stop_reason=(  # ty: ignore[invalid-argument-type]
            None
            if dview.reason is None or dview.state not in ("stopped", "waiting_human", "abandoned")
            else word_or(dview.reason, _LOOP_REASONS)
        ),
        created_at=as_time(first),
        updated_at=as_time(last),
        trials=count("trials", None),
        hypotheses=count("hypotheses", None),
        attempts=count("attempts", dview.attempts),
        fixes=count("fixes", dview.fixes),
        stagnation=count("stagnation", None),
        resumes=count("resumes", dview.resumes),
        source_ids=[sid],
    )


def recorded_search(led: LedgerReader, entity: str, lid: str) -> bool | None:
    """Whether a loop that cannot be read as a whole searches parameters, as far as its first event alone
    says it; None when that event cannot say. A development loop never searches."""
    if entity != EXPERIMENT:
        return False
    try:
        rows = led.query(
            "SELECT detail_json FROM events WHERE entity = ? AND entity_id = ? AND kind = 'created'"
            " ORDER BY seq LIMIT 1",
            [entity, lid],
        )
        detail = json_object(rows[0]["detail_json"]) if rows else None
    except Exception:  # noqa: BLE001 - an event that cannot be read says nothing
        return None
    return None if detail is None else _searched(detail)


def _refused_loop(entity: str, lid: str, src: Sources, searched: bool | None) -> LoopItem:
    sid = src.book.rows("events", {"entity": entity})
    src.use([sid])

    def bad(metric: str) -> Measure:
        return refused_measure(metric, "unreadable", "count", [sid], src=src)

    rx = EXP_LOOP_RX if entity == EXPERIMENT else DEV_LOOP_RX
    return LoopItem(
        loop_id=shaped(lid, [rx]) or marker(lid),
        kind="experiment" if entity == EXPERIMENT else "development",
        integrity="unreadable",
        status="unreadable",
        stop_state="unreadable",
        searched=searched,
        incumbent_unreadable=True,
        trials=bad("trials"),
        hypotheses=bad("hypotheses"),
        attempts=bad("attempts"),
        fixes=bad("fixes"),
        stagnation=bad("stagnation"),
        resumes=bad("resumes"),
        source_ids=[sid],
    )


def loops(rm: ReadModels, q: LoopQuery) -> LoopsResponse:
    paths = rm.paths
    src = Sources()
    table_sid = src.book.rows("events", {"entity": "loops"})
    src.use([table_sid])
    sel = select(rm, q)
    entities = [EXPERIMENT, DEV]
    if q.kind == "experiment":
        entities = [EXPERIMENT]
    elif q.kind == "development":
        entities = [DEV]
    marks = ",".join("?" for _ in entities)
    where = [f"e.entity IN ({marks})", "e.kind = 'created'"]
    args: list[Any] = [*entities]
    if sel.project is not None:  # a development loop names no case: it is not part of a project's view
        where.append(
            "e.entity = 'experiment_loop' AND CASE WHEN json_valid(e.detail_json) THEN "
            "json_extract(e.detail_json, '$.case') END IN ("
            + ",".join("?" for _ in case_names(sel.project))
            + ")"
        )
        args.extend(case_names(sel.project))
    clause = " AND ".join(where)
    items: list[LoopItem] | None = None
    bad = 0
    with open_reader(paths) as led:
        n = led.count(f"SELECT COUNT(*) FROM events e WHERE {clause}", args) if led.has("events") else None  # noqa: S608
        heads = (
            led.query(
                "SELECT e.entity AS entity, e.entity_id AS loop_id,"  # noqa: S608
                " (SELECT MAX(x.seq) FROM events x"
                " WHERE x.entity = e.entity AND x.entity_id = e.entity_id) AS last,"
                " e.ts AS first_ts,"
                " (SELECT x.ts FROM events x WHERE x.entity = e.entity AND x.entity_id = e.entity_id"
                "  ORDER BY x.seq DESC LIMIT 1) AS last_ts"
                f" FROM events e WHERE {clause} ORDER BY last DESC LIMIT ? OFFSET ?",
                [*args, q.limit, q.offset],
            )
            if n is not None
            else None
        )
        if heads is not None:
            items = []
            for h in heads:
                entity, lid = str(h["entity"]), str(h["loop_id"])
                try:
                    items.append(_loop_item(entity, lid, h["first_ts"], h["last_ts"], led, src))
                except Exception:  # noqa: BLE001 - one unreadable loop must not hide the others
                    searched = recorded_search(led, entity, lid)
                    items.append(_refused_loop(entity, lid, src, searched))
                    bad += 1
    total = (
        missing_value("total", "unavailable", "count", [table_sid], src, note=UNREADABLE)
        if heads is None or n is None
        else measured_value("total", n, "count", [table_sid], src, n=n)
    )
    return LoopsResponse(
        generated_at=utcnow(),
        sources=src.items(),
        scope=scope_of(sel, model_attributed=False),  # a loop names its case, not a model
        total=total,
        offset=q.offset,
        limit=q.limit,
        refused=count_of("refused", bad, table_sid, src),
        items=items,
    )


__all__ = ["inspect_study_db", "loops", "query", "searches"]
