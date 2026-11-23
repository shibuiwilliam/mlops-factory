"""The read model of each endpoint (Y02). Routes call these and return the model unchanged.

Aggregates come from the dashboard (`dashboard.DashboardCache`, `build.dash_rows`); rows listed one
by one (jobs, operations, permits, experiments, candidates) come from read-only reads of the ledger
and the lineage store. Nothing writes.

Safety-relevant values are read now, never from the cached dashboard: the kill switch (the flag row of
the ledger), the running jobs, the open release operations; the budget and the job queue come from a
dashboard build that started after the request arrived (`get(fresh=True)`).

A page is a slice of a list whose `total` is a `Measure`. A list that cannot be read (a failed query, a
missing table or ledger) has `items` null and a `not_measured` total; a stored row that cannot be read
is listed as a refused row and counted in `refused`; the rest of the list is shown.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from mlops_factory.contracts.base import CASES
from mlops_factory.obs.dashboard.model import Dashboard
from mlops_factory.paths import FactoryPaths

from . import candidates as cand
from .build import (
    Sources,
    count_measure,
    dash_row,
    dash_rows,
    dash_source,
    ledger_info,
    marker,
    measure_of,
    measured_value,
    missing_value,
    own_row,
    parse_time,
    problem_codes,
    refused_measure,
    registered_name,
    utcnow,
)
from .cases import case_items
from .dashboard import ReadModels
from .ledger import JOB_COLUMNS, LedgerReader, open_reader
from .models import (
    RUNNING_LIST_CAP,
    BudgetResponse,
    CandidateItem,
    CandidateResponse,
    CandidatesResponse,
    CaseFilterQuery,
    CasesResponse,
    DashboardRowsResponse,
    JobQuery,
    JobsResponse,
    KillSwitchResponse,
    Measure,
    OverviewResponse,
    PageQuery,
    ReleasesResponse,
    Row,
    RowsResponse,
)

FAMILY_OF = {
    "requests": "ledger",
    "processes": "operational",
    "jobs": "ledger",
    "routes": "release",
    "permits": "release",
    "releases": "release",
    "experiments": "experiment",
}
INFERENCE_SECTIONS = ("errors", "latency", "records")
FEEDBACK_SECTIONS = ("labels", "quality")
UNREADABLE = "the table or the ledger cannot be read"
TRUNCATED = "the list is longer than what was read: only the newest documents were read"
_ROW_ERRORS = (ValueError, TypeError, OverflowError, OSError, KeyError, sqlite3.Error)


def _dash_header(dash: Dashboard) -> dict[str, Any]:
    as_of = parse_time(dash.as_of) or utcnow()
    return {
        "as_of": as_of,
        "ledger": ledger_info(dash),
        "replay_project": dash.replay_project,
        "problems": problem_codes(dash.problems),
    }


def _total(n: int | None, source_ids: Sequence[str], src: Sources) -> Measure:
    """The size of a list: a measured count (a readable empty list is a measured 0), or no number."""
    if n is None:
        return missing_value("total", "unavailable", "count", source_ids, src, note=UNREADABLE)
    return measured_value("total", n, "count", source_ids, src, n=n)


def _own(section: str, dims: dict[str, object], values: list[Measure]) -> Row:
    return own_row(section, FAMILY_OF[section], dims, values)


def _find_dash(dash: Dashboard, section: str, **labels: str) -> Any:
    for r in dash.rows:
        if r.section == section and all(r.label(k) == v for k, v in labels.items()):
            return r
    return None


def _refused_row(section: str, table: str, dims: dict[str, object], src: Sources) -> Row:
    """A stored row that cannot be read: listed (by the dimension that names it) and refused."""
    sid = src.book.rows(table)
    src.use([sid])
    return _own(
        section,
        dims,
        [refused_measure("row", "unreadable", "row", [sid], src=src, note="one stored row cannot be read")],
    )


def _rows_of(
    rows: Sequence[Any],
    build_row: Callable[[Any], Row],
    refused: Callable[[Any], Row],
) -> tuple[list[Row], int]:
    """Build each row; one that cannot be built is a refused row (counted), never a hidden one."""
    out: list[Row] = []
    bad = 0
    for r in rows:
        try:
            out.append(build_row(r))
        except Exception:  # noqa: BLE001 - one malformed row must not hide the others
            out.append(refused(r))
            bad += 1
    return out, bad


def _refused_total(bad: int, source_ids: Sequence[str], src: Sources) -> Measure:
    return measured_value("refused", bad, "count", source_ids, src, n=bad)


# ----------------------------------------------------------------------------- dashboard-backed lists


def _dash_page(
    rm: ReadModels, sections: Sequence[str], q: PageQuery, *, fresh: bool = False
) -> DashboardRowsResponse:
    dash = rm.dashboard.get(fresh=fresh)
    src = Sources(dash)
    every = [r for r in dash.rows if r.section in sections]
    start, size = q.offset, q.limit
    items = [dash_row(r, src) for r in every[start : start + size]]
    if every:
        total = _total(len(every), [dash_source(src)], src)
    else:  # the dashboard has no row for these sections: nothing was measured, which is not a 0
        total = missing_value(
            "total",
            "not_measured",
            "count",
            [dash_source(src)],
            src,
            n=0,
            note="the dashboard has no row for this section",
        )
    return DashboardRowsResponse(
        generated_at=utcnow(),
        sources=src.items(),
        total=total,
        offset=start,
        limit=size,
        items=items,
        **_dash_header(dash),
    )


def inference(rm: ReadModels, q: PageQuery) -> DashboardRowsResponse:
    return _dash_page(rm, INFERENCE_SECTIONS, q)


def drift(rm: ReadModels, q: PageQuery) -> DashboardRowsResponse:
    return _dash_page(rm, ("drift",), q)


def feedback(rm: ReadModels, q: PageQuery) -> DashboardRowsResponse:
    return _dash_page(rm, FEEDBACK_SECTIONS, q)


def review_queue(rm: ReadModels, q: PageQuery) -> DashboardRowsResponse:
    return _dash_page(rm, ("review",), q)


def budget(rm: ReadModels) -> BudgetResponse:
    dash = rm.dashboard.get(
        fresh=True
    )  # the holds are safety-relevant: a build that started after the request
    src = Sources(dash)
    return BudgetResponse(
        generated_at=utcnow(),
        items=dash_rows(dash, ("budget",), src),
        sources=src.items(),
        **_dash_header(dash),
    )


# ----------------------------------------------------------------------------- jobs


def _job_row(r: Any, src: Sources) -> Row:
    sid = src.book.rows("jobs", {"job_id": r["job_id"]}, rows=1)
    src.use([sid])
    exit_code = (
        measured_value("exit_code", int(r["exit_code"]), "code", [sid], src)
        if r["exit_code"] is not None
        else missing_value("exit_code", "not_recorded", "code", [sid], src, note="no exit code recorded")
    )
    pid = (
        measured_value("pid", int(r["pid"]), "pid", [sid], src)
        if r["pid"] is not None
        else missing_value("pid", "not_recorded", "pid", [sid], src, note="no process recorded")
    )
    return _own(
        "jobs",
        {
            "job_id": r["job_id"],
            "operation": r["operation"],
            "case": r["case_id"],
            "state": r["state"],
            "failure_class": r["failure_class"],
            "cancel_requested": "yes" if r["cancel_requested"] else "no",
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
            "heartbeat_at": r["heartbeat_at"],
            "ended_at": r["ended_at"],
        },
        [measured_value("attempt", int(r["attempt"]), "count", [sid], src), exit_code, pid],
    )


def jobs(rm: ReadModels, q: JobQuery) -> JobsResponse:
    dash = rm.dashboard.get(fresh=True)  # the queue aggregates hold the running count: not from the cache
    src = Sources(dash)
    aggregates = dash_rows(dash, ("queues",), src)
    where: list[str] = []
    args: list[Any] = []
    if q.case is not None:
        where.append("case_id = ?")
        args.append(q.case)
    if q.state is not None:
        where.append("state = ?")
        args.append(q.state)
    clause = (" WHERE " + " AND ".join(where)) if where else ""
    table_sid = src.book.rows("jobs", {"case": q.case, "state": q.state})
    src.use([table_sid])
    with open_reader(rm.paths) as led:
        total_n = led.count(f"SELECT count(*) FROM jobs{clause}", args) if led.has("jobs") else None  # noqa: S608
        rows = (
            led.query(
                f"SELECT {JOB_COLUMNS} FROM jobs{clause}"  # noqa: S608
                " ORDER BY created_at DESC, job_id LIMIT ? OFFSET ?",
                [*args, q.limit, q.offset],
            )
            if total_n is not None
            else None
        )
    items: list[Row] | None = None
    bad = 0
    if rows is not None:
        items, bad = _rows_of(
            rows,
            lambda r: _job_row(r, src),
            lambda r: _refused_row("jobs", "jobs", {"job_id": r["job_id"]}, src),
        )
    return JobsResponse(
        generated_at=utcnow(),
        sources=src.items(),
        total=_total(total_n if rows is not None else None, [table_sid], src),
        offset=q.offset,
        limit=q.limit,
        aggregates=aggregates,
        items=items,
        refused=_refused_total(bad, [table_sid], src),
        **_dash_header(dash),
    )


# ----------------------------------------------------------------------------- the kill switch (live)


@dataclass(frozen=True)
class Flag:
    """The stop flag as the ledger holds it now. `readable` is false when the ledger cannot be read."""

    readable: bool
    row: dict[str, str] | None = None

    @property
    def is_set(self) -> bool:
        return self.row is not None and self.row["value"] == "1"


def read_flag(led: LedgerReader) -> Flag:
    if not led.has("flags"):
        return Flag(False)
    rows = led.query("SELECT value, set_by, updated_at FROM flags WHERE name = 'stop'")
    if rows is None:
        return Flag(False)
    if not rows:
        return Flag(True, None)
    return Flag(True, {k: str(rows[0][k]) for k in ("value", "set_by", "updated_at")})


def _registry_ids(paths: FactoryPaths) -> set[str] | None:
    try:
        from mlops_factory.approval.tokens import load_token_hashes

        return set(load_token_hashes(paths))
    except Exception:  # noqa: BLE001 - an unreadable registry: nobody is named, everybody is a marker
        return None


def _kill_measure(flag: Flag, src: Sources) -> Measure:
    sid = src.book.rows("flags", {"name": "stop"}, rows=1 if flag.row is not None else 0)
    src.use([sid])
    if not flag.readable:
        return missing_value(
            "kill_switch", "unavailable", "flag", [sid], src, note="the stop flag is not readable"
        )
    return measured_value("kill_switch", "set" if flag.is_set else "clear", "flag", [sid], src)


def kill_switch(rm: ReadModels) -> KillSwitchResponse:
    src = Sources()
    with open_reader(rm.paths) as led:
        flag = read_flag(led)
    registry = _registry_ids(rm.paths)
    sid = src.book.rows("flags", {"name": "stop"}, rows=1 if flag.row is not None else 0)
    src.use([sid])
    kill = _kill_measure(flag, src)
    if not flag.readable:
        gone = "the stop flag is not readable"
        values = [missing_value(m, "unavailable", u, [sid], src, note=gone) for m, u in _FLAG_FIELDS]
        by, since, last_by, last_at = values
    else:
        if flag.is_set and flag.row is not None:
            by = measured_value(
                "set_by", registered_name(flag.row["set_by"], registry) or "", "actor_id", [sid], src
            )
            since = measured_value("since", flag.row["updated_at"], "time", [sid], src)
        else:
            by = missing_value(
                "set_by",
                "not_applicable",
                "actor_id",
                [sid],
                src,
                note="the switch is clear: nobody holds it set",
            )
            since = missing_value(
                "since", "not_applicable", "time", [sid], src, note="the switch is clear: nobody holds it set"
            )
        if flag.row is not None:
            last_by = measured_value(
                "last_changed_by", registered_name(flag.row["set_by"], registry) or "", "actor_id", [sid], src
            )
            last_at = measured_value("last_changed_at", flag.row["updated_at"], "time", [sid], src)
        else:
            last_by = missing_value(
                "last_changed_by", "not_recorded", "actor_id", [sid], src, note="the stop flag was never set"
            )
            last_at = missing_value(
                "last_changed_at", "not_recorded", "time", [sid], src, note="the stop flag was never set"
            )
    return KillSwitchResponse(
        generated_at=utcnow(),
        kill_switch=kill,
        set_by=by,
        since=since,
        last_changed_by=last_by,
        last_changed_at=last_at,
        sources=src.items(),
    )


_FLAG_FIELDS = (
    ("set_by", "actor_id"),
    ("since", "time"),
    ("last_changed_by", "actor_id"),
    ("last_changed_at", "time"),
)


# ----------------------------------------------------------------------------- overview


def overview(rm: ReadModels) -> OverviewResponse:
    dash = rm.dashboard.get(fresh=True)  # budget holds and the queue: a build that started after the request
    src = Sources(dash)
    dsid = dash_source(src)
    prof = dash.snapshot.get("profile")
    profile = (
        measured_value("profile", str(prof), "profile", [dsid], src)
        if prof
        else missing_value("profile", "unavailable", "profile", [dsid], src)
    )
    cost_row = _find_dash(dash, "budget", scope="claude", dimension="llm_usd_estimated")
    claude_cost = [measure_of(v, src) for v in cost_row.values] if cost_row is not None else []
    queues = dash_rows(dash, ("queues",), src)

    rq = src.book.rows("requests")
    jq = src.book.rows("jobs", {"state": "running"})
    src.use([rq, jq])
    with open_reader(rm.paths) as led:
        flag = read_flag(led)
        req_rows = (
            led.query(
                "SELECT case_id, state, count(*) AS n FROM requests"
                " GROUP BY case_id, state ORDER BY case_id, state"
            )
            if led.has("requests")
            else None
        )
        run_total = (
            led.count("SELECT count(*) FROM jobs WHERE state = 'running'") if led.has("jobs") else None
        )
        run_rows = (
            led.query(
                f"SELECT {JOB_COLUMNS} FROM jobs WHERE state = 'running'"  # noqa: S608
                " ORDER BY created_at DESC, job_id LIMIT ?",
                [RUNNING_LIST_CAP],
            )
            if run_total
            else ([] if run_total == 0 else None)
        )
        ops_total, ops, _bad = _operations(led, src, active_only=True, limit=RUNNING_LIST_CAP, offset=0)
    if req_rows is None:
        requests = [
            _own(
                "requests",
                {"case": None, "state": None},
                [missing_value("requests", "unavailable", "count", [rq], src, note=UNREADABLE)],
            )
        ]
    elif not req_rows:
        requests = [
            _own(
                "requests",
                {"case": None, "state": None},
                [
                    missing_value(
                        "requests", "not_measured", "count", [rq], src, n=0, note="no improvement request"
                    )
                ],
            )
        ]
    else:
        requests = [
            _own(
                "requests",
                {"case": r["case_id"], "state": r["state"]},
                [measured_value("requests", int(r["n"]), "count", [rq], src, n=int(r["n"]))],
            )
            for r in req_rows
        ]
    running: list[Row] | None = None
    if run_rows is not None:
        built, _ = _rows_of(
            run_rows,
            lambda r: _job_row(r, src),
            lambda r: _refused_row("jobs", "jobs", {"job_id": r["job_id"]}, src),
        )
        running = [
            _own(
                "processes",
                {
                    k: v
                    for k, v in row.dimensions.items()
                    if k in ("job_id", "operation", "case", "heartbeat_at")
                },
                row.values,
            )
            for row in built
        ]
    if run_total is None:
        running_total = missing_value("running_total", "unavailable", "count", [jq], src, note=UNREADABLE)
    elif run_total == 0:
        running_total = missing_value(
            "running_total", "not_measured", "count", [jq], src, n=0, note="no running job"
        )
    else:
        running_total = count_measure("running_total", run_total, [jq], src)
    return OverviewResponse(
        generated_at=utcnow(),
        sources=src.items(),
        profile=profile,
        kill_switch=_kill_measure(flag, src),
        claude_cost=claude_cost,
        jobs=queues,
        requests=requests,
        running=running,
        running_total=running_total,
        release_operations_active=ops,
        release_operations_active_total=_total_named("operations_active", ops_total, src),
        **_dash_header(dash),
    )


def _total_named(metric: str, n: int | None, src: Sources) -> Measure:
    sid = src.book.rows("release_operations", {"state": "started"})
    src.use([sid])
    if n is None:
        return missing_value(metric, "unavailable", "count", [sid], src, note=UNREADABLE)
    return measured_value(metric, n, "count", [sid], src, n=n)


# ----------------------------------------------------------------------------- releases


def _iso_epoch(epoch: float | None) -> str | None:
    if epoch is None:
        return None
    return datetime.fromtimestamp(float(epoch), UTC).isoformat().replace("+00:00", "Z")


def _operation_row(r: Any, src: Sources) -> Row:
    sid = src.book.rows("release_operations", {"op_id": r["op_id"]}, rows=1)
    src.use([sid])
    vals = []
    for metric in ("from_generation", "to_generation"):
        vals.append(
            measured_value(metric, int(r[metric]), "generation", [sid], src)
            if r[metric] is not None
            else missing_value(
                metric, "not_recorded", "generation", [sid], src, note="the operation names none"
            )
        )
    return _own(
        "releases",
        {
            "op_id": r["op_id"],
            "case": r["case_id"],
            "kind": r["kind"],
            "state": r["state"],
            "from_release": r["from_release"],
            "to_release": r["to_release"],
            "candidate": r["candidate"],
            "permit_id": r["permit_id"],
            "alias_state": r["alias_state"],
            "started_at": _iso_epoch(r["started_epoch"]),
            "ended_at": _iso_epoch(r["ended_epoch"]),
        },
        vals,
    )


def _operations(
    led: LedgerReader, src: Sources, *, active_only: bool, limit: int, offset: int
) -> tuple[int | None, list[Row] | None, int]:
    """(total, rows or None when the list cannot be read, refused rows)."""
    if not led.has("release_operations"):
        return None, None, 0
    clause = " WHERE ended_epoch IS NULL" if active_only else ""
    total = led.count(f"SELECT count(*) FROM release_operations{clause}")  # noqa: S608
    columns = (
        "op_id, case_id, kind, state, from_release, to_release, candidate, permit_id, alias_state,"
        " from_generation, to_generation, created_at, started_epoch, ended_epoch"
    )
    rows = led.query(
        f"SELECT {columns} FROM release_operations{clause}"  # noqa: S608 - `clause` is this function's own
        " ORDER BY started_epoch DESC, op_id LIMIT ? OFFSET ?",
        [limit, offset],
    )
    if total is None or rows is None:
        return None, None, 0
    out, bad = _rows_of(
        rows,
        lambda r: _operation_row(r, src),
        lambda r: _refused_row("releases", "release_operations", {"op_id": r["op_id"]}, src),
    )
    return total, out, bad


def _routes(paths: FactoryPaths, src: Sources) -> list[Row]:
    from mlops_factory.runtime.router import RouteError, read_route, route_path

    out: list[Row] = []
    for case in CASES:
        try:
            rel = route_path(paths, case).relative_to(paths.root).as_posix()
        except ValueError:
            rel = f"{case}.json"
        try:
            doc = read_route(paths, case)
        except RouteError:
            sid = src.book.file(rel, None, kind="document", note="route document that does not parse")
            out.append(
                _own(
                    "routes",
                    {"case": case, "role": "current"},
                    [refused_measure("route_generation", "unreadable", "generation", [sid], src=src)],
                )
            )
            continue
        if doc is None:
            sid = src.book.file(rel, None, kind="document", present=False, note="no route published")
            out.append(
                _own(
                    "routes",
                    {"case": case, "role": "current"},
                    [
                        missing_value(
                            "route_generation",
                            "not_recorded",
                            "generation",
                            [sid],
                            src,
                            note="no route published",
                        )
                    ],
                )
            )
            continue
        sid = src.book.file(rel, None, kind="document", note="route document (S04/S05)")
        out.append(
            _own(
                "routes",
                {
                    "case": case,
                    "role": "current",
                    "release_id": doc.release_id,
                    "candidate": doc.candidate,
                    "upstream": doc.upstream,
                    "written_at": doc.written_at.isoformat(),
                },
                [measured_value("route_generation", int(doc.generation), "generation", [sid], src)],
            )
        )
        for kept in doc.retained:
            out.append(
                _own(
                    "routes",
                    {
                        "case": case,
                        "role": "retained",
                        "release_id": kept.release_id,
                        "candidate": kept.candidate,
                        "upstream": kept.upstream,
                    },
                    [
                        missing_value(
                            "route_generation",
                            "not_applicable",
                            "generation",
                            [sid],
                            src,
                            note="a retained release serves only the unfinished keys of its generation",
                        )
                    ],
                )
            )
    return out


def releases(rm: ReadModels, q: PageQuery) -> ReleasesResponse:
    dash = rm.dashboard.get()
    src = Sources(dash)
    all_rows = [r for r in dash.rows if r.section == "releases"]
    start, size = q.offset, q.limit
    items = [dash_row(r, src) for r in all_rows[start : start + size]]
    with open_reader(rm.paths) as led:
        ops_total, active, _bad = _operations(led, src, active_only=True, limit=RUNNING_LIST_CAP, offset=0)
    return ReleasesResponse(
        generated_at=utcnow(),
        total=_total(len(all_rows), [dash_source(src)], src),
        offset=start,
        limit=size,
        items=items,
        routes=_routes(rm.paths, src),
        operations_active=active,
        operations_active_total=_total_named("operations_active", ops_total, src),
        sources=src.items(),
        **_dash_header(dash),
    )


def _ledger_page(
    rm: ReadModels,
    table: str,
    fetch: Callable[[LedgerReader, Sources, PageQuery], tuple[int | None, list[Row] | None, int]],
    q: PageQuery,
) -> RowsResponse:
    src = Sources()
    tsid = src.book.rows(table)
    src.use([tsid])
    with open_reader(rm.paths) as led:
        total, items, bad = fetch(led, src, q)
    return RowsResponse(
        generated_at=utcnow(),
        sources=src.items(),
        total=_total(total if items is not None else None, [tsid], src),
        offset=q.offset,
        limit=q.limit,
        items=items,
        refused=_refused_total(bad, [tsid], src),
    )


def operations(rm: ReadModels, q: PageQuery) -> RowsResponse:
    return _ledger_page(
        rm,
        "release_operations",
        lambda led, src, q: _operations(led, src, active_only=False, limit=q.limit, offset=q.offset),
        q,
    )


# ------------------------------------------------------------------------ permits (the store's own rules)


def permit_status(
    permit_id: str,
    issued_at: datetime | None,
    expires_at: datetime | None,
    *,
    now: datetime,
    revoked: frozenset[str] | set[str],
    used: frozenset[str] | set[str],
    undetermined: bool = False,
) -> str:
    """A permit's status by the approval store's rules (`PermitStore._check_permit`): revoked (by the
    revocation row or the audit entry), used (it admitted a release or an online experiment), not yet
    valid (`now < issued_at`), expired (`now >= expires_at`), else active. A permit whose times are
    missing or not timezone-aware is `unknown`, never `active`; so is one that looks active while the
    release records could not all be read (it may have been used)."""
    if permit_id in revoked:
        return "revoked"
    if permit_id in used:
        return "used"
    if issued_at is None or expires_at is None or issued_at.tzinfo is None or expires_at.tzinfo is None:
        return "unknown"
    if now < issued_at:
        return "not_yet_valid"
    if now >= expires_at:
        return "expired"
    return "unknown" if undetermined else "active"


def _named_by_releases(led: LedgerReader) -> tuple[set[str], int] | None:
    """(permit ids named by release records, release records that could not be read), read once."""
    rows = led.query("SELECT detail_json FROM events WHERE entity = 'release' AND kind = 'release_recorded'")
    if rows is None:
        return None
    named: set[str] = set()
    bad = 0
    for r in rows:
        try:
            pid = json.loads(r["detail_json"]).get("permit_id")
        except (ValueError, AttributeError, TypeError):
            bad += 1
            continue
        if isinstance(pid, str):
            named.add(pid)
    return named, bad


def _permits(
    led: LedgerReader, paths: FactoryPaths, src: Sources, q: PageQuery
) -> tuple[int | None, list[Row] | None, int]:
    needed = (
        "release_permits",
        "permit_revocations",
        "permit_uses",
        "approval_audit",
        "events",
        "ab_online_runs",
    )
    if led.conn is None or not all(led.has(t) for t in needed):
        return None, None, 0
    from mlops_factory.approval.permits import PermitStore

    total = led.count("SELECT count(*) FROM release_permits")
    page = led.query(
        "SELECT permit_id FROM release_permits ORDER BY issued_at DESC, permit_id LIMIT ? OFFSET ?",
        [q.limit, q.offset],
    )
    uses = led.query("SELECT permit_id, release_id FROM permit_uses")
    online = led.query("SELECT permit_id FROM ab_online_runs WHERE permit_id IS NOT NULL")
    named = _named_by_releases(led)
    if total is None or page is None or uses is None or online is None or named is None:
        return None, None, 0
    store = PermitStore(paths, led.conn)
    try:
        revoked = store.revoked_ids()  # the revocation rows and the audit entries, once
    except sqlite3.Error:
        return None, None, 0
    named_ids, bad_events = named
    used_release = {str(r["permit_id"]): str(r["release_id"]) for r in uses}
    used = set(used_release) | {str(r["permit_id"]) for r in online} | named_ids
    now = utcnow()

    def build(r: Any) -> Row:
        record = store.get(r["permit_id"])
        if record is None:
            raise KeyError("permit")
        permit = record.permit
        sid = src.book.rows("release_permits", {"permit_id": permit.permit_id}, rows=1)
        src.use([sid])
        issued, expires = permit.issued_at, permit.expires_at
        status = permit_status(
            permit.permit_id,
            issued,
            expires,
            now=now,
            revoked=revoked,
            used=used,
            undetermined=bad_events > 0,
        )
        validity = measured_value("validity_s", (expires - issued).total_seconds(), "s", [sid], src)
        return _own(
            "permits",
            {
                "permit_id": permit.permit_id,
                "permit_digest": record.digest,
                "case": permit.target.case,
                "candidate": permit.candidate,
                "evaluation_report": permit.evaluation_report,
                "approved_by": permit.approved_by.actor_id,
                "status": status,
                "issued_at": issued.isoformat(),
                "expires_at": expires.isoformat(),
                "revoked_at": None if record.revocation is None else record.revocation.revoked_at,
                "used_by_release": used_release.get(permit.permit_id),
            },
            [validity],
        )

    def refuse(r: Any) -> Row:
        row = _refused_row("permits", "release_permits", {"permit_id": r["permit_id"]}, src)
        return _own("permits", {**row.dimensions, "status": "unknown"}, row.values)

    out, bad = _rows_of(page, build, refuse)
    return total, out, bad


def permits(rm: ReadModels, q: PageQuery) -> RowsResponse:
    return _ledger_page(rm, "release_permits", lambda led, src, q: _permits(led, rm.paths, src, q), q)


# ----------------------------------------------------------------------------- experiments


def _experiment_row(r: Any, src: Sources) -> Row:
    sid = src.book.rows("ab_plans", {"plan_digest": r["plan_digest"]}, rows=1)
    src.use([sid])
    gen = (
        measured_value("route_generation", int(r["route_generation"]), "generation", [sid], src)
        if r["route_generation"] is not None
        else missing_value(
            "route_generation", "not_applicable", "generation", [sid], src, note="never run online"
        )
    )
    return _own(
        "experiments",
        {
            "plan_digest": r["plan_digest"],
            "experiment_id": r["experiment_id"],
            "case": r["case_id"],
            "registered_at": r["registered_at"],
            "online": "yes" if r["started_at"] else "no",
            "permit_id": r["permit_id"],
            "started_at": r["started_at"],
            "stop_kind": r["stop_kind"],
            "stopped_at": r["stopped_at"],
        },
        [measured_value("plan_version", int(r["version"]), "version", [sid], src), gen],
    )


def _experiments(led: LedgerReader, src: Sources, q: PageQuery) -> tuple[int | None, list[Row] | None, int]:
    if not (led.has("ab_plans") and led.has("ab_online_runs") and led.has("ab_online_stops")):
        return None, None, 0
    total = led.count("SELECT count(*) FROM ab_plans")
    rows = led.query(
        "SELECT p.plan_digest, p.experiment_id, p.version, p.case_id, p.registered_at, o.permit_id,"
        " o.route_generation, o.started_at, s.kind AS stop_kind, s.at AS stopped_at"
        " FROM ab_plans p LEFT JOIN ab_online_runs o ON o.plan_digest = p.plan_digest"
        " LEFT JOIN ab_online_stops s ON s.plan_digest = p.plan_digest"
        " ORDER BY p.registered_at DESC, p.plan_digest LIMIT ? OFFSET ?",
        [q.limit, q.offset],
    )
    if total is None or rows is None:
        return None, None, 0
    out, bad = _rows_of(
        rows,
        lambda r: _experiment_row(r, src),
        lambda r: _refused_row("experiments", "ab_plans", {"plan_digest": r["plan_digest"]}, src),
    )
    return total, out, bad


def experiments(rm: ReadModels, q: PageQuery) -> RowsResponse:
    return _ledger_page(rm, "ab_plans", _experiments, q)


# ----------------------------------------------------------------------------- candidates and cases


def candidate_item(
    rec: cand.CandidateRecord, paths: FactoryPaths, src: Sources, *, explanation_truncated: bool = False
) -> CandidateItem:
    ok = rec.integrity == "verified"
    sid = src.book.file(
        rec.path,
        rec.digest,
        kind="document",
        present=rec.integrity != "unreadable",
        note=None if ok else "the document is listed by its digest only: no field of it is shown",
    )
    src.use([sid])
    if not ok:
        reason = "integrity_mismatch" if rec.integrity == "digest_mismatch" else "unreadable"

        def refuse(metric: str, unit: str) -> Measure:
            return refused_measure(metric, reason, unit, [sid], src=src)  # type: ignore[arg-type]

        return CandidateItem(
            candidate=rec.digest,  # type: ignore[arg-type]
            integrity=rec.integrity,  # type: ignore[arg-type]
            registry_model=refuse("registry_model", "model_name"),
            registry_version=refuse("registry_version", "version"),
            inference_backend=refuse("inference_backend", "backend"),
            backend_format=refuse("backend_format", "format"),
            model_card=refuse("model_card", "digest"),
            explanation=refuse("explanation_status", "status"),
            explanation_reports=refuse("explanation_reports", "count"),
            source_ids=[sid],
        )
    registry_model = (
        measured_value("registry_model", rec.registry_name, "model_name", [sid], src)
        if rec.registry_name
        else missing_value(
            "registry_model", "not_recorded", "model_name", [sid], src, note="no registry entry recorded"
        )
    )
    registry_version = (
        measured_value("registry_version", rec.registry_version, "version", [sid], src)
        if rec.registry_version is not None
        else missing_value(
            "registry_version", "not_recorded", "version", [sid], src, note="no registry version recorded"
        )
    )
    if rec.backend is None:
        backend = missing_value("inference_backend", "not_recorded", "backend", [sid], src)
        fmt = missing_value("backend_format", "not_recorded", "format", [sid], src)
    else:
        legacy = rec.schema == "factory.candidate/v1"
        backend = measured_value(
            "inference_backend",
            rec.backend.get("kind", "legacy"),
            "backend",
            [sid],
            src,
            note="candidate.v1 records no backend: the per-case predictor it was frozen for loads it"
            if legacy
            else None,
        )
        fmt = measured_value("backend_format", rec.backend.get("format", "legacy"), "format", [sid], src)
    if rec.card_digest is not None and rec.card_path is not None:
        csid = src.book.file(rec.card_path, rec.card_digest, kind="file", note="Model Card (R02)")
        card = measured_value("model_card", rec.card_digest, "digest", [csid], src)
    else:
        card = missing_value(
            "model_card", "not_measured", "digest", [sid], src, note="pending: no Model Card was generated"
        )
    edir = paths.lineage / "docs" / cand.EXPLANATION_KIND
    esid = src.book.file(
        edir.relative_to(paths.root).as_posix(),
        None,
        kind="directory",
        present=edir.is_dir(),
        note="explanation reports attached to candidates",
    )
    n_reports = sum(rec.explanations.values())
    if n_reports:
        worst = max(rec.explanations, key=lambda k: cand.SEVERITY[k])
        explanation = measured_value(
            "explanation_status",
            worst,
            "status",
            [esid],
            src,
            n=n_reports,
            note="the worst status among the attached reports; a diagnostic, not an acceptance criterion",
        )
        reports = measured_value(
            "explanation_reports",
            n_reports,
            "count",
            [esid],
            src,
            n=n_reports,
            note=TRUNCATED if explanation_truncated else None,  # only the newest reports were read
        )
    elif explanation_truncated:  # reports may exist among those that were not read: not "none attached"
        explanation = missing_value(
            "explanation_status", "unavailable", "status", [esid], src, note=TRUNCATED
        )
        reports = missing_value("explanation_reports", "unavailable", "count", [esid], src, note=TRUNCATED)
    else:
        explanation = missing_value(
            "explanation_status",
            "not_measured",
            "status",
            [esid],
            src,
            n=0,
            note="pending: no explanation report is attached",
        )
        reports = missing_value(
            "explanation_reports", "not_measured", "count", [esid], src, n=0, note="no explanation report"
        )
    return CandidateItem(
        candidate=rec.digest,  # type: ignore[arg-type]
        integrity="verified",
        case=rec.case,  # type: ignore[arg-type]
        model_id=rec.model_id if rec.model_id and _model_name(rec.model_id) else None,
        schema_version=rec.schema if rec.schema and _schema_name(rec.schema) else None,
        created_at=parse_time(rec.created_at),
        registry_model=registry_model,
        registry_version=registry_version,
        inference_backend=backend,
        backend_format=fmt,
        model_card=card,
        explanation=explanation,
        explanation_reports=reports,
        source_ids=[sid],
    )


def _model_name(text: str) -> bool:
    from .vocab import is_name

    return is_name(text)


def _schema_name(text: str) -> bool:
    from .vocab import SCHEMA_NAME

    return SCHEMA_NAME.fullmatch(text) is not None


def candidates(rm: ReadModels, q: CaseFilterQuery) -> CandidatesResponse:
    src = Sources()
    result = cand.scan(rm.paths, rm.scan_limit)
    records = [r for r in result.records if q.case is None or r.case == q.case]
    store = rm.paths.lineage / "docs"
    tsid = src.book.file(
        store.relative_to(rm.paths.root).as_posix(),
        None,
        kind="directory",
        present=store.is_dir(),
        note="candidate documents (candidate-v1, candidate-v2)",
    )
    src.use([tsid])
    items = [
        candidate_item(r, rm.paths, src, explanation_truncated=result.explanation_truncated)
        for r in records[q.offset : q.offset + q.limit]
    ]
    if not store.is_dir():
        total = _total(None, [tsid], src)
        scanned = missing_value("scanned", "unavailable", "count", [tsid], src, note="no candidate store")
    elif q.case is None:
        total = _total(result.total, [tsid], src)  # the true number of documents (a directory listing)
        scanned = measured_value("scanned", result.scanned, "count", [tsid], src, n=result.scanned)
    elif result.truncated:  # a case's size is only known from the documents read
        total = missing_value("total", "unavailable", "count", [tsid], src, note=TRUNCATED)
        scanned = measured_value("scanned", result.scanned, "count", [tsid], src, n=result.scanned)
    else:
        total = _total(len(records), [tsid], src)
        scanned = measured_value("scanned", result.scanned, "count", [tsid], src, n=result.scanned)
    return CandidatesResponse(
        generated_at=utcnow(),
        sources=src.items(),
        total=total,
        offset=q.offset,
        limit=q.limit,
        items=items,
        scanned=scanned,
        truncated=result.truncated,
        truncation_note=TRUNCATED if result.truncated else None,
    )


def candidate(rm: ReadModels, digest: str) -> CandidateResponse | None:
    rec = cand.find(rm.paths, digest, rm.scan_limit)
    if rec is None:
        return None
    src = Sources()
    item = candidate_item(
        rec, rm.paths, src, explanation_truncated=cand.scan(rm.paths, rm.scan_limit).explanation_truncated
    )
    return CandidateResponse(generated_at=utcnow(), sources=src.items(), item=item)


def cases(rm: ReadModels) -> CasesResponse:
    dash = rm.dashboard.get()
    src = Sources(dash)
    result = cand.scan(rm.paths, rm.scan_limit)
    items = case_items(rm.paths, dash, result, src)
    store = rm.paths.lineage / "docs"
    tsid = src.book.file(
        store.relative_to(rm.paths.root).as_posix(),
        None,
        kind="directory",
        present=store.is_dir(),
        note="candidate documents (candidate-v1, candidate-v2)",
    )
    src.use([tsid])
    scanned = (
        measured_value("scanned", result.scanned, "count", [tsid], src, n=result.scanned)
        if store.is_dir()
        else missing_value("scanned", "unavailable", "count", [tsid], src, note="no candidate store")
    )
    return CasesResponse(
        generated_at=utcnow(),
        sources=src.items(),
        items=items,
        scanned=scanned,
        truncated=result.truncated,
        truncation_note=TRUNCATED if result.truncated else None,
        **_dash_header(dash),
    )


__all__ = [
    "budget",
    "candidate",
    "candidates",
    "cases",
    "drift",
    "experiments",
    "feedback",
    "inference",
    "jobs",
    "kill_switch",
    "marker",
    "operations",
    "overview",
    "permit_status",
    "permits",
    "releases",
    "review_queue",
]
