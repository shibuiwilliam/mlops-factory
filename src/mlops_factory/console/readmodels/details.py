"""The detail screens' read models (Y18, ADR-0073 decision 7).

Every detail is composed from the read models the list screens already use, limited to one id; nothing new is
read from disk and nothing is aggregated here. A detail answers `None` when the id names nothing the console
can read (the route then says 404). A store that cannot be read raises `StoreUnreadable` (the route says 503),
and a part of a page whose store could not be read is `None` in the answer: never a 404 and never "none", so
an id is never called unknown, and a list never called empty, because a table was unreadable.

A list that is capped keeps the NEWEST entries and lists them newest first (the answer says when older
ones were left out).

Reading is open (ADR-0072; no login). A detail shows no more than the lists do: the same typed rows, items and
measures, the same closed vocabularies.
"""

from __future__ import annotations

import contextlib
import re
from typing import get_args

from mlops_factory.contracts.base import CASES

from . import api, asyncjobs, pipelines, search
from .build import Sources, dash_row, marker, measure_of, own_row, parse_time, utcnow
from .dashboard import ReadModels, StoreUnreadable, releases_readable
from .detail_models import (
    CaseDetailResponse,
    ExperimentDetailResponse,
    JobDetailResponse,
    PermitDetailResponse,
    ReleaseDetailResponse,
    WorkflowDetailResponse,
)
from .ledger import JOB_COLUMNS, LedgerReader, open_reader
from .models import (
    CaseFilterQuery,
    PageQuery,
    Row,
    ScopeQuery,
    SourceItem,
)
from .scope import NONE, Selector
from .vocab import REQUEST_STATES
from .wf_common import has_table, query
from .wf_models import LoopQuery, Optimism, PipelineQuery

DETAIL_CAP = 10  # the newest entries of each list of a case's page
OPERATIONS_CAP = 50  # the operations that name one release
JOBS_CAP = 20  # the inference jobs listed on a release
PERMIT_ID_RX = re.compile(r"permit-[0-9a-f]{16}")
RELEASE_ID_RX = re.compile(r"rel-[0-9a-f]{64}")
WORKFLOW_ID_RX = re.compile(r"pipeline-(?:" + "|".join(CASES) + r")-[0-9]{10}-[0-9]{10}-[0-9]{9}")
LEDGER_JOB_RX = re.compile(r"job-[0-9a-f]{16}")
REQUEST_RX = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+){0,7}")
LOOP_RX = re.compile(r"exploop-([a-z0-9]+(?:-[a-z0-9]+){0,7})-([0-9]{1,4})")
_NO_ROWS = "the table or the ledger cannot be read"


DetailUnreadable = StoreUnreadable  # (the name the routes know it by)


def merged(*lists: list[SourceItem]) -> list[SourceItem]:
    """The sources of several answers, once each (a source id names one source in every answer)."""
    seen: dict[str, SourceItem] = {}
    for items in lists:
        for item in items:
            seen.setdefault(item.id, item)
    return list(seen.values())


def request_of_loop(loop_id: str) -> str | None:
    """The improvement request an experiment loop id (`exploop-<request>-<generation>`) belongs to."""
    m = LOOP_RX.fullmatch(loop_id)
    return m.group(1) if m else None


# ----------------------------------------------------------------------------- one case


def case_detail(rm: ReadModels, case: str) -> CaseDetailResponse | None:
    if case not in CASES:
        return None
    one = ScopeQuery(project=case)  # type: ignore[arg-type]
    cases = api.cases(rm, one)
    if len(cases.items) != 1:
        return None
    news = api.candidates(rm, CaseFilterQuery(project=case, limit=DETAIL_CAP + 1))  # type: ignore[arg-type]
    rel = api.releases(rm, PageQuery(project=case, limit=1))  # type: ignore[arg-type]  # (its routes)
    flow_q = PipelineQuery(project=case, limit=DETAIL_CAP + 1)  # type: ignore[arg-type]
    flows = pipelines.pipelines(rm, flow_q)
    loops = search.loops(rm, LoopQuery(project=case, limit=DETAIL_CAP + 1))  # type: ignore[arg-type]
    # the release records of the case, newest first: the dashboard lists them oldest first (by event
    # sequence), so the newest are the END of its list, and the newest record is the current one
    dash = rm.dashboard.get()
    src = Sources(dash)
    records, _unfiltered = api._dash_filter(dash, ("releases",), Selector(case))
    newest = records[::-1]
    return CaseDetailResponse(
        generated_at=utcnow(),
        sources=merged(cases.sources, news.sources, rel.sources, flows.sources, loops.sources, src.items()),
        item=cases.items[0],
        routes=rel.routes,
        releases=[dash_row(r, src) for r in newest[:DETAIL_CAP]],
        releases_more=len(newest) > DETAIL_CAP,
        # (a candidate list is read newest first; an empty one is "none" when its size is measured or there is
        # no candidate store at all, `not_recorded`; else a document is not read: "could not be read")
        candidates=news.items[:DETAIL_CAP]
        if news.items or news.total.state == "measured" or news.total.reason == "not_recorded"
        else None,
        candidates_more=len(news.items) > DETAIL_CAP,
        workflows=None if flows.items is None else flows.items[:DETAIL_CAP],
        workflows_more=len(flows.items or []) > DETAIL_CAP,
        loops=None if loops.items is None else loops.items[:DETAIL_CAP],
        loops_more=len(loops.items or []) > DETAIL_CAP,
    )


# ----------------------------------------------------------------------------- one release


def _slot(rows: list[Row], release: str) -> str:
    """Where the route of a case puts a release: `current`, `retained`, `not_routed`, or `unknown` when
    the route document could not be read or names no current release (that is not "the route does not
    name it")."""
    current = [r for r in rows if r.dimensions.get("role") == "current"]
    if not current or not any(r.dimensions.get("release_id") for r in current):
        return "unknown"
    named = {r.dimensions.get("role") for r in rows if r.dimensions.get("release_id") == release}
    return "current" if "current" in named else "retained" if "retained" in named else "not_routed"


def _route_unreadable(rows: list[Row]) -> bool:
    return any(v.state == "refused" for r in rows for v in r.values)


def release_detail(rm: ReadModels, release: str) -> ReleaseDetailResponse | None:
    if RELEASE_ID_RX.fullmatch(release) is None:
        return None
    src = Sources()
    dash = rm.dashboard.get()
    records_readable = releases_readable(dash)
    found = [r for r in dash.rows if r.section == "releases" and r.label("release_id") == release]
    # the newest record of the id (an id is written once per record; two records of one id are not expected)
    record = found[-1] if found else None
    with open_reader(rm.paths) as led:
        _total, ops, _bad = api._operations(
            led, src, active_only=False, limit=OPERATIONS_CAP + 1, offset=0, release=release
        )  # newest first: the newest 50 are kept
    all_routes = api._routes(rm.paths, src)
    routed = [r for r in all_routes if r.dimensions.get("release_id") == release]
    named = asyncjobs.job_refs(rm, "release_id", release, JOBS_CAP)
    nothing_names_it = (
        record is None and not ops and not routed and not named.async_ids and not named.batch_refs
    )
    if nothing_names_it:
        if (
            not records_readable
            or ops is None
            or named.async_ids is None
            or named.batch_refs is None
            or _route_unreadable(all_routes)
        ):
            raise StoreUnreadable("a source that could name this release cannot be read")
        return None
    operations = ops  # None: the operations could not be read
    newest_ops = operations or []
    case = record.label("case") if record is not None else None
    if case is None and newest_ops:
        case = newest_ops[0].dimensions.get("case")
    if case is None and routed:
        case = routed[0].dimensions.get("case")
    candidate = record.label("candidate") if record is not None else None
    if candidate is None and newest_ops:
        candidate = newest_ops[0].dimensions.get("candidate")
    permit = record.label("permit_id") if record is not None else None
    if permit is None and newest_ops:
        permit = next(
            (o.dimensions.get("permit_id") for o in newest_ops if o.dimensions.get("permit_id")), None
        )
    case_routes = [r for r in all_routes if r.dimensions.get("case") == case] if case in CASES else []
    slot = _slot(case_routes, release) if case in CASES else "unknown"
    permit_entry: Row | None = None
    permit_read = "not_named"
    if permit is not None and PERMIT_ID_RX.fullmatch(permit):
        with open_reader(rm.paths) as led:
            _t, rows, _b = api._permits(led, rm.paths, src, PageQuery(limit=1, offset=0), NONE, permit=permit)
        permit_read = "unreadable" if rows is None else "found" if rows else "absent"
        permit_entry = rows[0] if rows else None
    return ReleaseDetailResponse(
        generated_at=utcnow(),
        sources=src.items(),
        release=release,
        entry=dash_row(record, src) if record is not None else None,
        case=case if case in CASES else None,  # type: ignore[arg-type]
        candidate=candidate if isinstance(candidate, str) and cand_is_digest(candidate) else None,
        permit=permit if isinstance(permit, str) and PERMIT_ID_RX.fullmatch(permit) else None,
        slot=slot,  # type: ignore[arg-type]
        operations=None if operations is None else operations[:OPERATIONS_CAP],
        operations_more=len(newest_ops) > OPERATIONS_CAP,
        routes=case_routes,
        permit_entry=permit_entry,
        permit_read=permit_read,  # type: ignore[arg-type]
        async_jobs=named.async_ids,  # type: ignore[arg-type]
        batch_jobs=named.batch_refs,  # type: ignore[arg-type]
        jobs_more=named.more,
    )


def cand_is_digest(text: str) -> bool:
    from .vocab import DIGEST

    return DIGEST.fullmatch(text) is not None


# ----------------------------------------------------------------------------- one permit


def permit_detail(rm: ReadModels, permit: str) -> PermitDetailResponse | None:
    if PERMIT_ID_RX.fullmatch(permit) is None:
        return None
    src = Sources()
    with open_reader(rm.paths) as led:
        _total, rows, _bad = api._permits(
            led, rm.paths, src, PageQuery(limit=1, offset=0), NONE, permit=permit
        )
        if rows is None:
            raise StoreUnreadable(_NO_ROWS)
        if not rows:
            return None
        _t, ops, _b = api._operations(
            led, src, active_only=False, limit=OPERATIONS_CAP + 1, offset=0, permit=permit
        )  # newest first: the newest 50 are kept
    entry = rows[0]
    released: list[Row] | None
    try:
        dash = rm.dashboard.get()
        if releases_readable(dash):
            named = [r for r in dash.rows if r.section == "releases" and r.label("permit_id") == permit]
            released = [
                dash_row(r, src) for r in named[::-1]
            ]  # newest first (the dashboard lists oldest first)
        else:
            released = None
    except Exception:  # noqa: BLE001 - the release records could not be read: none are listed, which is not "none"
        released = None
    candidate = entry.dimensions.get("candidate")
    case = entry.dimensions.get("case")
    return PermitDetailResponse(
        generated_at=utcnow(),
        sources=src.items(),
        permit=permit,
        entry=entry,
        operations=None if ops is None else ops[:OPERATIONS_CAP],
        operations_more=len(ops or []) > OPERATIONS_CAP,
        releases=None if released is None else released[:DETAIL_CAP],
        releases_more=len(released or []) > DETAIL_CAP,
        candidate=candidate if isinstance(candidate, str) and cand_is_digest(candidate) else None,
        case=case if case in CASES else None,  # type: ignore[arg-type]
    )


# ----------------------------------------------------------------------------- one workflow


def _existing_jobs(led: LedgerReader, ids: list[str]) -> list[str] | None:
    """The ledger jobs among `ids` that exist; None when the jobs table cannot be read (never "none
    exist")."""
    if not ids:
        return []
    if not led.has("jobs"):
        return None
    marks = ",".join("?" for _ in ids)
    rows = led.query(f"SELECT job_id FROM jobs WHERE job_id IN ({marks})", ids)  # noqa: S608
    if rows is None:
        return None
    found = {str(r["job_id"]) for r in rows}
    return [i for i in ids if i in found]


def _loops_of_workflow(led: LedgerReader, workflow: str) -> list[str] | None:
    """The experiment loops whose search trials ran in this workflow (a `tuning_trial` names its
    workflow); None when the events cannot be read."""
    if not led.has("events"):
        return None
    rows = led.query(
        "SELECT DISTINCT entity_id FROM events WHERE entity = ? AND kind = 'tuning_trial'"
        " AND CASE WHEN json_valid(detail_json)"
        " THEN json_extract(detail_json, '$.workflow.workflow_id') END = ?"
        " ORDER BY entity_id",
        [search.EXPERIMENT, workflow],
    )
    if rows is None:
        return None
    return [str(r["entity_id"]) for r in rows if request_of_loop(str(r["entity_id"])) is not None]


def workflow_detail(rm: ReadModels, workflow: str) -> WorkflowDetailResponse | None:
    if WORKFLOW_ID_RX.fullmatch(workflow) is None:
        return None
    listed = pipelines.pipelines(rm, PipelineQuery(workflow=workflow, limit=1))  # type: ignore[arg-type]
    if listed.items is None:
        raise StoreUnreadable(_NO_ROWS)
    if not listed.items:
        return None
    item = listed.items[0]
    with open_reader(rm.paths) as led:
        job_ids = [
            s.job_id for s in item.stages if s.job_id is not None and LEDGER_JOB_RX.fullmatch(s.job_id)
        ]
        jobs = _existing_jobs(led, [j for j in dict.fromkeys(job_ids)])
        loops = _loops_of_workflow(led, workflow)
    return WorkflowDetailResponse(
        generated_at=utcnow(),
        sources=listed.sources,
        item=item,
        temporal=listed.temporal,
        stage_jobs=jobs,  # type: ignore[arg-type]
        experiment_loops=loops,  # type: ignore[arg-type]
    )


# ----------------------------------------------------------------------------- one improvement request


def _existing_workflows(led: LedgerReader, ids: list[str]) -> list[str] | None:
    """The workflows among `ids` that have events; None when the events cannot be read."""
    ids = [i for i in dict.fromkeys(ids) if WORKFLOW_ID_RX.fullmatch(i)]
    if not ids:
        return []
    if not led.has("events"):
        return None
    marks = ",".join("?" for _ in ids)
    rows = led.query(
        f"SELECT DISTINCT entity_id FROM events WHERE entity = ? AND entity_id IN ({marks})",  # noqa: S608
        [pipelines.ENTITY, *ids],
    )
    if rows is None:
        return None
    found = {str(r["entity_id"]) for r in rows}
    return [i for i in ids if i in found]


def _request_budget(rm: ReadModels, request: str, src: Sources) -> list[Row] | None:
    """The budget rows of the scope `request:<id>`: limit, committed, held and remaining of a dimension, from
    the dashboard's budget rows (not recomputed). The scope is not a dimension of the row: it is this page.
    None when the dashboard could not be read (the budget is then not "empty")."""
    try:
        dash = rm.dashboard.get()
    except Exception:  # noqa: BLE001 - no dashboard: the budget is unknown (the page says so), the rest is shown
        return None
    if not dash.snapshot.get("present") or any(
        str(p).startswith("section_failed: budget") for p in dash.problems
    ):
        return None
    out: list[Row] = []
    for r in dash.rows:
        if r.section == "budget" and r.label("scope") == f"request:{request}":
            out.append(
                own_row(
                    "budget",
                    "budget",
                    {"dimension": r.label("dimension")},
                    [measure_of(v, src) for v in r.values],
                )
            )
    return out


def experiment_detail(rm: ReadModels, request: str) -> ExperimentDetailResponse | None:
    from mlops_factory.loops.experiment import store as exp_store

    if REQUEST_RX.fullmatch(request) is None or len(request) > 64:
        return None
    src = Sources()
    loops_out = []
    searches_out = []
    trial_workflows: list[str] = []
    case: str | None = None
    state: str | None = None
    created = updated = None
    with open_reader(rm.paths) as led:
        if not led.has("events"):
            raise StoreUnreadable(_NO_ROWS)
        ledger = search._ledger(led)
        try:
            ids = exp_store.loops_for(ledger, request)
        except Exception:  # noqa: BLE001 - the events table could not be read
            raise StoreUnreadable(_NO_ROWS) from None
        for lid in ids:
            stamps = led.query(
                "SELECT"
                " (SELECT ts FROM events WHERE entity = ? AND entity_id = ? ORDER BY seq LIMIT 1)"
                " AS first_ts,"
                " (SELECT ts FROM events WHERE entity = ? AND entity_id = ? ORDER BY seq DESC LIMIT 1)"
                " AS last_ts",
                [search.EXPERIMENT, lid, search.EXPERIMENT, lid],
            )
            first, last = (stamps[0]["first_ts"], stamps[0]["last_ts"]) if stamps else (None, None)
            try:
                item = search._loop_item(search.EXPERIMENT, lid, first, last, led, src)
            except Exception:  # noqa: BLE001 - one unreadable loop must not hide the others
                recorded = search.recorded_search(led, search.EXPERIMENT, lid)
                item = search._refused_loop(search.EXPERIMENT, lid, src, recorded)
            loops_out.append(item)
            # a search, or a loop of which it cannot be told: never left out as if there were none
            if item.searched is not False:
                searched = search._refused_search(lid, src, item.searched)
                if item.searched and item.integrity == "ok":
                    with contextlib.suppress(Exception):  # (it stays listed as unreadable)
                        searched = search._search_item(exp_store.fold(ledger, lid), rm.paths, src)
                searches_out.append(searched)
                trial_workflows += [t.workflow_id for t in searched.trials if t.workflow_id]
            if item.case is not None:
                case = item.case
        # the request's own row: a table that cannot be read leaves the state "not recorded", and when there
        # is no loop either, nothing can be said of the request (503), not "no such request"
        rows = (
            led.query(
                "SELECT case_id, state, created_at, updated_at FROM requests WHERE request_id = ?", [request]
            )
            if led.has("requests")
            else None
        )
        if rows:
            case = case or (str(rows[0]["case_id"]) if rows[0]["case_id"] in CASES else None)
            state = str(rows[0]["state"]) if rows[0]["state"] in REQUEST_STATES else None
            created, updated = parse_time(rows[0]["created_at"]), parse_time(rows[0]["updated_at"])
        elif not ids:
            if rows is None:
                raise StoreUnreadable(_NO_ROWS)
            return None
        workflows = _existing_workflows(led, [w for w in trial_workflows if w])
    return ExperimentDetailResponse(
        generated_at=utcnow(),
        sources=src.items(),
        case=case if case in CASES else None,  # type: ignore[arg-type]
        request_state=state,  # type: ignore[arg-type]
        created_at=created,
        updated_at=updated,
        loops=loops_out,
        searches=searches_out,
        budget=_request_budget(rm, request, src),
        workflows=workflows,  # type: ignore[arg-type]
        optimism_notice=get_args(Optimism)[0],
    )


# ----------------------------------------------------------------------------- one job


def _workflows_of_job(led: LedgerReader, job: str) -> list[str] | None:
    """The workflows whose stage events name this ledger job; None when the events cannot be read."""
    if not led.has("events"):
        return None
    rows = led.query(
        "SELECT DISTINCT entity_id FROM events WHERE entity = ? AND kind = 'stage_recorded'"
        " AND CASE WHEN json_valid(detail_json) THEN json_extract(detail_json, '$.job_id') END = ?"
        " ORDER BY entity_id",
        [pipelines.ENTITY, job],
    )
    if rows is None:
        return None
    return [str(r["entity_id"]) for r in rows if WORKFLOW_ID_RX.fullmatch(str(r["entity_id"]))]


def job_detail(rm: ReadModels, job: str) -> JobDetailResponse | None:
    src = Sources()
    if LEDGER_JOB_RX.fullmatch(job):
        with open_reader(rm.paths) as led:
            if not led.has("jobs"):
                raise StoreUnreadable(_NO_ROWS)
            rows = led.query(f"SELECT {JOB_COLUMNS} FROM jobs WHERE job_id = ?", [job])  # noqa: S608
            if rows is None:
                raise StoreUnreadable(_NO_ROWS)
            if not rows:
                return None
            try:
                row = api._job_row(rows[0], src)
            except Exception:  # noqa: BLE001 - one unreadable row is shown as a refused row, not as a missing job
                row = api._refused_row("jobs", "jobs", {"job_id": job}, src)
            flows = _workflows_of_job(led, job)
        return JobDetailResponse(
            generated_at=utcnow(),
            sources=src.items(),
            kind="ledger",
            ledger_job=row,
            async_job=None,
            batch_job=None,
            workflows=flows,  # type: ignore[arg-type]
        )
    if asyncjobs.ASYNC_JOB_RX.fullmatch(job):
        found = asyncjobs.async_job(rm, job, src)
        if found is None:
            return None
        return JobDetailResponse(
            generated_at=utcnow(),
            sources=src.items(),
            kind="async",
            ledger_job=None,
            async_job=found,
            batch_job=None,
            workflows=[],
        )
    batch = asyncjobs.batch_job(rm, job, src)
    if batch is None:
        return None
    return JobDetailResponse(
        generated_at=utcnow(),
        sources=src.items(),
        kind="batch",
        ledger_job=None,
        async_job=None,
        batch_job=batch,
        workflows=[],
    )


__all__ = [
    "DetailUnreadable",
    "case_detail",
    "experiment_detail",
    "has_table",
    "job_detail",
    "marker",
    "permit_detail",
    "query",
    "release_detail",
    "request_of_loop",
    "workflow_detail",
]
