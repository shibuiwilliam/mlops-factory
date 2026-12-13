"""Pipeline workflows for the console (Y05): state, stages, cache hits, time and memory.

Sources, in order of authority:

* the control ledger's mirror of each workflow (`events` of entity `pipeline_workflow`: started, one event
  per stage, finished; written by the workflow's `record_outcome` activity, codes and digests only);
* the stage jobs of the ledger (`jobs`: the measured wall time and peak RSS of a stage that ran);
* the latest runner record of each case (`.factory/work/<case>/pipeline-run.json`; only its closed fields);
* the supervised Temporal server's record and process (never a network call).

Temporal's own execution history (payloads, activity errors, exception messages) is not read: it can hold
whatever an activity was given, and the ledger already holds what the console may show. A link to the
loopback Temporal UI is offered as text.

A cache hit is not a training: its `trained` is false, it adds nothing to `training_runs`, and it has no
time or memory (they are `not_applicable`, never 0).
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Sequence
from typing import Any

from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.paths import FactoryPaths

from .build import Sources, marker, measured_value, missing_value, refused_measure, utcnow
from .dashboard import ReadModels
from .files import directory_state, record_refused, there
from .ledger import LedgerReader, open_reader
from .models import Measure
from .scope import scope_of, select
from .vocab import WORKFLOW_PATTERN, case_names, case_word
from .wf_common import (
    as_int,
    as_number,
    as_time,
    count_of,
    json_object,
    literal_words,
    number_measure,
    read_regular_file,
    shaped,
    shaped_or_none,
    word_or,
    word_or_none,
)
from .wf_models import (
    CacheStateName,
    PipelineQuery,
    PipelinesResponse,
    RunnerRecordItem,
    StageBudget,
    StageItem,
    StageName,
    StageReason,
    TemporalInfo,
    WorkflowItem,
    WorkflowReason,
)

ENTITY = "pipeline_workflow"
STAGE_OPERATION = "pipeline.stage"  # `orchestration.activities.OPERATION_NAME` (a test compares them)
STAGE_ORDER: tuple[str, ...] = literal_words(StageName)
MAX_EVENTS_PER_WORKFLOW = 400
WORKFLOW_RX = re.compile(WORKFLOW_PATTERN)
DIGEST_RX = re.compile(r"sha256:[0-9a-f]{64}")
# a Temporal run id (Y42)
RUN_RX = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
JOB_RX = re.compile(r"job-[0-9a-f]{16}")
FINISHED = ("succeeded", "failed", "stopped", "cancelled")
UNREADABLE = "the table or the ledger cannot be read"
NOTE_ALIVE = "recorded process alive; gRPC not probed"
NOTE_NO_UI = "the Temporal server record names no loopback UI address"
NOTE_STOPPED = "the Temporal server is not running: workflow history is not live"
NOTE_UNKNOWN = "the Temporal server state cannot be established"
_STAGE_REASONS = literal_words(StageReason)
_WORKFLOW_REASONS = literal_words(WorkflowReason)
_CACHE_STATES = literal_words(CacheStateName)
_BUDGETS = literal_words(StageBudget)
_CASES = frozenset(CASES)


def _like(text: str) -> str:
    """`text` as a literal in a LIKE pattern (`ESCAPE '\\'`): `_` is a wildcard there."""
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _case_of(workflow_id: str, detail_case: object) -> str | None:
    """The case a workflow belongs to: its id names it; the event's own `case` must agree."""
    if not WORKFLOW_RX.fullmatch(workflow_id):
        return case_word(detail_case)
    return case_word(workflow_id.split("-")[1])  # (a workflow of the old name is a workflow of the same case)


# ----------------------------------------------------------------------------- the Temporal server


def temporal_info(paths: FactoryPaths) -> tuple[TemporalInfo, str | None]:
    """The server's state and, when it runs, the loopback UI base. The record and the process are read;
    nothing is started, stopped or called. A record that is not a plain file is not opened: `unreadable`."""
    try:
        from mlops_factory.orchestration import runtime

        # the owner reads the server record whatever it is (a pipe would block it for ever): looked at first
        record = paths.factory / "temporal" / runtime.layout_for(paths.factory).state.name
        if record_refused(paths.factory, record):
            return TemporalInfo(server="unreadable", note=NOTE_UNKNOWN), None
        status = runtime.server_status(paths.factory, check_endpoint=False)
    except Exception:  # noqa: BLE001 - the console must not fail because the record cannot be read
        return TemporalInfo(server="unreadable", note=NOTE_UNKNOWN), None
    state = word_or(status.get("state"), ("running", "stale", "stopped", "unknown"), "unreadable")
    ui_port = as_int(status.get("ui_port"), 1, 65535)
    host = status.get("host")
    base = f"http://127.0.0.1:{ui_port}" if state == "running" and ui_port and host == "127.0.0.1" else None
    if state == "running":
        note = NOTE_ALIVE if base is not None else NOTE_NO_UI
    elif state in ("stale", "stopped"):
        note = NOTE_STOPPED
    else:
        note = NOTE_UNKNOWN
    return TemporalInfo(server=state, ui_url=base, note=note), base  # ty: ignore[invalid-argument-type]


# ----------------------------------------------------------------------------- stage jobs


def _job_resources(
    led: LedgerReader, job_ids: Sequence[str]
) -> dict[str, tuple[float | int | None, float | int | None]]:
    """`{job id: (wall seconds, peak RSS MiB)}` of stage jobs, only the two numbers of `resources`."""
    out: dict[str, tuple[float | int | None, float | int | None]] = {}
    if not job_ids or not led.has("jobs"):
        return out
    marks = ",".join("?" for _ in job_ids)
    rows = led.query(f"SELECT job_id, result_json FROM jobs WHERE job_id IN ({marks})", list(job_ids))  # noqa: S608
    for r in rows or []:
        doc = json_object(r["result_json"])
        res = doc.get("resources") if doc else None
        if isinstance(res, dict):
            out[str(r["job_id"])] = (as_number(res.get("wall_seconds")), as_number(res.get("peak_rss_mib")))
    return out


def _active_stage_runs(led: LedgerReader) -> dict[str, int]:
    """`{case: seq of the newest workflow event of the case}` for the cases that have a stage job planned,
    reserved or running now: only the newest workflow of such a case can be the one that job belongs to."""
    if not led.has("jobs"):
        return {}
    rows = led.query(
        "SELECT DISTINCT case_id FROM jobs WHERE operation=? AND state IN ('planned','reserved','running')",
        [STAGE_OPERATION],
    )
    out: dict[str, int] = {}
    for r in rows or []:
        case = case_word(r["case_id"])
        if case is None:
            continue
        for name in case_names(case):
            found = led.query(
                "SELECT MAX(seq) AS newest FROM events WHERE entity = ? AND entity_id LIKE ? ESCAPE '\\'",
                [ENTITY, f"pipeline-{_like(name)}-%"],
            )
            newest = found[0]["newest"] if found else None  # (NULL: no workflow of this name)
            if isinstance(newest, int):
                out[case] = max(out.get(case, 0), newest)
    return out


# ----------------------------------------------------------------------------- one workflow


class _Unreadable(Exception):
    pass


def _fold(rows: Sequence[sqlite3.Row]) -> dict[str, Any]:
    """The latest run of one workflow from its events (`_Unreadable` for an event that cannot be read)."""
    runs: dict[str, dict[str, Any]] = {}
    for r in rows:
        detail = json_object(r["detail_json"])
        if detail is None:
            raise _Unreadable
        run = runs.setdefault(
            str(detail.get("run_id", "")), {"last": 0, "stages": {}, "run_id": str(detail.get("run_id", ""))}
        )
        run["last"] = int(r["seq"])
        kind = r["kind"]
        if kind == "workflow_started":
            run["started_at"] = as_time(r["ts"])
        elif kind == "stage_recorded":
            stage = detail.get("stage")
            if isinstance(stage, str) and stage in STAGE_ORDER:
                run["stages"][stage] = detail
        elif kind == "workflow_finished":
            run["finished"] = detail
            run["ended_at"] = as_time(r["ts"])
        for key in ("case", "request_digest", "attempt"):
            if key in detail:
                run[key] = detail[key]
    if not runs:
        raise _Unreadable
    return max(runs.values(), key=lambda run: run["last"])


def _stage_item(
    stage: str,
    detail: dict[str, Any] | None,
    *,
    running: bool,
    sid: str,
    src: Sources,
    resources: dict[str, tuple[float | int | None, float | int | None]],
) -> StageItem:
    if detail is None:
        why: Any = "not_recorded"
        return StageItem(
            stage=stage,  # ty: ignore[invalid-argument-type]
            status="running" if running else "pending",
            trained=False,
            wall_seconds=missing_value("wall_seconds", why, "seconds", [sid], src),
            peak_rss_mib=missing_value("peak_rss_mib", why, "mib", [sid], src),
        )
    status = word_or(detail.get("status"), ("ran", "hit", "failed", "cancelled"), "unknown")
    job = shaped(detail.get("job_id"), [JOB_RX])
    if status == "hit":
        note = "cache hit: reused from the stage cache, nothing ran"
        wall = missing_value("wall_seconds", "not_applicable", "seconds", [sid], src, note=note)
        rss = missing_value("peak_rss_mib", "not_applicable", "mib", [sid], src, note=note)
    else:
        found = resources.get(str(detail.get("job_id")), (None, None))
        wall = number_measure("wall_seconds", found[0], "seconds", sid, src, reason="unavailable")
        rss = number_measure("peak_rss_mib", found[1], "mib", sid, src, reason="unavailable")
    return StageItem(
        stage=stage,  # ty: ignore[invalid-argument-type]
        status=status,  # ty: ignore[invalid-argument-type]
        reason=word_or_none(detail.get("reason"), _STAGE_REASONS)  # ty: ignore[invalid-argument-type]
        or ("other" if detail.get("reason") else None),
        cache=word_or_none(detail.get("cache"), _CACHE_STATES),  # ty: ignore[invalid-argument-type]
        cache_key_digest=shaped_or_none(detail.get("cache_key"), [DIGEST_RX]),
        # a cache hit is never a training, whatever a stored event claims
        trained=status == "ran" and stage == "train" and detail.get("trained") is True,
        budget=word_or_none(detail.get("budget"), _BUDGETS),  # ty: ignore[invalid-argument-type]
        quarantined=bool(detail.get("quarantined")),
        job_id=job,
        wall_seconds=wall,
        peak_rss_mib=rss,
    )


def _workflow_item(
    workflow_id: str,
    rows: Sequence[sqlite3.Row],
    led: LedgerReader,
    src: Sources,
    *,
    active: dict[str, int],
    ui_base: str | None,
) -> WorkflowItem:
    sid = src.book.rows("events", {"entity": "pipeline_workflow"}, rows=len(rows))
    src.use([sid])
    ref = shaped(workflow_id, [WORKFLOW_RX]) or marker(workflow_id)
    run = _fold(rows)
    case = _case_of(workflow_id, run.get("case"))
    recorded = run["stages"]
    job_ids = [str(d.get("job_id")) for d in recorded.values() if isinstance(d.get("job_id"), str)]
    resources = _job_resources(led, job_ids)
    finished = run.get("finished")
    end_state = word_or_none(finished.get("state"), FINISHED) if finished else None
    # `running` needs a fact: a stage job of this case is active now and this is the case's newest workflow.
    # A workflow with no recorded end and no such job is `unfinished` (between stages, or its worker is gone).
    is_running = case is not None and active.get(case) == run["last"]
    if end_state is not None:
        status = end_state
    elif is_running:
        status = "running"
    else:
        status = "unfinished"
    first_open = next((s for s in STAGE_ORDER if s not in recorded), None)
    stages = [
        _stage_item(
            s,
            recorded.get(s),
            running=(status == "running" and s == first_open),
            sid=sid,
            src=src,
            resources=resources,
        )
        for s in STAGE_ORDER
    ]
    reason = None
    if finished and finished.get("reason") is not None:
        reason = word_or(finished.get("reason"), _WORKFLOW_REASONS)
    attempt = as_int(run.get("attempt"), 1, 1000)
    link = f"{ui_base}/namespaces/default/workflows/{ref}" if ui_base and WORKFLOW_RX.fullmatch(ref) else None
    return WorkflowItem(
        workflow_id=ref,
        case=case if case in _CASES else None,  # ty: ignore[invalid-argument-type]
        status=status,  # ty: ignore[invalid-argument-type]
        reason=reason,  # ty: ignore[invalid-argument-type]
        attempt=attempt,
        started_at=run.get("started_at"),
        ended_at=run.get("ended_at"),
        request_digest=shaped_or_none(run.get("request_digest"), [DIGEST_RX]),
        training_runs=measured_value(
            "training_runs", sum(1 for s in stages if s.trained), "count", [sid], src
        ),
        cache_hits=measured_value(
            "cache_hits", sum(1 for s in stages if s.status == "hit"), "count", [sid], src
        ),
        stages=stages,
        temporal_ui=link,
        # the run the ledger's events of this latest run name (Y42); a run id of another shape is not offered
        run_id=run["run_id"] if RUN_RX.fullmatch(run["run_id"]) else None,
        source_ids=[sid],
    )


def _refused_item(workflow_id: str, src: Sources) -> WorkflowItem:
    sid = src.book.rows("events", {"entity": "pipeline_workflow"})
    src.use([sid])
    ref = shaped(workflow_id, [WORKFLOW_RX]) or marker(workflow_id)
    bad = refused_measure("training_runs", "unreadable", "count", [sid], src=src)
    return WorkflowItem(
        workflow_id=ref,
        integrity="unreadable",
        status="unreadable",
        training_runs=bad,
        cache_hits=refused_measure("cache_hits", "unreadable", "count", [sid], src=src),
        stages=[],
        source_ids=[sid],
    )


# ----------------------------------------------------------------------------- the runner records


def _runner_record(paths: FactoryPaths, case: str, src: Sources) -> RunnerRecordItem | None:
    path = paths.work / case / "pipeline-run.json"
    # only a record that is not there is absent. One below a link (`.factory` or lower), or one that is a
    # link, a pipe or anything else that is not read (not a plain file, too long, not openable), is shown as
    # unreadable, never as absent (Y38)
    below = directory_state(paths.factory, path.parent)[0]
    data = read_regular_file(path) if below == "present" else None
    unread = data is None and (below in ("refused", "unreadable") or (below == "present" and there(path)))
    sid = src.book.file(
        f".factory/work/{case}/pipeline-run.json",
        None,
        present=data is not None or unread,
        note="stage run record (runner)",
    )
    src.use([sid])
    if data is None and not unread:
        return None
    doc = None if data is None else json_object(data)
    if doc is None:
        bad = refused_measure("exit_code", "unreadable", "code", [sid], src=src)
        return RunnerRecordItem(
            case=case,  # ty: ignore[invalid-argument-type]
            integrity="unreadable",
            exit_code=bad,
            training_runs=refused_measure("training_runs", "unreadable", "count", [sid], src=src),
            wall_seconds=refused_measure("wall_seconds", "unreadable", "seconds", [sid], src=src),
            ran_stages=[],
            cache_hit_stages=[],
            source_ids=[sid],
        )

    def stages(key: str) -> list[Any]:
        raw = doc.get(key)
        return [s for s in STAGE_ORDER if isinstance(raw, list) and s in raw]

    state = word_or_none(doc.get("state"), FINISHED)
    return RunnerRecordItem(
        case=case,  # ty: ignore[invalid-argument-type]
        workflow_id=shaped(doc.get("workflow_id"), [WORKFLOW_RX]),
        status=state,  # ty: ignore[invalid-argument-type]
        started_at=as_time(doc.get("started_at")),
        exit_code=number_measure("exit_code", as_int(doc.get("exit_code"), -255, 255), "code", sid, src),
        training_runs=number_measure(
            "training_runs", as_int(doc.get("training_runs"), 0, 100), "count", sid, src
        ),
        wall_seconds=number_measure("wall_seconds", doc.get("wall_seconds"), "seconds", sid, src),
        ran_stages=stages("ran"),
        cache_hit_stages=stages("cache_hits"),
        source_ids=[sid],
    )


# ----------------------------------------------------------------------------- the endpoint


def pipelines(rm: ReadModels, q: PipelineQuery) -> PipelinesResponse:
    paths = rm.paths
    src = Sources()
    temporal, ui_base = temporal_info(paths)
    table_sid = src.book.rows("events", {"entity": "pipeline_workflow"})
    src.use([table_sid])
    sel = select(rm, q)
    where = ["entity = ?"]
    args: list[Any] = [ENTITY]
    if q.workflow is not None:
        where.append("entity_id = ?")
        args.append(q.workflow)
    if sel.project is not None:  # a workflow id names its case; one named by `workflow` must be the project's
        names = case_names(sel.project)  # the workflows of the old name and of the new one
        where.append("(" + " OR ".join("entity_id LIKE ? ESCAPE '\\'" for _ in names) + ")")
        args.extend(f"pipeline-{_like(n)}-%" for n in names)
    clause = " AND ".join(where)
    items: list[WorkflowItem] | None = None
    total: Measure
    bad = 0
    with open_reader(paths) as led:
        n = (
            led.count(f"SELECT COUNT(DISTINCT entity_id) FROM events WHERE {clause}", args)  # noqa: S608
            if led.has("events")
            else None
        )
        heads = (
            led.query(
                f"SELECT entity_id, MAX(seq) AS last FROM events WHERE {clause}"  # noqa: S608
                " GROUP BY entity_id ORDER BY last DESC LIMIT ? OFFSET ?",
                [*args, q.limit, q.offset],
            )
            if n is not None
            else None
        )
        if heads is not None:
            items = []
            active = _active_stage_runs(led)
            for h in heads:
                wid = str(h["entity_id"])
                rows = led.query(
                    "SELECT seq, ts, kind, detail_json FROM events WHERE entity = ? AND entity_id = ?"  # noqa: S608
                    f" ORDER BY seq LIMIT {MAX_EVENTS_PER_WORKFLOW}",
                    [ENTITY, wid],
                )
                try:
                    if rows is None:
                        raise _Unreadable
                    items.append(
                        _workflow_item(
                            wid,
                            rows,
                            led,
                            src,
                            active=active,
                            ui_base=ui_base,
                        )
                    )
                except (_Unreadable, ValueError, TypeError, KeyError, OverflowError):
                    items.append(_refused_item(wid, src))
                    bad += 1
        total = (
            missing_value("total", "unavailable", "count", [table_sid], src, note=UNREADABLE)
            if heads is None or n is None
            else measured_value("total", n, "count", [table_sid], src, n=n)
        )
    records = [
        r
        for c in CASES
        if (sel.project is None or c == sel.project) and (r := _runner_record(paths, c, src)) is not None
    ]
    return PipelinesResponse(
        generated_at=utcnow(),
        sources=src.items(),
        # one Temporal server serves every case: its state is shown as it is; a pipeline trains every model
        scope=scope_of(sel, ["temporal"], model_attributed=False),
        total=total,
        offset=q.offset,
        limit=q.limit,
        refused=count_of("refused", bad, table_sid, src),
        temporal=temporal,
        items=items,
        last_runs=records,
    )


__all__ = ["pipelines", "temporal_info"]
