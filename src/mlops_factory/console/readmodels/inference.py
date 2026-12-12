"""The Inference supplement of the console (Y36, ADR-0077, design 17 section 8.6): the answered attempts
by candidate, release and backend, the job results of the batch and asynchronous stores, and the explanation
state of the candidates. View only, aggregates only: no request, no id of one, no input and no output.

What the groups count (`inference_reads`, the writers' own records):

* an **attempt** is one answered attempt of a request that was reserved (`serving.records`): `ok` (the
  successful responses), `error` (a predictor failure or a timeout) or `rejected` (an input the predictor
  refused). A request refused before its reservation leaves no record and is in no count;
* **provenance** (`live` or `simulated`) follows the dashboard's rule (`obs.dashboard.collect`); the two are
  never put in one group. A request whose A/B plan cannot be read is neither: it is unassigned;
* the **backend** is not part of an attempt's record. It is what the candidate's document records (the loader
  refuses another one), read as the Models screen reads it;
* latency is a nearest-rank percentile of the successful attempts of the group, as the dashboard computes it.

Never a part shown as the whole: when a record that cannot be assigned or read may belong to a group, its
counts are lower bounds (a 0 is then not shown as measured) and its rate and latencies are withheld; when the
model's candidates may be incomplete, no number is measured; a store that is not read is never "none".
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, get_args

from mlops_factory.caseids import ACTIVE_CASES as CASES

from . import candidates as cand
from . import inference_models as im
from . import inference_reads as reads
from .api import OUTSIDE, TRUNCATED, candidate_item
from .build import Sources, dim_value, measured_value, missing_value, refused_measure, utcnow
from .dashboard import ReadModels
from .models import Measure, PageQuery
from .scope import Selector, attributed_records, scope_of, select

# the fixed phrases of this module (each is in `vocab.NOTE_PHRASES`)
AT_LEAST = "at least this many: records that cannot be assigned or used may belong here"
NOT_ESTABLISHED = "not established: records that cannot be assigned or used may belong here"
WITHHELD = "not shown: a record this value rests on may be missing or cannot be used"
NOT_ONE_CANDIDATE = "several candidates, or one that cannot be read"
NOT_RECORDED_STORE = "the store of these records does not exist: nothing was recorded"
NOT_COMPUTED = "more records than the console aggregates: not computed"
NOT_READ = "refused or unreadable: not read"
ONLY_OVER_BOUND = "given only when the ledger holds more attempts than are aggregated"
ONLY_OVER_JOBS = "given only when a store holds more jobs than are counted"
NO_ONLINE_LOG = "the online explanation log does not exist: nothing was logged"
NO_FAILED_COUNT = "a job of this group records no number of failed rows"
NOT_IN_STORE = "candidate not in the lineage store"
NO_OK = "no ok prediction"
ERROR_RATE = "(errors+timeouts)/attempts"
TIMEOUT_NOTE = "worker 504 (inference timeout)"
REJECTED_NOTE = "4xx: input refused"
NEAREST = "nearest-rank"
SMALL_P95 = "nearest-rank p95 is the maximum (fewer than 20 observations)"
P95_MIN_N = 20
# above this many different kinds of unassigned attempts, each group is taken to be open to them
UNASSIGNED_KINDS = 200

NOTE_ATTEMPTS = "inference attempts of the control ledger (read only)"
NOTE_BATCH = "batch jobs of the control ledger (read only)"
NOTE_ASYNC = "asynchronous job store"
NOTE_ONLINE = "online explanation log (read only)"

BATCH_STATUSES: tuple[str, ...] = get_args(im.BatchStatus)
ASYNC_STATUSES: tuple[str, ...] = get_args(im.AsyncStatus)
_CASE_ORDER = {case: n for n, case in enumerate(CASES)}


def _row_id(*parts: object) -> str:
    return "row-" + hashlib.sha256(json.dumps(parts, default=str).encode()).hexdigest()[:12]


def nearest_rank(ordered: Sequence[float], q: float) -> float:
    """The value at rank ceil(q*n) of an ascending list (the rule of the dashboard's `quantile_disc`)."""
    n = len(ordered)
    return ordered[max(1, n - math.floor(n - q * n)) - 1]


@dataclass(frozen=True)
class _Values:
    """The measures of one answer. `why` is set when the selected model's candidates may be incomplete: then
    no number that rests on them is measured."""

    src: Sources
    sid: str
    why: str | None = None


def _tally(metric: str, value: int, v: _Values, *, lower: bool = False, note: str | None = None) -> Measure:
    """A count. `lower`: records that cannot be assigned may belong to it, so it is a lower bound, and a 0 is
    not established."""
    if v.why is not None:
        return missing_value(metric, "unavailable", "count", [v.sid], v.src, note=v.why)
    if lower:
        if value > 0:
            return measured_value(metric, value, "count", [v.sid], v.src, note=AT_LEAST)
        return missing_value(metric, "unavailable", "count", [v.sid], v.src, note=NOT_ESTABLISHED)
    return measured_value(metric, value, "count", [v.sid], v.src, note=note)


def _absent(metric: str, state: str, v: _Values, unit: str = "count") -> Measure:
    """The value of a store that gives none: not recorded when it is not there, refused when it is not read,
    unavailable when it holds more than is aggregated. Never 0."""
    if state == "missing":
        return missing_value(metric, "not_recorded", unit, [v.sid], v.src, note=NOT_RECORDED_STORE)
    if state == "over_bound":
        return missing_value(metric, "unavailable", unit, [v.sid], v.src, note=NOT_COMPUTED)
    return refused_measure(metric, "unreadable", unit, [v.sid], note=NOT_READ, src=v.src)


def _why_not_read(state: str, read: str) -> str:
    """The note of a source: what was read, or why nothing of it was. Only the note of a `missing` store may
    read as "not found": the view tells the other states apart by their notes (`SourcesPanel`)."""
    return {"present": read, "missing": NOT_RECORDED_STORE, "over_bound": NOT_COMPUTED}.get(state, NOT_READ)


def _table_source(src: Sources, table: str, state: str, note: str) -> str:
    """The source of a table: present only when it was read."""
    if state == "present":
        sid = src.book.rows(table, note=note)
    else:
        sid = src.book.table(table, present=False, note=_why_not_read(state, note))
    src.use([sid])
    return sid


def _adopt(src: Sources, other: Sources, measure: Measure) -> Measure:
    """A measure built with other sources, with the sources it names added to this answer."""
    for sid in measure.source_ids:
        src.use([src.book.add(other.book.get(sid))])
    return measure


class _CandidateReader:
    """The candidate documents as the Models screen reads them, looked up by digest."""

    def __init__(self, rm: ReadModels, src: Sources) -> None:
        self.rm = rm
        self.src = src
        self.result = cand.scan(rm.paths, rm.scan_limit)
        self.by_digest = {r.digest: r for r in self.result.records}
        self._items: dict[str, tuple[str, Any]] = {}
        self._backends: dict[str, tuple[str, Measure]] = {}

    def item(self, digest: str) -> tuple[str, Any]:
        """(the state of the document, the Models screen's item built with its own sources), or
        (`not_found`, None) when no store holds it."""
        found = self._items.get(digest)
        if found is not None:
            return found
        record = self.by_digest.get(digest)
        listed = record is not None
        if record is None:
            record = cand.find(self.rm.paths, digest, self.rm.scan_limit)
        if record is None:
            found = ("not_found", None)
        else:
            other = Sources()
            # a document beyond the scan has its reports possibly unread
            cut = self.result.explanation_truncated or (not listed and self.result.truncated)
            try:
                item = self._shown(record, other, cut)
            except Exception:  # noqa: BLE001 - one document that cannot be shown refuses only itself
                record = cand.CandidateRecord(digest, "unreadable", record.path)
                item = self._shown(record, other, cut)
            found = (record.integrity, (item, other, record))
        self._items[digest] = found
        return found

    def _shown(self, record: cand.CandidateRecord, other: Sources, cut: bool) -> Any:
        return candidate_item(
            record,
            self.rm.paths,
            other,
            explanation_truncated=cut,
            explanation_refused=self.result.explanation_refused,
        )

    def _missing(self, name: str, unit: str) -> Measure:
        sid = self.src.book.file(
            ".factory/lineage/docs",
            None,
            kind="directory",
            present=cand.stored(self.rm.paths),
            note="candidate documents (candidate-v1, candidate-v2)",
        )
        return missing_value(name, "unavailable", unit, [sid], self.src, note=NOT_IN_STORE)

    def backend(self, digest: str) -> tuple[str, Measure]:
        known = self._backends.get(digest)
        if known is None:
            state, found = self.item(digest)
            if found is None:
                known = (state, self._missing("inference_backend", "backend"))
            else:
                item, other, _record = found
                known = (state, _adopt(self.src, other, item.inference_backend))
            self._backends[digest] = known
        return known

    def explanations(self, digest: str) -> tuple[str, Measure, Measure]:
        state, found = self.item(digest)
        if found is None:
            return (
                state,
                self._missing("explanation_status", "status"),
                self._missing("explanation_reports", "count"),
            )
        item, other, _record = found
        return (
            state,
            _adopt(self.src, other, item.explanation),
            _adopt(self.src, other, item.explanation_reports),
        )


# ----------------------------------------------------------------------------- the groups of attempts


def _may_belong(a: reads.Attempt, sel: Selector) -> bool:
    """Whether an attempt may be one of the selection (what is not known about it does not exclude it)."""
    if sel.project is not None and a.case not in (None, sel.project):
        return False
    return sel.digests is None or a.candidate is None or a.candidate in sel.digests


@dataclass(frozen=True)
class _Grouping:
    by: str
    candidates: _CandidateReader

    def key(self, a: reads.Attempt) -> str | None:
        """What names the attempt's group inside its case and provenance, None when that is not known."""
        if self.by == "candidate":
            return a.candidate
        if self.by == "release":
            return a.release
        if a.candidate is None:
            return None
        _state, m = self.candidates.backend(a.candidate)
        return json.dumps([m.state, m.reason, m.value, m.note])  # one bucket per answer of the documents


def _could_join(u: reads.Attempt, case: str, provenance: str, key: str, grouping: _Grouping) -> bool:
    if u.case not in (None, case) or u.provenance not in (None, provenance):
        return False
    return grouping.key(u) in (None, key)


def _latencies(ordered: Sequence[float], v: _Values, *, withheld: bool) -> tuple[Measure, Measure]:
    if v.why is not None or withheld:
        note = v.why or WITHHELD
        return (
            missing_value("inference_latency_p50", "unavailable", "ms", [v.sid], v.src, note=note),
            missing_value("inference_latency_p95", "unavailable", "ms", [v.sid], v.src, note=note),
        )
    n = len(ordered)
    if n == 0:
        return (
            missing_value("inference_latency_p50", "not_measured", "ms", [v.sid], v.src, n=0, note=NO_OK),
            missing_value("inference_latency_p95", "not_measured", "ms", [v.sid], v.src, n=0, note=NO_OK),
        )
    return (
        measured_value(
            "inference_latency_p50", nearest_rank(ordered, 0.5), "ms", [v.sid], v.src, n=n, note=NEAREST
        ),
        measured_value(
            "inference_latency_p95",
            nearest_rank(ordered, 0.95),
            "ms",
            [v.sid],
            v.src,
            n=n,
            note=SMALL_P95 if n < P95_MIN_N else NEAREST,
        ),
    )


def _group(
    grouping: _Grouping,
    case: str,
    provenance: str,
    key: str,
    members: Sequence[reads.Attempt],
    unassigned: Sequence[reads.Attempt],
    releases: frozenset[str],
    v: _Values,
) -> im.InferenceGroupItem:
    # whether an attempt that cannot be assigned may be one of this group
    open_ = any(_could_join(u, case, provenance, key, grouping) for u in unassigned)
    unknown_status = any(a.status is None for a in members)
    unknown_code = any(a.status == "error" and a.timeout is None for a in members)
    ok = [a for a in members if a.status == "ok"]
    unknown_latency = any(a.latency_ms is None for a in ok)
    failures = sum(a.status == "error" for a in members)
    candidates = {a.candidate for a in members if a.candidate is not None}
    releases_seen = {a.release for a in members if a.release is not None}
    unknown_candidate = any(a.candidate is None for a in members)
    unknown_release = any(a.release is None for a in members)
    by_status = open_ or unknown_status
    rate: Measure
    if v.why is not None or by_status:
        rate = missing_value("error_rate", "unavailable", "ratio", [v.sid], v.src, note=v.why or WITHHELD)
    else:
        rate = measured_value(
            "error_rate",
            failures / len(members),
            "ratio",
            [v.sid],
            v.src,
            n=len(members),
            note=ERROR_RATE,
        )
    p50, p95 = _latencies(
        sorted(a.latency_ms for a in ok if a.latency_ms is not None),
        v,
        withheld=by_status or unknown_latency,
    )

    one: str | None = None
    if grouping.by == "candidate":
        one = members[0].candidate
    elif grouping.by == "release" and len(candidates) == 1 and not (unknown_candidate or open_):
        one = next(iter(candidates))
    document: str | None = None
    if one is not None:
        document, backend = grouping.candidates.backend(one)
    elif grouping.by == "backend":
        first = members[0].candidate
        assert first is not None  # an attempt with no candidate has no backend group
        _state, backend = grouping.candidates.backend(first)
    else:
        backend = missing_value(
            "inference_backend", "unavailable", "backend", [v.sid], v.src, note=NOT_ONE_CANDIDATE
        )
    release = members[0].release if grouping.by == "release" else None
    complete = not (
        v.why is not None
        or by_status
        or unknown_code
        or unknown_latency
        or unknown_candidate
        or unknown_release
    )
    return im.InferenceGroupItem(
        id=_row_id(grouping.by, case, provenance, key),
        case=case,  # ty: ignore[invalid-argument-type]
        provenance=provenance,  # ty: ignore[invalid-argument-type]
        candidate=one,
        candidate_document=document,  # ty: ignore[invalid-argument-type]
        release_id=None if release is None else dim_value("release_id", release),
        release_page=None if release is None else "recorded" if release in releases else "not_recorded",
        backend=backend,
        served_candidates=_tally("served_candidates", len(candidates), v, lower=open_ or unknown_candidate),
        served_releases=_tally("served_releases", len(releases_seen), v, lower=open_ or unknown_release),
        attempts=_tally("attempts", len(members), v, lower=open_),
        ok_responses=_tally("ok_responses", len(ok), v, lower=by_status),
        inference_errors=_tally(
            "inference_errors",
            sum(a.status == "error" and a.timeout is False for a in members),
            v,
            lower=by_status or unknown_code,
        ),
        timeouts=_tally(
            "timeouts",
            sum(a.status == "error" and a.timeout is True for a in members),
            v,
            lower=by_status or unknown_code,
            note=TIMEOUT_NOTE,
        ),
        rejected=_tally(
            "rejected",
            sum(a.status == "rejected" for a in members),
            v,
            lower=by_status,
            note=REJECTED_NOTE,
        ),
        error_rate=rate,
        latency_p50=p50,
        latency_p95=p95,
        complete=complete,
    )


def _groups(rm: ReadModels, q: PageQuery, by: str) -> im.InferenceGroupsResponse:
    read = (rm.attempts or reads.read_attempts)(rm.paths)
    src = Sources()
    sel = select(rm, q)
    sid = _table_source(src, "prediction_events", read.state, NOTE_ATTEMPTS)
    v = _Values(src, sid, None if sel.complete else sel.why_incomplete)
    if read.state == "over_bound" and read.recorded is not None:
        recorded = measured_value("recorded_attempts", read.recorded, "count", [sid], src)
    else:
        recorded = missing_value(
            "recorded_attempts", "not_applicable", "count", [sid], src, note=ONLY_OVER_BOUND
        )
    header: dict[str, Any] = {
        "generated_at": utcnow(),
        "scope": scope_of(sel),
        "by": by,
        "store": read.state,
        "problem": read.problem,
        "attempt_bound": reads.ATTEMPT_BOUND,
        "recorded_attempts": recorded,
        "offset": q.offset,
        "limit": q.limit,
    }
    if read.state != "present":
        # the number of groups of a list that is not read is not measured (like every list of the console)
        total = (
            _absent("total", "missing", v)
            if read.state == "missing"
            else missing_value("total", "unavailable", "count", [sid], src, note=NOT_COMPUTED)
            if read.state == "over_bound"
            else missing_value("total", "unavailable", "count", [sid], src, note=NOT_READ)
        )
        grouped = _absent("grouped_attempts", read.state, v)
        open_count = _absent("unassigned_attempts", read.state, v)
        return im.InferenceGroupsResponse(
            **header,
            total=total,
            grouped_attempts=grouped,
            unassigned_attempts=open_count,
            complete=read.state == "missing" and v.why is None,
            items=[] if read.state == "missing" else None,
            sources=src.items(),
        )
    grouping = _Grouping(by, _CandidateReader(rm, src))
    members: dict[tuple[str, str, str], list[reads.Attempt]] = {}
    unassigned: list[reads.Attempt] = []
    for a in read.attempts:
        if not _may_belong(a, sel):
            continue
        key = grouping.key(a)
        if (
            a.case is None
            or a.provenance is None
            or key is None
            or (sel.digests is not None and a.candidate is None)
        ):
            unassigned.append(a)
            continue
        members.setdefault((a.case, a.provenance, key), []).append(a)
    ordered = sorted(members, key=lambda g: (_CASE_ORDER[g[0]], g[1] != "live", g[2]))
    # (attempts that differ only in what no rule reads join the same groups: each kind is looked at once)
    distinct = list(
        dict.fromkeys(
            reads.Attempt(case=u.case, release=u.release, candidate=u.candidate, provenance=u.provenance)
            for u in unassigned
        )
    )
    if len(distinct) > UNASSIGNED_KINDS:
        distinct = [reads.Attempt()]  # nothing known of it: it may belong to any group
    page = [
        _group(grouping, *g, members[g], distinct, read.releases, v)
        for g in ordered[q.offset : q.offset + q.limit]
    ]
    whole = all(
        not any(_could_join(u, *g, grouping) for u in distinct)
        and not any(
            a.status is None
            or a.candidate is None
            or a.release is None
            or (a.status == "error" and a.timeout is None)
            or (a.status == "ok" and a.latency_ms is None)
            for a in members[g]
        )
        for g in ordered
    )
    if v.why is not None:
        total = missing_value("total", "unavailable", "count", [sid], src, note=v.why)
    elif unassigned:  # an attempt that is in no group may be a group of its own
        total = missing_value("total", "unavailable", "count", [sid], src, note=NOT_ESTABLISHED)
    else:
        total = measured_value("total", len(ordered), "count", [sid], src, n=len(ordered))
    return im.InferenceGroupsResponse(
        **header,
        total=total,
        grouped_attempts=_tally(
            "grouped_attempts", sum(len(m) for m in members.values()), v, lower=bool(unassigned)
        ),
        unassigned_attempts=_tally("unassigned_attempts", len(unassigned), v),
        complete=v.why is None and not unassigned and whole,
        items=page,
        sources=src.items(),
    )


def by_candidate(rm: ReadModels, q: PageQuery) -> im.InferenceGroupsResponse:
    return _groups(rm, q, "candidate")


def by_release(rm: ReadModels, q: PageQuery) -> im.InferenceGroupsResponse:
    return _groups(rm, q, "release")


def by_backend(rm: ReadModels, q: PageQuery) -> im.InferenceGroupsResponse:
    return _groups(rm, q, "backend")


# ----------------------------------------------------------------------------- the job results

# (kind, case, status or None, attribution)
_JobGroup = tuple[str, str, str | None, str]


def _job_attribution(job: reads.Job, kind: str, sel: Selector) -> str | None:
    """How a job of a readable case relates to the selected model: a word, `""` (not of the selection) or None
    (that is not known)."""
    if sel.digests is None:
        return "not_applied"
    if job.candidate is None:
        return "no_candidate_yet" if kind == "async" and job.no_candidate else None
    return "of_model" if job.candidate in sel.digests else ""


def _job_item(
    group: _JobGroup,
    members: Sequence[reads.Job],
    open_: bool,
    v: _Values,
) -> im.JobSummaryItem:
    kind, case, status, attribution = group
    unusable = any(j.items is None for j in members)
    item_count: Measure
    if v.why is None and unusable:
        item_count = refused_measure("summary_items", "unreadable", "count", [v.sid], note=OUTSIDE, src=v.src)
    else:
        item_count = _tally("summary_items", sum(j.items or 0 for j in members), v, lower=open_)
    failed: Measure
    flawed = False
    if kind != "batch":
        failed = missing_value("summary_failed", "not_applicable", "count", [v.sid], v.src)
    elif v.why is None and any(j.failed_recorded and j.failed is None for j in members):
        flawed = True
        failed = refused_measure("summary_failed", "unreadable", "count", [v.sid], note=OUTSIDE, src=v.src)
    elif v.why is None and any(not j.failed_recorded for j in members):
        failed = missing_value(
            "summary_failed", "not_recorded", "count", [v.sid], v.src, note=NO_FAILED_COUNT
        )
    else:
        failed = _tally("summary_failed", sum(j.failed or 0 for j in members), v, lower=open_)
    return im.JobSummaryItem(
        id=_row_id("jobs", *group),
        kind=kind,  # ty: ignore[invalid-argument-type]
        case=case,  # ty: ignore[invalid-argument-type]
        status=status,  # ty: ignore[invalid-argument-type]
        attribution=attribution,  # ty: ignore[invalid-argument-type]
        jobs=_tally("summary_jobs", len(members), v, lower=open_),
        item_count=item_count,
        failed_count=failed,
        complete=not (v.why is not None or open_ or unusable or flawed or status is None),
    )


def job_summary(rm: ReadModels, q: PageQuery) -> im.JobSummaryResponse:
    src = Sources()
    sel = select(rm, q)
    batch = reads.read_batch_jobs(rm.paths, BATCH_STATUSES)
    other = reads.read_async_jobs(rm.paths, ASYNC_STATUSES)
    batch_sid = _table_source(src, "batch_jobs", batch.state, NOTE_BATCH)
    async_sid = src.book.file(
        ".factory/inference-jobs/jobs.sqlite",
        None,
        present=other.state == "present",
        kind="document",
        note=_why_not_read(other.state, NOTE_ASYNC),
    )
    src.use([async_sid])
    why = None if sel.complete else sel.why_incomplete
    items: list[tuple[_JobGroup, im.JobSummaryItem]] = []
    unassigned_measures: dict[str, Measure] = {}
    recorded: dict[str, Measure] = {}
    any_unassigned = False
    for kind, read, sid in (("batch", batch, batch_sid), ("async", other, async_sid)):
        v = _Values(src, sid, why)
        recorded[kind] = (
            measured_value("recorded_jobs", read.recorded, "count", [sid], src)
            if read.recorded is not None
            else missing_value("recorded_jobs", "not_applicable", "count", [sid], src, note=ONLY_OVER_JOBS)
        )
        if read.state != "present":
            unassigned_measures[kind] = _absent("unassigned_jobs", read.state, v)
            continue
        members: dict[_JobGroup, list[reads.Job]] = {}
        unassigned: list[reads.Job] = []
        for job in read.jobs:
            if sel.project is not None and job.case not in (None, sel.project):
                continue
            attribution = _job_attribution(job, kind, sel)
            if attribution == "":
                continue
            if job.case is None or attribution is None:
                unassigned.append(job)
                continue
            members.setdefault((kind, job.case, job.status, attribution), []).append(job)
        any_unassigned = any_unassigned or bool(unassigned)
        unassigned_measures[kind] = _tally("unassigned_jobs", len(unassigned), v)
        unreadable_status = {(g[1], g[3]) for g in members if g[2] is None}
        loose = {(u.case, u.status) for u in unassigned}
        for group, jobs in members.items():
            _kind, case, status, attribution = group
            open_ = any(
                c in (None, case) and (s is None or status is None or s == status) for c, s in loose
            ) or (status is not None and (case, attribution) in unreadable_status)
            items.append((group, _job_item(group, jobs, open_, v)))
    order = {s: n for n, s in enumerate((*ASYNC_STATUSES, *BATCH_STATUSES))}
    items.sort(
        key=lambda e: (
            e[0][0] != "batch",
            _CASE_ORDER[e[0][1]],
            -1 if e[0][2] is None else order[e[0][2]],
            e[0][3],
        )
    )
    states = (batch.state, other.state)
    listed = any(s in ("present", "missing") for s in states)
    sids = [batch_sid, async_sid]
    total: Measure
    if why is not None:
        total = missing_value("total", "unavailable", "count", sids, src, note=why)
    elif states == ("missing", "missing"):
        total = missing_value("total", "not_recorded", "count", sids, src, note=NOT_RECORDED_STORE)
    elif any(s not in ("present", "missing") for s in states):
        over = all(s in ("present", "missing", "over_bound") for s in states)
        total = missing_value(
            "total", "unavailable", "count", sids, src, note=NOT_COMPUTED if over else NOT_READ
        )
    elif any_unassigned:
        total = missing_value("total", "unavailable", "count", sids, src, note=NOT_ESTABLISHED)
    else:
        total = measured_value("total", len(items), "count", sids, src, n=len(items))
    return im.JobSummaryResponse(
        generated_at=utcnow(),
        scope=scope_of(sel, ["model"] if any(g[3] == "no_candidate_yet" for g, _ in items) else ()),
        total=total,
        offset=q.offset,
        limit=q.limit,
        job_bound=reads.JOB_BOUND,
        batch_store=batch.state,  # ty: ignore[invalid-argument-type]
        batch_problem=batch.problem,  # ty: ignore[invalid-argument-type]
        batch_recorded=recorded["batch"],
        batch_unassigned=unassigned_measures["batch"],
        async_store=other.state,  # ty: ignore[invalid-argument-type]
        async_problem=other.problem,  # ty: ignore[invalid-argument-type]
        async_recorded=recorded["async"],
        async_unassigned=unassigned_measures["async"],
        items=[item for _g, item in items[q.offset : q.offset + q.limit]] if listed else None,
        sources=src.items(),
    )


# ----------------------------------------------------------------------------- the explanation state


def _line_may_belong(line: reads.ExplanationLine, sel: Selector) -> bool:
    if sel.project is not None and line.case not in (None, sel.project):
        return False
    return sel.digests is None or line.candidate is None or line.candidate in sel.digests


def explanations(rm: ReadModels, q: PageQuery) -> im.ExplanationStateResponse:
    src = Sources()
    sel = select(rm, q)
    found = cand.access(rm.paths)
    reader = _CandidateReader(rm, src)
    result = reader.result
    log = reads.read_explanations(rm.paths)
    docs = rm.paths.lineage / "docs"
    omitted = cand.omitted(found, result)
    stored = cand.stored(rm.paths)
    candidate_store = "unreadable" if cand.incomplete(found, result) else "present" if stored else "missing"
    csid = src.book.file(
        docs.relative_to(rm.paths.root).as_posix(),
        None,
        kind="directory",
        present=candidate_store == "present",
        note=NOT_READ
        if candidate_store == "unreadable"
        else "candidate documents (candidate-v1, candidate-v2)",
    )
    lsid = src.book.file(
        ".factory/events/explanations",
        None,
        kind="directory",
        present=log.state == "present",
        note=NOTE_ONLINE if log.state == "present" else NO_ONLINE_LOG if log.state == "missing" else NOT_READ,
    )
    src.use([csid, lsid])
    why = None if sel.complete else sel.why_incomplete
    v = _Values(src, lsid, why)
    lines: dict[str, list[reads.ExplanationLine]] = {}
    for line in log.lines:
        if line.candidate is not None:
            lines.setdefault(line.candidate, []).append(line)
    # lines that name no usable candidate may be anyone's
    loose = sum(1 for x in log.lines if x.candidate is None and _line_may_belong(x, sel))
    records, unfiltered = attributed_records(result.records, sel)
    logged = {d: {x.case for x in own if x.case is not None} for d, own in lines.items()}
    # a document that names no case is not of the project when the log names another one for its candidate
    digests = [
        r.digest
        for r in records
        if r.case is not None
        or sel.project is None
        or not logged.get(r.digest)
        or sel.project in logged[r.digest]
    ]
    scanned = set(reader.by_digest)
    for digest in sorted(set(lines) - scanned):  # named by the log only (or beyond the scan)
        _state, item = reader.item(digest)
        record = None if item is None else item[2]
        known = None if record is None else record.case
        if sel.digests is not None:
            if digest not in sel.digests and not (
                record is not None and known == sel.project and record.model_id == sel.model
            ):
                continue
        elif sel.project is not None:
            if known is not None and known != sel.project:
                continue
            if known is None and logged.get(digest) and sel.project not in logged[digest]:
                continue
            if known is None and not logged.get(digest):
                unfiltered.append("unattributed_candidates")
        digests.append(digest)

    def online(digest: str) -> tuple[Measure, Measure, Measure]:
        own = lines.get(digest, [])
        if v.why is None and log.state != "present":
            if log.state == "missing":
                return (
                    missing_value(
                        "online_explanation_requests",
                        "not_recorded",
                        "count",
                        [lsid],
                        src,
                        note=NO_ONLINE_LOG,
                    ),
                    missing_value(
                        "online_explanations", "not_recorded", "count", [lsid], src, note=NO_ONLINE_LOG
                    ),
                    missing_value(
                        "online_truncated", "not_recorded", "count", [lsid], src, note=NO_ONLINE_LOG
                    ),
                )
            return (
                refused_measure(
                    "online_explanation_requests", "unreadable", "count", [lsid], note=NOT_READ, src=src
                ),
                refused_measure("online_explanations", "unreadable", "count", [lsid], note=NOT_READ, src=src),
                refused_measure("online_truncated", "unreadable", "count", [lsid], note=NOT_READ, src=src),
            )
        short = not log.complete or loose > 0
        return (
            _tally("online_explanation_requests", len(own), v, lower=short),
            _tally(
                "online_explanations",
                sum(x.explanations or 0 for x in own),
                v,
                lower=short or any(x.explanations is None for x in own),
            ),
            _tally(
                "online_truncated",
                sum(x.truncated is True for x in own),
                v,
                lower=short or any(x.truncated is None for x in own),
            ),
        )

    page: list[im.ExplanationItem] = []
    for digest in digests[q.offset : q.offset + q.limit]:
        state, status, reports = reader.explanations(digest)
        _s, item = reader.item(digest)
        record = None if item is None else item[2]
        case = None if record is None else record.case
        if case is None and logged.get(
            digest
        ):  # the case the log names (the selected one when it names several)
            case = sel.project if sel.project in logged[digest] else sorted(logged[digest])[0]
        requests, explained, truncated = online(digest)
        page.append(
            im.ExplanationItem(
                id=_row_id("explanations", digest),
                candidate=digest,
                case=case,  # ty: ignore[invalid-argument-type]
                candidate_document=state,  # ty: ignore[invalid-argument-type]
                explanation=status,
                explanation_reports=reports,
                online_requests=requests,
                online_explanations=explained,
                online_truncated=truncated,
            )
        )
    sids = [csid, lsid]
    nothing = candidate_store == "missing" and log.state == "missing"
    total: Measure
    if why is not None:
        total = missing_value("total", "unavailable", "count", sids, src, note=why)
    elif omitted:
        total = missing_value(
            "total", "unavailable", "count", sids, src, note="the candidate documents cannot be read"
        )
    elif result.truncated:
        total = missing_value("total", "unavailable", "count", sids, src, note=TRUNCATED)
    elif not log.complete or loose:  # a candidate that only the unread part names may be missing
        total = missing_value("total", "unavailable", "count", sids, src, note=NOT_ESTABLISHED)
    elif nothing:
        total = missing_value("total", "not_recorded", "count", sids, src, note=NOT_RECORDED_STORE)
    else:
        total = measured_value("total", len(digests), "count", sids, src, n=len(digests))
    flawed = sum(1 for x in log.lines if not x.complete and _line_may_belong(x, sel))
    if log.state == "present":
        files = measured_value("online_files", log.files_read, "count", [lsid], src)
        unread = measured_value(
            "online_files_unread", log.files_refused + log.files_cut, "count", [lsid], src
        )
        bad = _tally("online_unreadable_lines", flawed, v, lower=not log.complete)
    else:
        files = _absent("online_files", log.state, v)
        unread = _absent("online_files_unread", log.state, v)
        bad = _absent("online_unreadable_lines", log.state, v)
    return im.ExplanationStateResponse(
        generated_at=utcnow(),
        scope=scope_of(sel, unfiltered),
        total=total,
        offset=q.offset,
        limit=q.limit,
        candidate_store=candidate_store,
        online_store=log.state,  # ty: ignore[invalid-argument-type]
        online_problem=log.problem,  # ty: ignore[invalid-argument-type]
        online_files=files,
        online_files_unread=unread,
        online_unreadable_lines=bad,
        items=page,
        sources=src.items(),
    )


__all__ = ["by_backend", "by_candidate", "by_release", "explanations", "job_summary", "nearest_rank"]
