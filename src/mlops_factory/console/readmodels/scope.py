"""The project and model filter of the read API (Y14, ADR-0073 decision 2).

A **project** is a case (`anomaly`, `fraud` ...); a **model** is a model of that case (`iforest`,
`hgb-weighted` ...: the ids of the case's experiment contracts, `vocab.CASE_MODELS`). No ledger entity is
made for either: a row belongs to a project because its own `case` column or dimension says so, and to a
model because the candidate it names is a candidate of that model (a candidate document names its `model_id`).

The filter is applied where the rows are read (a SQL `WHERE`, the candidate list, the dashboard's rows before
they are paged), so rows of other cases never leave the read model, and a total and a page are computed on the
filtered set. Without a `project` an answer is what it was (its `scope` says `none`).

What an answer says it did (`models.Scope.applied`)
---------------------------------------------------
* `filtered`: every list and section holds only what belongs to the project (and the model);
* `partial`: the rest is filtered but `unfiltered_sections` could not be attributed and is shown as it is;
* `global`: the answer is about the whole factory; nothing is filtered, whatever was asked;
* `none`: no project was asked for.

Rows that name no case
----------------------
* An entity of another case, or of no case (a development loop), is not part of the project's view: it is left
  out of a list.
* A *dashboard row* that names no case is a fact about its whole section (the export's high-water mark, a
  placeholder that says a table is missing). It is kept and its section is named in `unfiltered_sections`,
  because dropping it would hide that the section could not be read.
* A row that names a case but no candidate cannot be attributed to a model: with a `model` it is kept at the
  project level and `model` is named in `unfiltered_sections`.
* The candidate scan reads at most `ReadModels.scan_limit` documents, and a document may be refused or
  unreadable (a link, a second name, too large, no access: `candidates.incomplete`). A model filter rests on
  the digests of the model's candidates, so then they may be incomplete: a document that is not read may be a
  candidate of any model. EVERY number derived from them (a total, a count per status, the active operations)
  is `not_measured` (note: the candidate documents cannot be read, else the list is longer than what was
  read), the rows shown are only those the digests found, and the answer is `partial` with `candidate_scan`
  named. A wrong measured number is never shown.
* What "the model's candidates" are: the verified documents (their bytes match their digest) whose `case` is
  the project and whose `model_id` is the model. `select()` and the candidate list use the same rule. A
  document that names no case (unverified, unreadable, malformed) is attributed to no project: the
  candidate list keeps it under a project filter and names `unattributed_candidates`; a row of another table
  that names a digest that is not a candidate of the model is not the model's.
* A row whose candidate is NULL (an asynchronous job has none until it finishes) cannot be attributed to a
  model: with a model it is kept at the project level and `model` is named. (The candidate columns of
  operations, permits and batch jobs are NOT NULL: a test reads the schema, so a change fails it.)
* The header of a dashboard-backed answer (`as_of`, `ledger`, `problems`, `replay_project`) describes the one
  read of the whole project, not the project: it is never filtered and not listed in `unfiltered_sections`
  (a section that failed to build shows as a code in `problems`, whichever project was asked for).
* `scanned`, `truncated` and `truncation_note` of the candidate list and of the cases are about the selection:
  `scanned` counts the selection's documents that were read; `truncated` says the read was cut, so the
  selection may be incomplete (and `candidate_scan` is named).
* A document that is not read, on those two lists: the cases' counts and newest candidates are refused (every
  case: which one it belongs to is not known), and their selection names `candidate_scan`. The candidate list
  lists such a document by its digest; when it cannot be listed at all (or the directories are refused), its
  total and `scanned` are not measured and a selection names `candidate_scan`.

Decision table (a test lists every read route and fails for one that is not here)
---------------------------------------------------------------------------------
`ROUTE_CLASSES` below is the machine form. `global` routes are about the whole factory; `scoped` routes
filter; `by_id` addresses one resource by its digest; `not_data` are not read-model answers.

global (nothing is filtered, whatever was asked):
* `/api/overview`: state, budget, kill switch, queues and running jobs of the factory;
* `/api/ledger/budget`: the budget scopes are `claude`, `kill_switch`, `session:claude`, none a case;
* `/api/kill-switch`: one flag for the factory.

scoped (what the project filters; what stays, in `unfiltered_sections`):
* `/api/cases`: the cases listed; with a model its comparison models, newest and counted candidates and the
  current candidate. Stays with a model: `contracts`, and `baseline_model` unless it is the model;
* `/api/candidates`: candidates by `case` and `model_id`. Nothing stays;
* `/api/releases`: release records, routes and active operations by case and candidate. Stays: dashboard rows
  that name no case; `model` for rows that name no candidate digest;
* `/api/releases/operations`, `/api/releases/permits`: rows by `case_id` and `candidate`. Nothing stays;
* `/api/releases/experiments`: plans by `case_id`. Stays: `model` (a plan names its arms' candidates inside
  the plan document, which is not read);
* `/api/inference`, `/api/drift`, `/api/feedback`, `/api/review-queue`: the dashboard's rows by `case` (and
  `candidate`, or a digest `target`). Stays: rows that name no case; `model` for rows with no candidate;
* `/api/ledger/jobs`: jobs by `case_id`. Stays: `aggregates` (the queue rows have no case); `model`;
* `/api/pipelines`: workflows by their case and the runner records. Stays: `temporal` (one server for every
  case); `model` (a pipeline trains every model of the case);
* `/api/tuning`, `/api/development`: searches and experiment loops by `case` (a development loop names no case
  and is left out). Stays: `model`;
* `/api/async-jobs`, `/api/batch-jobs`: jobs by `case_id` and `candidate`, and the status counts;
* `/api/evaluations` (Y33): reports by the case and model of their candidate's document. Stays:
  `unattributed_candidates` (a report that cannot be read, or whose candidate has no verified document);
* `/api/evaluations/intakes` (Y33): intake rows by `case_id` and `candidate`. Nothing stays;
* `/api/inference/by-candidate`, `/by-release`, `/by-backend` (Y36): groups of attempts by the case and
  candidate their record names. Nothing stays (a record that cannot be attributed is counted apart);
* `/api/inference/job-summary` (Y36): job groups by case and candidate. Stays: `model` (an asynchronous job
  names no candidate until it finishes: those groups are kept apart);
* `/api/inference/explanations` (Y36): candidates by their document's case and model. Stays:
  `unattributed_candidates`.

global, too: `/api/quick` (Y31): a quick run has no case; the list is about the whole factory and echoes a
`project` or `model` it is given. So are the Tracking lists (Y32: `/api/tracking`, `/api/tracking/runs`,
`/api/tracking/models`): an MLflow experiment or registered model is not a ledger project, and the console
does not filter the tracking store by Project.

Global as well: `/api/data/manifests`, `/api/data/cards` and `/api/data/runs` (Y35): the manifests, cards and
case runs of the whole factory (each names its case; the Project filter is for candidates and models only,
design 17 section 8.0), so a `project` or `model` is only echoed.

Global as well: `/api/activity` and `/api/activity/recent` (Y37): one time series of every recorded run (quick
runs have no case) and two counts of the whole factory.

by_id: `/api/development/{loop}` (Y34), `/api/evaluations/{report}` and `/api/devmetrics/{digest}` (Y33),
`/api/quick/{run}` (Y31),
`/api/tracking/experiments/{experiment}` and
`/api/tracking/runs/{mlrun}` (Y32), `/api/candidates/{digest}` (a candidate is addressed by its digest;
it takes no project) and the
detail routes of Y18 (`/api/cases/{case}`, `/api/releases/{release}`, `/api/permits/{permit}`,
`/api/pipelines/{workflow}`, `/api/experiments/{request}`, `/api/jobs/{job}`): a resource is addressed by its
id, which can belong to any project, so the answer carries no `scope` and the screen says it is not filtered
by Project.
not_data: `/api/health`, `/api/me`, `/api/csrf`.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from . import candidates as cand
from .dashboard import ReadModels
from .models import Scope, ScopeQuery
from .vocab import DIGEST

NOTE_CUT = "the list is longer than what was read: only the newest documents were read"
NOTE_DOCUMENTS = "the candidate documents cannot be read"

# every route of the read API and how it treats `project`: a test compares this with the app's routes
ROUTE_CLASSES: dict[str, str] = {
    "/api/overview": "global",
    "/api/ledger/budget": "global",
    "/api/kill-switch": "global",
    "/api/cases": "scoped",
    "/api/candidates": "scoped",
    "/api/candidates/{digest}": "by_id",
    # the detail routes (Y18): one resource by its id, no project, no scope
    "/api/cases/{case}": "by_id",
    "/api/releases/{release}": "by_id",
    "/api/permits/{permit}": "by_id",
    "/api/pipelines/{workflow}": "by_id",
    "/api/experiments/{request}": "by_id",
    "/api/jobs/{job}": "by_id",
    # the Quick screens (Y31): the runs belong to no case, so the list is global and a run is by_id
    "/api/quick": "global",
    "/api/quick/{run}": "by_id",
    # the Tracking screens (Y32): the MLflow store is the whole factory's, so the lists are global
    "/api/tracking": "global",
    "/api/tracking/runs": "global",
    "/api/tracking/models": "global",
    "/api/tracking/experiments/{experiment}": "by_id",
    "/api/tracking/runs/{mlrun}": "by_id",
    # the Evaluations screens (Y33): a report belongs to its candidate's case, an intake row names its case
    "/api/evaluations": "scoped",
    "/api/evaluations/intakes": "scoped",
    "/api/evaluations/{report}": "by_id",
    "/api/devmetrics/{digest}": "by_id",
    # one experiment loop (Y34): addressed by its id
    "/api/development/{loop}": "by_id",
    # Data & Reports (Y35): the whole factory's manifests, cards and case runs
    "/api/data/manifests": "global",
    "/api/data/cards": "global",
    "/api/data/runs": "global",
    # Activity (Y37): every recorded run of the factory, and the two Overview counts
    "/api/activity": "global",
    "/api/activity/recent": "global",
    "/api/releases": "scoped",
    "/api/releases/operations": "scoped",
    "/api/releases/permits": "scoped",
    "/api/releases/experiments": "scoped",
    "/api/inference": "scoped",
    # the Inference supplement (Y36): aggregates by candidate, release and backend, job results, explanations
    "/api/inference/by-candidate": "scoped",
    "/api/inference/by-release": "scoped",
    "/api/inference/by-backend": "scoped",
    "/api/inference/job-summary": "scoped",
    "/api/inference/explanations": "scoped",
    "/api/drift": "scoped",
    "/api/feedback": "scoped",
    "/api/review-queue": "scoped",
    "/api/ledger/jobs": "scoped",
    "/api/pipelines": "scoped",
    "/api/tuning": "scoped",
    "/api/development": "scoped",
    "/api/async-jobs": "scoped",
    "/api/batch-jobs": "scoped",
    "/api/health": "not_data",
    "/api/me": "not_data",
    "/api/csrf": "not_data",
}


@dataclass(frozen=True)
class Selector:
    """What one request selected: the project, the model and, for a model, the digests of its candidates.

    `digests` is None when no model was asked for. `complete` is false when the candidate scan was cut, or
    (then `unreadable` is true) when a candidate document cannot be read: the digests may lack candidates and
    a total computed with them would be wrong."""

    project: str | None = None
    model: str | None = None
    digests: tuple[str, ...] | None = None
    complete: bool = True
    unreadable: bool = False

    @property
    def active(self) -> bool:
        return self.project is not None

    @property
    def why_incomplete(self) -> str:
        """The note of a number that is not measured because the digests may be incomplete."""
        return NOTE_DOCUMENTS if self.unreadable else NOTE_CUT


NONE = Selector()


def select(rm: ReadModels, q: ScopeQuery | None) -> Selector:
    """The selector of a request (the candidate documents are read only when a model was asked for).

    No document is read through a link or a non-directory. When a document or its directory cannot be read,
    or an entry is not a regular file, the selector says it is not complete and `unreadable`, so that no total
    that rests on the digests is shown as measured."""
    project = None if q is None else q.selected_project()
    if project is None:
        return NONE
    model = None if q is None else q.model
    if model is None:
        return Selector(project)
    found = cand.access(rm.paths)
    result = cand.scan(rm.paths, rm.scan_limit)  # (opens nothing below a linked or non-directory)
    digests = tuple(
        r.digest
        for r in result.records
        if r.integrity == "verified" and r.case == project and r.model_id == model
    )
    unreadable = cand.incomplete(found, result)  # (also a listing that failed in the scan itself)
    return Selector(
        project, model, digests, complete=not (result.truncated or unreadable), unreadable=unreadable
    )


def scope_of(sel: Selector, unfiltered: Iterable[str] = (), *, model_attributed: bool = True) -> Scope:
    """The `scope` of an answer that was filtered by `sel` (`none` when no project was selected).

    `unfiltered` names what could not be filtered; `model_attributed` is false when the rows cannot be
    attributed to a model (then `model` is named, if a model was asked for). When the model's digests may be
    incomplete (the candidate scan was cut, or a document is not read) and the answer uses them,
    `candidate_scan` is named."""
    if sel.project is None:
        return Scope(applied="none")
    parts = list(dict.fromkeys(unfiltered))
    if sel.model is not None and not model_attributed and "model" not in parts:
        parts.append("model")
    if model_attributed and sel.digests is not None and not sel.complete and "candidate_scan" not in parts:
        parts.append("candidate_scan")
    return Scope(
        project=sel.project,  # type: ignore[arg-type]
        model=sel.model,  # type: ignore[arg-type]
        applied="partial" if parts else "filtered",
        unfiltered_sections=parts,  # type: ignore[arg-type]
    )


def global_scope(q: ScopeQuery | None) -> Scope:
    """The `scope` of an answer about the whole factory: nothing filtered, the request only echoed."""
    if q is None:
        return Scope(applied="global")
    return Scope(
        project=q.selected_project(),  # type: ignore[arg-type]
        model=q.model,
        applied="global",
    )


def sql_where(
    sel: Selector, case_col: str, candidate_col: str | None, *, nullable: bool = False
) -> tuple[list[str], list[Any]]:
    """The `WHERE` terms (and arguments) of a ledger table: its case column and, for a model, its candidate
    column. A model with no candidate selects nothing (`0 = 1`), never everything. When the candidate column
    may be NULL (`nullable`), a row with none is kept: it cannot be attributed to a model (the caller names
    `model` as unfiltered)."""
    where: list[str] = []
    args: list[Any] = []
    if sel.project is not None:
        where.append(f"{case_col} = ?")
        args.append(sel.project)
    if sel.digests is not None and candidate_col is not None:
        if sel.digests:
            term = f"{candidate_col} IN ({','.join('?' for _ in sel.digests)})"
            where.append(f"({term} OR {candidate_col} IS NULL)" if nullable else term)
            args.extend(sel.digests)
        elif nullable:
            where.append(f"{candidate_col} IS NULL")
        else:
            where.append("0 = 1")
    return where, args


def attributed_records(
    records: Sequence[cand.CandidateRecord], sel: Selector
) -> tuple[list[cand.CandidateRecord], list[str]]:
    """The candidate documents of the selection, and what stayed unfiltered.

    A document of another case is dropped, and so is one of another model. One that names no case (its bytes
    do not match its digest, it cannot be read, it is malformed), or names the project but no model when a
    model was asked for, cannot be attributed: it is kept and `unattributed_candidates` is returned, never
    dropped silently.
    """
    if sel.project is None:
        return list(records), []
    kept: list[cand.CandidateRecord] = []
    unattributed = False
    for r in records:
        if r.case is None or (r.case == sel.project and sel.model is not None and r.model_id is None):
            kept.append(r)
            unattributed = True
        elif r.case == sel.project and (sel.model is None or r.model_id == sel.model):
            kept.append(r)
    return kept, ["unattributed_candidates"] if unattributed else []


def filter_rows(
    rows: Sequence[Any],
    sel: Selector,
    label: Callable[[Any, str], str | None],
    section: Callable[[Any], str],
    *,
    candidate_keys: tuple[str, ...] = ("candidate",),
) -> tuple[list[Any], list[str]]:
    """The rows of `sel` and what stayed unfiltered, for rows read through `label(row, name)`.

    A row of another case is dropped. A row that names no case is kept and its section is returned. With a
    model: a row that names a candidate of the model is kept, one that names another candidate is dropped, one
    that names no digest (a release id, nothing) is kept at the project level and `model` is returned."""
    if sel.project is None:
        return list(rows), []
    kept: list[Any] = []
    unfiltered: list[str] = []
    for r in rows:
        case = label(r, "case")
        if case is None:
            kept.append(r)
            unfiltered.append(section(r))
            continue
        if case != sel.project:
            continue
        if sel.digests is not None:
            named = next(
                (v for k in candidate_keys if (v := label(r, k)) is not None and DIGEST.fullmatch(v)),
                None,
            )
            if named is None:
                unfiltered.append("model")
            elif named not in sel.digests:
                continue
        kept.append(r)
    return kept, list(dict.fromkeys(unfiltered))
