"""The search report (N03, ADR-0069 sections 6-8): the evidence, the reproduction and the limits of a search.

One report per search loop (`factory.tuning.search_report/v1`), built from the loop's ledger events (the
record) and, optionally, cross-checked with the study (a working store) and the frozen record. It states:

- what was searched and how: the ranges and their space digests, the sampler, seed, pruner, parallelism,
  the study cap, the digests of the experiment contract v2 and of the other pinned contracts;
- what happened: points ASKED from the study, and of them RUN, complete, failed, cancelled, refused (the
  scope check refused the point, nothing ran) and still open; why the loop stopped; the adopted-incumbent
  chain that selected the candidate; every trial's params and dev value;
- the limit: every dev value is OPTIMISTIC (selected on dev; not generalisation evidence). The report
  gives the number of looks at the dev split and never a dev value without that label;
- how to reproduce: a SEQUENTIAL search is a pure function of (contract seed, space, told values), so the
  point sequence can be re-asked from a fresh in-memory study with the recorded trial history (`reproduce`:
  `match`, `mismatch` or `not_reproducible`; a mismatch or a missing precondition is never a success, and a
  report that did not measure it says `not measured`);
- how the search relates to acceptance: the request's trial budget usage (dev, ALL its loops) and
  the holdout evaluations (the acceptance intake) are SEPARATE counts, never added together; the search
  consumes no holdout evaluation.

No rows, texts, labels or prediction payloads reach a report: only params, aggregate dev values, counts
and digests. Nothing here changes a criterion, a policy or a budget, and nothing here evaluates acceptance
data: the intake is only read, and the study is never modified. Importing this module does not import optuna
(the study check and the reproduction do, lazily).
"""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal

from mlops_factory.canonical import canonical_bytes, digest_bytes
from mlops_factory.contracts.base import CaseId, Digest, FactoryModel, Identifier
from mlops_factory.contracts.manifests import Scalar
from mlops_factory.paths import FactoryPaths

if TYPE_CHECKING:
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.loops.experiment.store import ExpView

SCHEMA: Final = "factory.tuning.search_report/v1"
OPTIMISM_LABEL: Final = "OPTIMISTIC (selected on dev; not generalisation evidence)"
OPTIMISM_JA: Final = "探索で選んだ値であり楽観的（受入評価の結果ではない）"
SELECTION_RULE: Final = (
    "the loop's adopted-incumbent chain: a searched trial is adopted when the lower bound of its paired dev "
    "delta CI beats the threshold against the current incumbent; the candidate frozen is the end of the chain"
)
LOOKS_RULE: Final = (
    "one look per scored prediction set: the baseline measurement plus every searched point that produced "
    "dev predictions (its value for the study and its paired comparison read the same dev rows; counted once)"
)
ACCEPTANCE_RULE: Final = (
    "the search consumes dev trials only; acceptance is a separate, single-use evaluation of ONE frozen "
    "candidate (one candidate once, two candidates per request, ten per holdout); trial counts and holdout "
    "uses are never added together"
)
REPRODUCE_HOWTO: Final = (
    "same seed + same experiment contract + same search space + the recorded dev values (sequential search "
    "only) give the same points: factory tune report --request <request> --reproduce re-asks them from a "
    "fresh in-memory study built from the recorded trial history (no study database, no pickle)"
)
LIMITS: Final = (
    "dev values of a searched candidate are the best of several tries on the same dev split: optimistic",
    "the dev split was looked at once per scored point; a pick among many is not a measured improvement",
    "the effect of a search is judged only by an acceptance evaluation (after a human sets thresholds)",
    "a mismatch of the reproduction is reported as a mismatch; a parallel or incomplete history cannot be "
    "reproduced and is reported as such",
    "the reproduction re-asks the points given the recorded dev values; it does not retrain or re-score, so "
    "it does not verify the values themselves (the evaluator's recomputation and the ledger chain do)",
    "the candidate manifest (v1) carries no study reference: the search is linked to a candidate by its "
    "request id",
)
REPEATED_LOOPS_NOTE: Final = (
    "every search loop of a request looks at the same dev split: repeated loops compound the selection bias, "
    "so the more loops a request ran, the more optimistic the best dev value is"
)
REPRODUCE_CAVEAT: Final = (
    "replays the points from the RECORDED dev values; it does not retrain or re-score, so it does not verify "
    "the values themselves"
)
MAX_TRIALS: Final = 1000
MAX_TEXT: Final = 120
OUTCOMES = ("complete", "failed", "cancelled", "refused", "open", "sync_failed")
Outcome = Literal["complete", "failed", "cancelled", "refused", "open", "sync_failed"]
ReproStatus = Literal["match", "mismatch", "not_reproducible"]


class SearchTrialRow(FactoryModel):
    """One point drawn from a study: what it was, whether it ran, and its dev value (optimistic)."""

    proposal: int
    trial: int | None = None
    """The loop's trial number (None: nothing ran: refused, cancelled before it ran, or still open)."""
    study_id: Identifier | None = None
    study_trial: int | None = None
    outcome: Outcome
    reason: str | None = None
    params: dict[str, Scalar] = {}
    dev_value: float | None = None
    prediction_digest: Digest | None = None
    adopted: bool = False
    in_chain: bool = False
    reading: str = OPTIMISM_LABEL


class ChainStep(FactoryModel):
    """One step of the adopted-incumbent chain (the first is the measured starting incumbent, trial 0)."""

    trial: int
    proposal: int | None = None
    study_trial: int | None = None
    kind: Literal["start", "adopted"]
    dev_value: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    delta_low: float | None = None
    reading: str = OPTIMISM_LABEL


class SearchRange(FactoryModel):
    proposal: int
    model: str | None = None
    space_digest: Digest
    study_id: Identifier | None = None
    ranges: dict[str, dict[str, Any]] = {}
    fixed: dict[str, Scalar] = {}
    points: int
    closed: bool


class SearchCounts(FactoryModel):
    asked: int
    run: int
    complete: int
    failed: int
    cancelled: int
    refused: int
    open: int
    sync_failed: int
    range_proposals_refused: int
    looks_at_dev: int
    distinct_study_trials: int
    """Distinct (study, trial number) pairs named by the point proposals in the events."""
    consistent: bool
    """True only when the point proposals name `asked` distinct study trials, every `tuning_trial` record
    names the study trial of the proposal it belongs to, and the outcome tally covers every point once."""


class SearchProvenance(FactoryModel):
    sampler: str | None = None
    seed: int | None = None
    pruner: str | None = None
    parallelism: int | None = None
    study_cap: int | None = None
    trials_per_range: int | None = None
    profile: str | None = None
    proposer: str | None = None
    experiment_contract_v2: Digest | None = None
    contracts: dict[str, Digest] = {}
    study_ids: list[Identifier] = []
    space_digests: list[Digest] = []
    source_snapshot: Digest | None = None
    executed_code: Digest | None = None


class Selection(FactoryModel):
    rule: str = SELECTION_RULE
    trial: int | None = None
    study_trial: int | None = None
    dev_value: float | None = None
    metric: str | None = None
    direction: Literal["maximize", "minimize"] | None = None
    best_dev_value_any_trial: float | None = None
    reading: str = OPTIMISM_LABEL


class FrozenRef(FactoryModel):
    ref: str
    digest: Digest
    digest_verified: bool | None = None
    """True / False: the stored file's digest was compared; None: the file was not read."""
    search_block_agrees: bool | None = None
    """True / False: the frozen record's `search` block equals the ledger's trial, counts, seed and sampler;
    None: unread."""
    selected_trial_agrees: bool | None = None
    """True / False: the frozen record's `search.trial_number` is the study trial the ledger's adopted chain
    ends at (the selected trial); None: unread or nothing selected."""
    mlflow_run_id: str | None = None
    """The MLflow run the frozen record's trial output names (taken only from a digest-verified file)."""


class AcceptanceUse(FactoryModel):
    """Search trials and holdout evaluations side by side (separate counts). Read from the ledger: the budget
    (trials of the request) and the acceptance intake (evaluations). Never summed."""

    request_trials_consumed_all_loops: float | None
    """The request's WHOLE `trials` budget usage in the ledger: dev trials of ALL loops of this request, not
    only this loop."""
    loops_on_this_dev_split: int
    """Loops of this request (every one of them looked at the same dev split)."""
    repeated_loops_note: str = REPEATED_LOOPS_NOTE
    request_evaluations: int
    request_cap: int
    holdout_uses: dict[str, int]
    """holdout identity -> evaluations admitted for the case (all candidates, all requests)."""
    holdout_cap: int
    evaluations_admitted_during_loop: int
    """Intake rows of THIS request admitted between the loop's first event and its last (the search never
    submits one: expected 0)."""
    candidates_evaluated: list[Digest] = []
    rule: str = ACCEPTANCE_RULE


class StudyCheck(FactoryModel):
    """The study (working store) compared with the ledger's records."""

    db_exists: bool
    pickle_free: bool | None = None
    compared: int = 0
    agree: int = 0
    disagree: list[int] = []
    missing: list[int] = []
    refused: list[int] = []
    """Point proposals whose trial could not be read because the study store was refused (corrupt, not a
    study DB, symlink ...): not the same as `missing`."""
    refusal_codes: list[str] = []
    note: str = "the ledger is the record; the study is a working store that can be recreated"


class StudyReproduction(FactoryModel):
    study_id: str
    trials: int
    status: ReproStatus
    first_mismatch_trial: int | None = None
    points_asked: int | None = None
    replay_identical: bool | None = None
    """Whether every recorded point was re-asked identically (None: the replay did not run). `status` can
    still be `not_reproducible` when the history is incomplete or the space is unverified."""
    best_trial_recorded: int | None = None
    space_digest_verified: bool = False
    next_point: dict[str, Scalar] | None = None
    reasons: list[str] = []


class ReproductionResult(FactoryModel):
    """The measurement of a reproduction. `match` only when EVERY study's whole recorded sequence (points
    and best trial) was re-asked identically; a differing point is a `mismatch`; a precondition that fails
    (parallel, nothing told, space unknown) is `not_reproducible`. Neither is a success."""

    status: ReproStatus
    studies: list[StudyReproduction]
    caveat: str = REPRODUCE_CAVEAT
    optuna_version: str | None = None
    """The Optuna that ran THIS replay. The ledger does not record the version of the original search, so a
    version change between the two can explain a mismatch."""
    method: str = (
        "a fresh in-memory Optuna study per recorded study; for trial i the TPE sampler is re-created with "
        "the seed derived from (contract seed, i) and told the recorded outcomes of trials 0..i-1; the point "
        "it asks is compared with the recorded one (the recorded dev values are inputs: nothing is retrained "
        "or re-scored)"
    )
    reasons: list[str] = []


class SearchReport(FactoryModel):
    schema_version: Literal["factory.tuning.search_report/v1"] = SCHEMA
    case: CaseId
    request: Identifier
    loop: Identifier
    loop_state: str
    stop_reason: str | None = None
    stop_outcome: str | None = None
    stop_rule: dict[str, Scalar] = {}
    provenance: SearchProvenance
    ranges: list[SearchRange]
    counts: SearchCounts
    trials: list[SearchTrialRow]
    chain: list[ChainStep]
    selection: Selection
    frozen: FrozenRef | None = None
    acceptance: AcceptanceUse | None = None
    study_check: StudyCheck | None = None
    reproduction: ReproductionResult | None = None
    """None: not measured (never read as a match)."""
    ledger_chain_ok: bool | None = None
    """Whether the ledger's hash chain verified when the report was built (None: not checked)."""
    optimism: str = OPTIMISM_LABEL
    optimism_ja: str = OPTIMISM_JA
    looks_rule: str = LOOKS_RULE
    how_to_reproduce: str = REPRODUCE_HOWTO
    limitations: list[str] = list(LIMITS)

    @property
    def digest(self) -> str:
        return self.content_digest()


# ------------------------------------------------------------------ building (from the ledger fold)


def _scalar(value: Any) -> Scalar | None:
    if isinstance(value, bool | int | float):
        return value
    if isinstance(value, str):
        return value[:MAX_TEXT]
    return None


def _scalars(raw: Any) -> dict[str, Scalar]:
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, Scalar] = {}
    for k, v in raw.items():
        s = _scalar(v)
        if s is not None and isinstance(k, str):
            out[k[:MAX_TEXT]] = s
    return out


def _digest(value: Any) -> str | None:
    return value if isinstance(value, str) and value.startswith("sha256:") and len(value) == 71 else None


def _num(value: Any) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _range_doc(raw: Any) -> dict[str, dict[str, Any]]:
    """Admitted ranges as {path: {low, high} | {choices}} (the hypothesis's own numbers and choices)."""
    out: dict[str, dict[str, Any]] = {}
    if isinstance(raw, Mapping):
        for path, spec in raw.items():
            if isinstance(path, str) and isinstance(spec, Mapping):
                out[path[:MAX_TEXT]] = {
                    k: ([_scalar(c) for c in v] if isinstance(v, list | tuple) else _scalar(v))
                    for k, v in spec.items()
                    if k in ("low", "high", "choices")
                }
    return out


def _point_proposals(view: ExpView) -> dict[int, dict[str, Any]]:
    return {i: p["tuning"] for i, p in enumerate(view.proposals) if isinstance(p.get("tuning"), dict)}


def _outcome(view: ExpView, idx: int, refused: set[int]) -> tuple[Outcome, str | None, dict[str, Any] | None]:
    """The single outcome of point proposal `idx` and the study's typed record when the ledger holds it."""
    rec = (view.tuned.get(idx) or {}).get("record")
    if idx in refused:
        why = (rec or {}).get("outcome_reason") if isinstance(rec, dict) else None
        return "refused", why or "refused", rec if isinstance(rec, dict) else None
    if idx in view.sync_failed and rec is None:
        return "sync_failed", str(view.sync_failed[idx].get("reason", "")) or None, None
    if not isinstance(rec, dict):
        return "open", None, None
    state = rec.get("state")
    why = rec.get("outcome_reason")
    reason = why if isinstance(why, str) else None
    if state == "complete":
        return "complete", reason, rec
    if state == "cancelled":
        return "cancelled", reason, rec
    if state == "failed":
        return "failed", reason, rec
    return "open", reason, rec


def _chain(view: ExpView) -> list[ChainStep]:
    steps: list[ChainStep] = []
    obs = view.observation
    if obs is not None:
        m = obs.get("metric") or {}
        steps.append(
            ChainStep(
                trial=0,
                kind="start",
                dev_value=_num(m.get("value")),
                ci_low=_num(m.get("low")),
                ci_high=_num(m.get("high")),
            )
        )
    for n, t in sorted(view.trials.items()):
        dec = t.decision
        if n < 1 or not dec or dec.get("outcome") != "adopted":
            continue
        m = dec.get("metric") or {}
        d = dec.get("delta") or {}
        tu_raw = t.admitted.get("tuning")
        tu: dict[str, Any] = tu_raw if isinstance(tu_raw, dict) else {}
        steps.append(
            ChainStep(
                trial=n,
                proposal=t.proposal,
                study_trial=tu.get("trial_number"),
                kind="adopted",
                dev_value=_num(m.get("value")),
                ci_low=_num(m.get("low")),
                ci_high=_num(m.get("high")),
                delta_low=_num(d.get("low")),
            )
        )
    return steps


def _started(view: ExpView, idx: int) -> bool:
    t = next((x for x in view.trials.values() if x.n >= 1 and x.proposal == idx), None)
    return t is not None and any("trial_started" in a for a in t.attempts.values())


def build_search_report(
    view: ExpView,
    *,
    acceptance: AcceptanceUse | None = None,
    study_check: StudyCheck | None = None,
    reproduction: ReproductionResult | None = None,
    frozen: FrozenRef | None = None,
    ledger_chain_ok: bool | None = None,
) -> SearchReport:
    """The report of a search loop from its folded ledger events. Pure: no I/O. A loop that was not a search
    loop has no report (`ValueError`)."""
    tuning = view.created.get("tuning")
    if not isinstance(tuning, dict) or not tuning.get("enabled"):
        raise ValueError(f"{view.loop_id} is not a search loop: it has no search to report")
    points = _point_proposals(view)
    if len(points) > MAX_TRIALS:
        raise ValueError("too many points to report")
    refused = {int(r["proposal"]) for r in view.refusals if int(r["proposal"]) in points}
    range_refused = sum(1 for r in view.refusals if int(r["proposal"]) not in points)
    chain = _chain(view)
    chain_trials = {s.trial for s in chain if s.kind == "adopted"}

    rows: list[SearchTrialRow] = []
    tally = dict.fromkeys(OUTCOMES, 0)
    ran = 0
    scored = 0
    for idx, tu in sorted(points.items()):
        outcome, reason, rec = _outcome(view, idx, refused)
        tally[outcome] += 1
        trial = next((x for x in view.trials.values() if x.n >= 1 and x.proposal == idx), None)
        if _started(view, idx):
            ran += 1
        if trial is not None and trial.result is not None:
            scored += 1
        value = _num((rec or {}).get("value")) if outcome == "complete" else None
        params = _scalars((rec or {}).get("params") if rec else tu.get("params"))
        rows.append(
            SearchTrialRow(
                proposal=idx,
                trial=trial.n if trial is not None else None,
                study_id=tu.get("study_id"),
                study_trial=int(tu["trial_number"]) if isinstance(tu.get("trial_number"), int) else None,
                outcome=outcome,
                reason=reason,
                params=params,
                dev_value=value,
                prediction_digest=_digest((rec or {}).get("prediction_digest")),
                adopted=bool(trial and trial.decision and trial.decision.get("outcome") == "adopted"),
                in_chain=bool(trial and trial.n in chain_trials),
            )
        )
    asked = len(rows)
    named = {(str(t.get("study_id")), t.get("trial_number")) for t in points.values()}
    records_match_proposals = all(
        isinstance(rec := (view.tuned[i].get("record") or {}).get("tuning"), dict)
        and (rec.get("study_id"), rec.get("trial_number"))
        == (points[i].get("study_id"), points[i].get("trial_number"))
        for i in view.tuned
        if i in points
    ) and all(i in points for i in view.tuned)
    counts = SearchCounts(
        asked=asked,
        run=ran,
        complete=tally["complete"],
        failed=tally["failed"],
        cancelled=tally["cancelled"],
        refused=tally["refused"],
        open=tally["open"],
        sync_failed=tally["sync_failed"],
        range_proposals_refused=range_refused,
        looks_at_dev=scored + (1 if view.observation is not None else 0),
        distinct_study_trials=len(named),
        consistent=(asked == sum(tally.values()) and len(named) == asked and records_match_proposals),
    )

    ranges = []
    for r, info in sorted(view.ranges.items()):
        ids = {points[i].get("study_id") for i in info["points"] if i in points}
        ranges.append(
            SearchRange(
                proposal=r,
                model=info.get("model") if isinstance(info.get("model"), str) else None,
                space_digest=_digest(info.get("space_digest")) or "sha256:" + "0" * 64,
                study_id=next(iter(ids)) if len(ids) == 1 else None,
                ranges=_range_doc(info.get("ranges")),
                fixed=_scalars(info.get("fixed")),
                points=len(info["points"]),
                closed=bool(info["closed"]),
            )
        )

    pins_raw = view.created.get("pins")
    pins: dict[str, Any] = pins_raw if isinstance(pins_raw, dict) else {}
    contracts = {
        k: d
        for k, v in sorted(pins.items())
        if (k.endswith("_contract") or k == "budget_policy") and (d := _digest(v))
    }
    snap = view.created.get("source_snapshot")
    complete = [x for x in rows if x.dev_value is not None]
    direction = None
    if complete:
        recs = [e.get("record") or {} for e in view.tuned.values()]
        directions = {r.get("tuning", {}).get("direction") for r in recs if isinstance(r, dict)}
        directions.discard(None)
        direction = next(iter(directions)) if len(directions) == 1 else None
    best_any = None
    if complete and direction in ("maximize", "minimize"):
        vals = [x.dev_value for x in complete if x.dev_value is not None]
        best_any = max(vals) if direction == "maximize" else min(vals)
    end = chain[-1] if chain and chain[-1].kind == "adopted" else None
    selected_row = next((x for x in rows if end is not None and x.trial == end.trial), None)
    metric_name = ((view.observation or {}).get("metric") or {}).get("name")
    selection = Selection(
        trial=end.trial if end else None,
        study_trial=selected_row.study_trial if selected_row else None,
        dev_value=end.dev_value if end else None,
        metric=metric_name if isinstance(metric_name, str) else None,
        direction=direction,
        best_dev_value_any_trial=best_any,
    )
    final = view.final or {}
    return SearchReport(
        case=view.case,  # ty: ignore[invalid-argument-type]
        request=view.request,
        loop=view.loop_id,
        loop_state=view.state,
        stop_reason=view.reason if isinstance(view.reason, str) else None,
        stop_outcome=final.get("outcome") if isinstance(final.get("outcome"), str) else None,
        stop_rule=_scalars(final.get("stop_rule")),
        provenance=SearchProvenance(
            sampler=tuning.get("sampler"),
            seed=tuning.get("seed"),
            pruner=tuning.get("pruner"),
            parallelism=tuning.get("parallelism"),
            study_cap=tuning.get("study_cap"),
            trials_per_range=tuning.get("trials_per_range"),
            profile=view.created.get("profile"),
            proposer=view.created.get("proposer"),
            experiment_contract_v2=_digest(tuning.get("experiment_contract_v2")),
            contracts=contracts,
            study_ids=sorted({str(t["study_id"]) for t in points.values() if t.get("study_id")}),
            space_digests=sorted({r.space_digest for r in ranges if r.space_digest != "sha256:" + "0" * 64}),
            source_snapshot=_digest(snap.get("digest")) if isinstance(snap, dict) else None,
            executed_code=_digest(view.created.get("executed_code")),
        ),
        ranges=ranges,
        counts=counts,
        trials=rows,
        chain=chain,
        selection=selection,
        frozen=frozen,
        acceptance=acceptance,
        study_check=study_check,
        reproduction=reproduction,
        ledger_chain_ok=ledger_chain_ok,
    )


# ------------------------------------------------------------------ ledger reads (acceptance, frozen, study)


def acceptance_use(led: Ledger, view: ExpView) -> AcceptanceUse:
    """The request's trial budget usage (all its loops), its loop count and the holdout evaluations, read
    separately (the intake is only read)."""
    from mlops_factory.control.budget import Budget
    from mlops_factory.evaluation.intake import HOLDOUT_CAP, REQUEST_CAP, Intake
    from mlops_factory.loops.experiment import store

    used, _unknown = Budget(led).usage(f"request:{view.request}")
    intake = Intake(led)
    records = intake.records(request_id=view.request)
    holdouts = led.conn.execute(
        "SELECT holdout, COUNT(*) AS n FROM evaluation_intake WHERE case_id=? GROUP BY holdout"
        " ORDER BY holdout",
        (view.case,),
    ).fetchall()
    evs = store.events(led, view.loop_id)
    start, stop = (evs[0]["ts"], evs[-1]["ts"]) if evs else ("", "")
    during = sum(1 for r in records if start <= r.admitted_at <= stop)
    return AcceptanceUse(
        request_trials_consumed_all_loops=_num(used.get("trials")),
        loops_on_this_dev_split=len(store.loops_for(led, view.request)),
        request_evaluations=len(records),
        request_cap=REQUEST_CAP,
        holdout_uses={str(r["holdout"]): int(r["n"]) for r in holdouts},
        holdout_cap=HOLDOUT_CAP,
        evaluations_admitted_during_loop=during,
        candidates_evaluated=[r.candidate for r in records if _digest(r.candidate)],
    )


def _read_frozen(
    paths: FactoryPaths, view: ExpView
) -> tuple[str, str, bool | None, dict[str, Any] | None] | None:
    """(ref, recorded digest, digest verified?, parsed record) of the frozen record the loop wrote, or None
    when the loop froze nothing. The record is returned only when its file has the recorded digest."""
    final = view.final or {}
    ref, digest = final.get("frozen_ref"), _digest(final.get("frozen_digest"))
    if not isinstance(ref, str) or digest is None:
        return None
    verified: bool | None = None
    doc: dict[str, Any] | None = None
    path = paths.factory / ref
    with contextlib.suppress(OSError, ValueError):
        if path.resolve().is_relative_to(paths.factory.resolve()) and path.is_file():
            data = path.read_bytes()
            verified = digest_bytes(data) == digest
            parsed = json.loads(data)
            if verified and isinstance(parsed, dict):
                doc = parsed
    return ref, digest, verified, doc


def _frozen_run_id(doc: Mapping[str, Any] | None) -> str | None:
    evidence = doc.get("evidence") if isinstance(doc, Mapping) else None
    run = evidence.get("run") if isinstance(evidence, Mapping) else None
    rid = run.get("mlflow_run_id") if isinstance(run, Mapping) else None
    return rid if isinstance(rid, str) and rid else None


def frozen_ref(paths: FactoryPaths, view: ExpView, report: SearchReport) -> FrozenRef | None:
    """The frozen record the loop wrote, with its digest compared to the file and its `search` block to the
    ledger (None when the loop froze nothing)."""
    got = _read_frozen(paths, view)
    if got is None:
        return None
    ref, digest, verified, doc = got
    agrees: bool | None = None
    trial_agrees: bool | None = None
    if doc is not None:
        block = doc.get("search")
        if isinstance(block, dict):
            trial_agrees = (
                block.get("trial_number") == report.selection.study_trial
                if report.selection.study_trial is not None
                else None
            )
            agrees = bool(
                block.get("trial_number") == report.selection.study_trial
                and block.get("trials_searched") == len(view.tuned)
                and block.get("seed") == report.provenance.seed
                and block.get("sampler") == report.provenance.sampler
            )
        else:
            agrees = False  # a search loop's frozen record must carry its search block
    return FrozenRef(
        ref=ref,
        digest=digest,
        digest_verified=verified,
        search_block_agrees=agrees,
        selected_trial_agrees=trial_agrees,
        mlflow_run_id=_frozen_run_id(doc),
    )


def check_study(paths: FactoryPaths, view: ExpView) -> StudyCheck:
    """Compare the ledger's typed records with what the study holds. Does not modify the study (nothing is
    told). A store that is refused (corrupt, not a study DB) is reported as `refused` with the codes, which
    is not the same as a trial the study does not hold (`missing`)."""
    from mlops_factory.tuning.study import StudyRefusal, pickle_free, settle_orphan_trial, study_db_path

    db = study_db_path(paths, view.case)
    if not db.is_file():
        return StudyCheck(db_exists=False)
    agree, disagree, missing, refused = 0, [], [], []
    codes: set[str] = set()
    for idx, ev in sorted(view.tuned.items()):
        rec = ev.get("record") or {}
        tu = rec.get("tuning") or {}
        number = tu.get("trial_number")
        if not isinstance(number, int) or not isinstance(tu.get("study_id"), str):
            continue
        try:
            got = settle_orphan_trial(paths, view.case, tu["study_id"], number)
        except StudyRefusal as exc:
            refused.append(idx)
            codes.add(exc.code)
            continue
        if got is None:
            missing.append(idx)
        elif (got.state, got.params, got.value) == (rec.get("state"), rec.get("params"), rec.get("value")):
            agree += 1
        else:
            disagree.append(idx)
    return StudyCheck(
        db_exists=True,
        pickle_free=pickle_free(db),
        compared=agree + len(disagree) + len(missing),
        agree=agree,
        disagree=disagree,
        missing=missing,
        refused=refused,
        refusal_codes=sorted(codes),
    )


# ------------------------------------------------------------------ reproduction


def _best(records: Sequence[Mapping[str, Any]], direction: str) -> int | None:
    done: list[tuple[int, float]] = [
        (int(r["tuning"]["trial_number"]), float(r["value"]))
        for r in records
        if r.get("state") == "complete" and isinstance(r.get("value"), int | float)
    ]
    if not done:
        return None
    pick = max if direction == "maximize" else min
    best = pick(v for _, v in done)
    return min(n for n, v in done if v == best)  # the first trial that reached the best value


def _optuna_version() -> str | None:
    from importlib import metadata

    try:
        return metadata.version("optuna")
    except metadata.PackageNotFoundError:
        return None


def reproduce_records(
    records: Sequence[Mapping[str, Any]],
    dimensions: Sequence[Mapping[str, Any]] | None,
    *,
    cap: int | None,
    asked: int | None = None,
    space_digest: str | None = None,
    case: str | None = None,
    model: str | None = None,
    seeds: Sequence[int] | None = None,
) -> StudyReproduction:
    """Re-ask ONE study's recorded sequence from a fresh in-memory study (`tuning.study.reproduce_params`).

    `records` are the study's typed trial records (JSON), `dimensions` the admitted space's dimensions, `cap`
    the cap the study ran under (it fixes the TPE start-up trials) and `asked` the number of points the
    ledger says were asked from this study. `match` needs ALL of: every recorded point re-asked identically,
    the history complete (`asked` given and equal to the records, none still running), and the rebuilt space
    verified against the recorded digest (`seeds`, `model`, `space_digest` given and equal). A differing point
    is `mismatch`. A missing precondition (parallel history, nothing told, no space, bad records, a truncated
    history, an unverified space) is `not_reproducible`, also when the points that exist were re-asked
    identically (`replay_identical` says so)."""
    from pydantic import ValidationError

    from mlops_factory.tuning.space import Dimension, SearchSpace
    from mlops_factory.tuning.study import TrialRecord, reproduce_params

    name = str(((records[0].get("tuning") or {}).get("study_id")) if records else "")

    def out(status: ReproStatus, *reasons: str, **kw: Any) -> StudyReproduction:
        return StudyReproduction(
            study_id=name or "unknown",
            trials=len(records),
            points_asked=asked,
            status=status,
            reasons=list(reasons),
            **kw,
        )

    if not records:
        return out("not_reproducible", "no trial record")
    if not dimensions or cap is None or cap < 1:
        return out("not_reproducible", "the space or the study cap was not recorded")
    try:
        recs = [TrialRecord.model_validate(dict(r)) for r in records]
        dims = tuple(Dimension.model_validate(dict(d)) for d in dimensions)
    except ValidationError:
        return out("not_reproducible", "a recorded trial or dimension is not a valid typed record")
    if len({r.tuning.study_id for r in recs}) != 1:
        return out("not_reproducible", "the records belong to more than one study")
    if any(r.tuning.parallelism != 1 for r in recs):
        return out("not_reproducible", "the study did not run sequentially: no reproducibility is claimed")
    if not any(r.state == "complete" for r in recs):
        return out("not_reproducible", "no trial was told a value: there is nothing to reproduce from")
    ordered = sorted(recs, key=lambda r: r.tuning.trial_number)
    if [r.tuning.trial_number for r in ordered] != list(range(len(ordered))):
        return out("not_reproducible", "the records are not trials 0..n-1 of one study")
    space = SearchSpace(
        case=case or recs[0].case,  # ty: ignore[invalid-argument-type]
        model=model or "unknown",
        dimensions=dims,
        seeds=tuple(seeds or ()),
    )
    verified = False
    if seeds is not None and model is not None and space_digest is not None:
        verified = space.digest == space_digest
        if not verified:
            return out("not_reproducible", "the rebuilt space does not have the recorded digest")
    try:
        replayed = reproduce_params(ordered, space, cap=cap)
    except (ValueError, KeyError) as exc:
        return out("not_reproducible", f"the replay could not run ({type(exc).__name__})")
    n = len(ordered)
    first = next((i for i in range(n) if replayed[i] != dict(ordered[i].params)), None)
    recorded_best = _best([r.model_dump(mode="json") for r in ordered], ordered[0].tuning.direction)
    common: dict[str, Any] = {
        "best_trial_recorded": recorded_best,
        "space_digest_verified": verified,
        "next_point": dict(replayed[n]),
    }
    if first is not None:
        return out(
            "mismatch",
            f"trial {first}: the re-asked point differs from the recorded one",
            first_mismatch_trial=first,
            replay_identical=False,
            **common,
        )
    # the points that exist were re-asked identically; whether that is a MATCH depends on the history being
    # whole and the space being the recorded one
    gaps: list[str] = []
    if asked is None:
        gaps.append("the number of points asked was not given: the history cannot be shown complete")
    elif asked != n:
        gaps.append(f"the history is incomplete: {n} records for {asked} points asked from this study")
    if any(r.state == "running" for r in ordered):
        gaps.append("a trial of this study is still running (asked, not told)")
    if not verified:
        gaps.append(
            "the space digest was not verified (the contract's seeds were not available): "
            "the dimensions are taken from the ledger unchecked"
        )
    if gaps:
        return out("not_reproducible", *gaps, replay_identical=True, **common)
    return out("match", replay_identical=True, **common)


def reproduce(view: ExpView, *, seeds: Sequence[int] | None = None) -> ReproductionResult:
    """Measure the reproduction of every study of the loop from the ledger's recorded trial history.

    `seeds` (the contract's seeds) lets the rebuilt space's digest be compared with the recorded one; without
    them the result cannot be a `match` (the space is unverified). The history must be whole: the points the
    proposal events name for a study are compared with its records, so a prefix of a genuine history, a point
    still open or a trial the study could not be asked about is `not_reproducible`. `match` requires every
    study to match; one `mismatch` makes the result a `mismatch`; otherwise a `not_reproducible` study makes
    the result `not_reproducible`. A loop without a recorded trial is `not_reproducible`."""
    tuning = view.created.get("tuning") or {}
    cap = tuning.get("study_cap")
    by_study: dict[str, list[dict[str, Any]]] = {}
    for _idx, ev in sorted(view.tuned.items()):
        rec = ev.get("record")
        if isinstance(rec, dict) and isinstance((rec.get("tuning") or {}).get("study_id"), str):
            by_study.setdefault(rec["tuning"]["study_id"], []).append(rec)
    asked: dict[str, int] = {}
    for tu in _point_proposals(view).values():
        if isinstance(tu.get("study_id"), str):
            asked[tu["study_id"]] = asked.get(tu["study_id"], 0) + 1
    studies: list[StudyReproduction] = []
    for study_id in sorted(set(by_study) | set(asked)):
        recs = sorted(by_study.get(study_id, []), key=lambda r: r["tuning"]["trial_number"])
        if not recs:
            studies.append(
                StudyReproduction(
                    study_id=study_id,
                    trials=0,
                    points_asked=asked.get(study_id),
                    status="not_reproducible",
                    reasons=["the ledger holds no trial record of this study"],
                )
            )
            continue
        digest = recs[0].get("space_digest")
        info = next((i for i in view.ranges.values() if i.get("space_digest") == digest), None)
        studies.append(
            reproduce_records(
                recs,
                (info or {}).get("dimensions"),
                cap=cap if isinstance(cap, int) else None,
                asked=asked.get(study_id),
                space_digest=digest if isinstance(digest, str) else None,
                case=view.case,
                model=(info or {}).get("model"),
                seeds=seeds,
            )
        )
    if not studies:
        return ReproductionResult(
            status="not_reproducible",
            studies=[],
            reasons=["the ledger holds no trial record of this loop"],
            optuna_version=_optuna_version(),
        )
    statuses = {s.status for s in studies}
    status: ReproStatus = (
        "mismatch"
        if "mismatch" in statuses
        else "not_reproducible"
        if "not_reproducible" in statuses
        else "match"
    )
    return ReproductionResult(
        status=status,
        studies=studies,
        reasons=[] if status == "match" else sorted({r for s in studies for r in s.reasons}),
        optuna_version=_optuna_version(),
    )


def gate_on_ledger_chain(result: ReproductionResult, chain_ok: bool | None) -> ReproductionResult:
    """A `match` read from a ledger whose hash chain does not verify (or was not checked) is not a match: the
    recorded history is what the replay trusts. Other results are returned unchanged."""
    if result.status != "match" or chain_ok is True:
        return result
    why = (
        "the ledger's hash chain does not verify: the recorded history cannot be trusted"
        if chain_ok is False
        else "the ledger's hash chain was not checked"
    )
    return result.model_copy(update={"status": "not_reproducible", "reasons": [*result.reasons, why]})


# ------------------------------------------------------------------ high level (ledger + paths)


def report_for_loop(
    paths: FactoryPaths,
    led: Ledger,
    loop: str,
    *,
    study: bool = False,
    reproduce_it: bool = False,
    seeds: Sequence[int] | None = None,
) -> SearchReport:
    """The loop's report with the acceptance use, the frozen record check and, on request, the study
    cross-check and the reproduction measurement (otherwise those two say `not measured`)."""
    from mlops_factory.loops.experiment import store

    view = store.fold(led, loop)
    base = build_search_report(view, acceptance=acceptance_use(led, view))
    chain_ok = not led.verify_chain()
    return build_search_report(
        view,
        acceptance=base.acceptance,
        frozen=frozen_ref(paths, view, base),
        study_check=check_study(paths, view) if study else None,
        reproduction=(gate_on_ledger_chain(reproduce(view, seeds=seeds), chain_ok) if reproduce_it else None),
        ledger_chain_ok=chain_ok,
    )


@dataclass(frozen=True)
class SearchLink:
    """How (or whether) a candidate is tied to a search of its request. `basis`:

    - `run`: a frozen search loop's digest-verified frozen record names the candidate's MLflow run (a link);
    - `only_frozen_loop`: no run could be compared and the request has exactly ONE frozen search loop: it is
      shown as context, NOT as proof that the candidate is its product;
    - `caller`: the report was supplied by the caller (no lookup was made);
    - `not_tied`: a search exists for the request but the candidate cannot be tied to it (several frozen
      loops none of which names its run, a frozen record that names another run, or no loop that froze):
      nothing is attached and the candidate may not be the product of any search."""

    basis: Literal["run", "only_frozen_loop", "caller", "not_tied"]
    search_loops: int
    frozen_loops: int
    note: str
    loop: str | None = None


@dataclass(frozen=True)
class SearchLookup:
    report: SearchReport | None
    link: SearchLink


def lookup_search(
    paths: FactoryPaths, request: str, case: str | None = None, *, run_id: str | None = None
) -> SearchLookup | None:
    """The search of `request` that a candidate (with MLflow run `run_id`) may belong to, and how firm the
    link is. None: no ledger, or no search loop for the request (the candidate is not a searched one as far
    as the ledger knows, and its card is unchanged). The candidate manifest (v1) has no study reference, so:
    a frozen record that names the candidate's run is a real link; otherwise only a request with exactly one
    frozen search loop (whose frozen record does not name another run) gives context; otherwise nothing is
    attached."""
    if not paths.control_db.is_file():
        return None
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.loops.experiment import store

    with Ledger(paths.control_db) as led:
        searches = []
        for lid in store.loops_for(led, request):
            view = store.fold(led, lid)
            tuning = view.created.get("tuning")
            if isinstance(tuning, dict) and tuning.get("enabled") and (case is None or view.case == case):
                searches.append((lid, view))
        if not searches:
            return None
        frozen = [(lid, v) for lid, v in searches if v.state == "frozen"]
        named = {
            lid: _frozen_run_id((_read_frozen(paths, v) or ("", "", None, None))[3]) for lid, v in frozen
        }
        n, f = len(searches), len(frozen)

        def attach(lid: str, basis: Literal["run", "only_frozen_loop"], note: str) -> SearchLookup:
            return SearchLookup(report_for_loop(paths, led, lid), SearchLink(basis, n, f, note, lid))

        tied = [lid for lid, _ in frozen if run_id is not None and named[lid] == run_id]
        if tied:
            return attach(tied[-1], "run", "the loop's frozen record names this candidate's MLflow run")
        known_other = [lid for lid, _ in frozen if run_id is not None and named[lid] is not None]
        if f == 1 and not known_other:
            return attach(
                frozen[0][0],
                "only_frozen_loop",
                "the only frozen search loop of this request; its frozen record does not name the "
                "candidate's run, so the candidate may not be its product",
            )
        if not frozen:
            why = "no search loop of this request froze a candidate"
        elif f == 1:
            why = "the only frozen search loop's frozen record names another run than the candidate's"
        else:
            why = "several search loops of this request froze a candidate and none names this candidate's run"
        return SearchLookup(None, SearchLink("not_tied", n, f, why))


def find_search_report(
    paths: FactoryPaths, request: str, case: str | None = None, *, run_id: str | None = None
) -> SearchReport | None:
    """The report `lookup_search` attaches to a candidate, or None (nothing to attach)."""
    found = lookup_search(paths, request, case, run_id=run_id)
    return None if found is None else found.report


def write_search_report(paths: FactoryPaths, report: SearchReport) -> Path:
    """Write the report as canonical JSON under `.factory/reports/tuning/<loop>.json` (atomic)."""
    d = paths.reports / "tuning"
    d.mkdir(parents=True, exist_ok=True)
    target = d / f"{report.loop}.json"
    tmp = d / f".{report.loop}.json.tmp"
    tmp.write_bytes(canonical_bytes(report.model_dump(mode="json")))
    os.replace(tmp, target)
    return target


# ------------------------------------------------------------------ text for people


def _v(x: float | int | None) -> str:
    return "not available" if x is None else repr(x)


def render_text(report: SearchReport) -> str:
    """The report for people (plain text; every dev value carries the optimism label)."""
    c, p = report.counts, report.provenance
    lines = [
        f"search report: {report.case} request {report.request} loop {report.loop} (digest {report.digest})",
        f"  READ FIRST: every dev value below is {report.optimism}",
        f"  {report.optimism_ja}",
        f"  state {report.loop_state}; stop reason {report.stop_reason}; outcome {report.stop_outcome}; "
        f"ledger hash chain intact: {report.ledger_chain_ok}",
        f"  sampler {p.sampler}, seed {p.seed}, pruner {p.pruner}, parallelism {p.parallelism}, "
        f"study cap {p.study_cap}",
        f"  points asked {c.asked}: run {c.run}, complete {c.complete}, failed {c.failed}, "
        f"cancelled {c.cancelled}, refused {c.refused}, open {c.open}, sync failed {c.sync_failed}",
        f"  looks at the dev split: {c.looks_at_dev} ({report.looks_rule})",
        f"  experiment contract v2 {p.experiment_contract_v2}; spaces {', '.join(p.space_digests) or 'none'}",
        "  trials (dev value; OPTIMISTIC):",
    ]
    for t in report.trials:
        lines.append(
            f"    point {t.proposal} trial {t.trial} study {t.study_id}#{t.study_trial} {t.outcome}"
            f"{'/' + t.reason if t.reason else ''} dev {_v(t.dev_value)}"
            f"{' (OPTIMISTIC)' if t.dev_value is not None else ''}"
            f"{' [adopted]' if t.adopted else ''} params {json.dumps(t.params, sort_keys=True)}"
        )
    lines.append("  adopted-incumbent chain:")
    for s in report.chain:
        lines.append(f"    trial {s.trial} {s.kind} dev {_v(s.dev_value)} (OPTIMISTIC)")
    sel = report.selection
    lines.append(
        f"  selected: trial {sel.trial} (study trial {sel.study_trial}) dev {_v(sel.dev_value)} "
        f"(OPTIMISTIC); best dev value among all trials {_v(sel.best_dev_value_any_trial)} (OPTIMISTIC); "
        f"rule: {sel.rule}"
    )
    if report.acceptance is None:
        lines.append("  acceptance use: not measured")
    else:
        a = report.acceptance
        lines += [
            f"  trials consumed by this request, ALL its loops (dev): "
            f"{_v(a.request_trials_consumed_all_loops)}; "
            f"loops of this request on the same dev split: {a.loops_on_this_dev_split}",
            f"  {a.repeated_loops_note}",
            f"  holdout evaluations: this request {a.request_evaluations}/{a.request_cap}; per holdout "
            f"{json.dumps(a.holdout_uses, sort_keys=True)} (cap {a.holdout_cap}); admitted while the loop "
            f"ran {a.evaluations_admitted_during_loop}",
            f"  {a.rule}",
        ]
    r = report.reproduction
    if r is None:
        lines.append("  reproduction: not measured")
    else:
        lines.append(f"  reproduction: {r.status.upper()}" + "".join(f"; {x}" for x in r.reasons))
        lines.append(f"    caveat: {r.caveat} (replayed with Optuna {r.optuna_version})")
        for sr in r.studies:
            lines.append(
                f"    {sr.study_id}: {sr.status} over {sr.trials} records for {sr.points_asked} points "
                "asked; "
                f"replay identical {sr.replay_identical}; space digest verified {sr.space_digest_verified}; "
                f"best trial recorded {sr.best_trial_recorded}"
            )
    if report.study_check is not None:
        k = report.study_check
        lines.append(
            f"  study check: db {k.db_exists}, pickle free {k.pickle_free}, agree {k.agree}/{k.compared}, "
            f"missing {k.missing}, disagree {k.disagree}, refused {k.refused} {k.refusal_codes}"
        )
    lines.append(f"  how to reproduce: {report.how_to_reproduce}")
    lines += [f"  limit: {x}" for x in report.limitations]
    return "\n".join(lines) + "\n"


def _contract_seeds(root: Path, case: str) -> Sequence[int] | None:
    """The seeds of the case's current experiment contract v2 (to verify the rebuilt space's digest), or None
    when it cannot be read (the replay then runs with the space unverified, and says so)."""
    try:
        from mlops_factory.loops.experiment.searching import load_experiment_v2

        return [int(x) for x in load_experiment_v2(root, case).seeds]
    except Exception:  # noqa: BLE001 - an unreadable contract only means the space digest is not verified
        return None


def report_command(
    root: Path,
    request: str,
    *,
    loop: str | None = None,
    fmt: Literal["json", "text"] = "json",
    study: bool = False,
    reproduce_it: bool = False,
    write: bool = False,
    seeds: Sequence[int] | None = None,
) -> tuple[str, int]:
    """What `factory tune report` prints and its exit code. 0: reported (and, when asked, reproduced:
    `match`); 1: no search loop for the request, or the reproduction is a `mismatch`; 2: the reproduction is
    `not_reproducible` (a measurement that could not be made is not a success). With `reproduce_it` and no
    `seeds`, the current contract's seeds verify the rebuilt space's digest (an edited contract then gives
    `not_reproducible`: the space is not the recorded one)."""
    from mlops_factory.control.ledger import Ledger
    from mlops_factory.loops.experiment import store

    paths = FactoryPaths(root)
    if not paths.control_db.is_file():
        return f"tune report: no ledger in {root}\n", 1
    with Ledger(paths.control_db) as led:
        ids = store.loops_for(led, request)
        search_ids = [i for i in ids if (store.fold(led, i).created.get("tuning") or {}).get("enabled")]
        pick = loop if loop is not None else (search_ids[-1] if search_ids else None)
        if pick is None or pick not in search_ids:
            return f"tune report: no search loop {loop or ''} for request {request}\n", 1
        if reproduce_it and seeds is None:
            seeds = _contract_seeds(root, store.fold(led, pick).case)
        rep = report_for_loop(paths, led, pick, study=study, reproduce_it=reproduce_it, seeds=seeds)
    if write:
        write_search_report(paths, rep)
    text = (
        render_text(rep)
        if fmt == "text"
        else json.dumps(rep.model_dump(mode="json"), sort_keys=True, ensure_ascii=False) + "\n"
    )
    code = 0
    if rep.reproduction is not None:
        code = {"match": 0, "mismatch": 1, "not_reproducible": 2}[rep.reproduction.status]
    return text, code
