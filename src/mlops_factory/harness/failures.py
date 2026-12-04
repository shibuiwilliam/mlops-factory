"""Failure taxonomy of the harness and the registry of real failures turned into regressions (H05).

Every failure the Factory observes is classified by a fixed table from the *signal* that showed it:
the channel it was observed on (`source`) and that channel's stable code (`code`). Both must match
a table key exactly (nothing is normalised or guessed) and nothing is inferred from output text, so
the same signal always gets the same class (ADR-0032).

Kinds (`KINDS`, the first seven values of `contracts.manifests.FailureClass`):

| kind | meaning |
|---|---|
| spec_unclear | a human decision about the task, contract or threshold is missing |
| data_violation | the data broke its contract (leakage, schema, a changed holdout) |
| implementation_bug | code (of a change, a candidate or the Factory) behaves wrongly |
| dependency_environment | a dependency, the CLI, the device or the host environment failed |
| compute_resource | wall time, memory, output size or a budget ran out |
| no_statistical_improvement | the evaluator could not show that the candidate is better |
| policy_denied | a policy, protection or human stop refused to continue |

The run-level classes of `FailureClass` that are not kinds map onto them (`job` source): device
errors, transient infrastructure and lost jobs are `dependency_environment`, timeouts are
`compute_resource`, cancellations (a person or the kill switch) are `policy_denied`.

Subject: what the failure is evidence *about*:

- `model`: a frozen candidate's behaviour or measured quality (the protected evaluator's verdict
  and refusals about the candidate's own outputs);
- `data`: product data and its contracts;
- `change`: a code change under development failed the harness's checks (development loop);
- `harness`: the Factory itself and its host: its code, tests, hooks, Claude adapter, planner,
  ledger, executor jobs, budgets and protections (H01-R1 test interference, W01-R1 migration race).

Model outcomes (`regressed`, `below_floor`, `no_improvement`, `inconclusive`) come only from an
evaluator verdict (`evaluation_gate`). Whether a verdict is acceptance evidence is never taken from
a caller or a stored field: it is derived from an evaluation report in the report store
(`classify_report`: `interfaces.evaluation.load_report`, then G02's `evidence_problems`).

- `current`: the report loads, matches its digest and G02 found no problem. Only these count as a
  model's measured performance, once per report (`summarize(..., paths=...)`).
- `stale`: G02 found problems (the evaluator, a contract, the holdout or the candidate changed: X19,
  or the report was not produced by an admitted evaluation). A `policy_denied` harness failure.
- `unverified`: no report is bound (a dev-side gate result in memory, a record without a report) or
  the report could not be checked (no project paths). Counted apart, never as a model outcome.

`summarize` re-derives every record: from the report when one is bound, else from the table. A stored
record or a trace (a local, unsigned artifact) is a claim, so it can neither move a harness failure
into the model counts nor create a model regression (H05-S4).

`RECORDED` registers failures that really happened, each with its minimal reproduction, cause,
fix, the files holding the fix, the regression test node ids and where the fix is documented.
`registry_problems` checks the entries statically; `run_problems` runs every regression node id
in a pytest subprocess and requires each to pass (the real check).

    python -m mlops_factory.harness.failures check     exit 1 when the registry has problems
    python -m mlops_factory.harness.failures list
"""

from __future__ import annotations

import argparse
import ast
import itertools
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, get_args

from pydantic import Field, StringConstraints, model_validator

from mlops_factory.contracts.base import Digest, FactoryModel
from mlops_factory.contracts.manifests import FailureClass
from mlops_factory.contracts.tasks import EXPLICIT_ONLY_MARKERS, OFFLINE_MARKER_EXPR

FailureKind = Literal[
    "spec_unclear",
    "data_violation",
    "implementation_bug",
    "dependency_environment",
    "compute_resource",
    "no_statistical_improvement",
    "policy_denied",
]
KINDS: tuple[str, ...] = get_args(FailureKind)
Subject = Literal["model", "data", "change", "harness"]
SUBJECTS: tuple[str, ...] = get_args(Subject)
ModelOutcome = Literal["regressed", "below_floor", "no_improvement", "inconclusive"]
OUTCOMES: tuple[str, ...] = get_args(ModelOutcome)
Evidence = Literal["current", "stale", "unverified"]

CODE_PATTERN = r"^[a-z][a-z0-9_.]*(?::[a-z0-9_.\-]+)*$"
Code = Annotated[str, StringConstraints(pattern=CODE_PATTERN, max_length=80)]
PROBLEM_CODE = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
FAILURE_ID = re.compile(r"^[A-Z][0-9]{2}-R[0-9]+$")
SUMMARY_SCHEMA = "factory.failure-summary/v1"


class UnclassifiedFailure(ValueError):
    """The signal is not in the table: extend the table (with an ADR), never guess a class."""


@dataclass(frozen=True)
class Rule:
    kind: FailureKind
    subject: Subject
    outcome: ModelOutcome | None = None


def _rules(source: str, rule: Rule, *codes: str) -> dict[str, Rule]:
    return {f"{source}:{c}": rule for c in codes}


H: Subject = "harness"
RULES: dict[str, Rule] = {
    # W01 executor / dispatcher `failure_class` of a job (the FailureClass contract)
    **_rules("job", Rule("spec_unclear", H), "spec_unclear"),
    **_rules("job", Rule("implementation_bug", H), "implementation_bug"),
    **_rules(
        "job",
        Rule("dependency_environment", H),
        "dependency_environment",
        "device_error",
        "infrastructure_transient",
        "lost",
    ),
    **_rules("job", Rule("compute_resource", H), "compute_resource", "timeout"),
    **_rules("job", Rule("policy_denied", H), "policy_denied", "cancelled"),
    **_rules("job", Rule("data_violation", "data"), "data_violation"),
    # a trial's own classification: a self-report, so never a model outcome
    **_rules("job", Rule("no_statistical_improvement", "model"), "no_statistical_improvement"),
    # H04 development loop: failure records (`failure:<kind>`) and pause reasons (`pause:<reason>`)
    **_rules("dev_loop", Rule("implementation_bug", "change"), "failure:fast", "failure:scenario"),
    **_rules("dev_loop", Rule("policy_denied", "change"), "failure:diff"),
    **_rules("dev_loop", Rule("spec_unclear", "change"), "pause:spec_unclear"),
    **_rules(
        "dev_loop",
        Rule("compute_resource", "change"),
        "pause:time_budget",
        "pause:cost_budget",
        "pause:cost_unknown",
    ),
    **_rules(
        "dev_loop", Rule("policy_denied", "change"), "pause:stray_processes", "pause:new_acceptance_tests"
    ),
    **_rules(
        "dev_loop",
        Rule("policy_denied", H),
        "pause:protected_changed",
        "pause:evidence_tampered",
        "pause:checkpoint_tampered",
        "pause:completion_refused",
        "pause:kill_switch",
    ),
    **_rules("dev_loop", Rule("dependency_environment", H), "pause:claude_unavailable"),
    **_rules("dev_loop", Rule("implementation_bug", H), "pause:harness_error", "pause:step_cap"),
    # H02 Claude adapter `error_class`
    **_rules(
        "claude",
        Rule("dependency_environment", H),
        "cli_missing",
        "cli_incompatible",
        "cli_error",
        "invalid_json",
    ),
    **_rules("claude", Rule("compute_resource", H), "timeout"),
    **_rules("claude", Rule("implementation_bug", "change"), "schema_violation"),
    **_rules("claude", Rule("policy_denied", H), "refused_request"),
    # G01/G02 gate verdict: the reason code that decided it. A drop against the current model is a
    # regression; an initial candidate below the absolute floor is not (there is no previous model)
    **_rules(
        "evaluation_gate",
        Rule("no_statistical_improvement", "model", "regressed"),
        "regressed",
        "slice_regression",
    ),
    **_rules("evaluation_gate", Rule("no_statistical_improvement", "model", "below_floor"), "below_floor"),
    **_rules(
        "evaluation_gate",
        Rule("no_statistical_improvement", "model", "no_improvement"),
        "no_clear_difference",
        "floor_uncertain",
        "slice_inconclusive",
    ),
    **_rules(
        "evaluation_gate",
        Rule("no_statistical_improvement", "model", "inconclusive"),
        "class_missing",
        "min_samples",
        "evidence_missing",
        "metric_undefined",
        "ci_too_wide",
        "slice_too_small",
        "slice_undefined",
    ),
    **_rules("evaluation_gate", Rule("spec_unclear", "model", "inconclusive"), "threshold_pending"),
    # G02 intake / acceptance refusals (`EvaluationRefused.reason`, `evidence_problems` codes); the
    # list is checked against the codes raised in evaluation/acceptance.py and intake.py
    **_rules(
        "evaluation_refusal",
        Rule("policy_denied", H),
        "evaluator_changed",
        "evaluator_mismatch",
        "request_tainted",
        "holdout_limit",
        "request_limit",
        "attempts_exhausted",
        "conflict",
        "in_progress",
        "lease_lost",
        "repin_denied",
        "invalid_request_id",
        "request_mismatch",
        "request_state",
        "not_a_digest",
        "non_default_evaluator",
        "non_default_loader",
        "not_from_intake",
        "candidate_changed",
        "baseline_changed",
        "candidate_code_changed",
        "baseline_code_changed",
        "candidate_unverified",
        "baseline_unverified",
        "candidate_mismatch",
        "contract_changed",
        "contract_mismatch",
        "baseline_invalid",
        "refused",  # a recorded refusal re-raised without its reason
    ),
    **_rules(
        "evaluation_refusal",
        Rule("data_violation", "data"),
        "holdout_changed",
        "holdout_mismatch",
        "acceptance_data",
    ),
    **_rules(
        "evaluation_refusal",
        Rule("implementation_bug", "model"),
        "predictor_load",
        "predictor_error",
        "output_schema",
        "coverage",
        "frozen_config",
    ),
    **_rules(
        "evaluation_refusal",
        Rule("implementation_bug", H),
        "evaluator_bundle",
        "gate_error",
        "report_unavailable",
        "case_not_supported",
    ),
    **_rules("evaluation_refusal", Rule("spec_unclear", H), "contract_unreadable"),
    # W03 budget, D02 data gates, H02 hooks, exceptions caught by a controller
    **_rules("budget", Rule("compute_resource", H), "denied"),
    **_rules("data_check", Rule("data_violation", "data"), "leakage", "schema", "split", "point_in_time"),
    **_rules("hook", Rule("policy_denied", H), "deny", "false_refusal"),
    **_rules("runtime", Rule("compute_resource", H), "timeout", "memory"),
    **_rules("runtime", Rule("dependency_environment", H), "import", "os_error"),
    **_rules("runtime", Rule("implementation_bug", H), "exception"),
    # failures of the Factory's own machinery found while developing it (RECORDED)
    **_rules("test", Rule("implementation_bug", "change"), "assertion"),
    **_rules("test", Rule("dependency_environment", H), "interference", "stale_bytecode"),
    **_rules("test", Rule("compute_resource", H), "timing"),
    **_rules("planner", Rule("implementation_bug", H), "wrong_plan"),
    **_rules("ledger", Rule("implementation_bug", H), "race", "migration"),
    **_rules(
        "verify",
        Rule("implementation_bug", H),
        "forged_pass",
        "process_overlap",
        "unrelated_failure",
        "evidence_overwritten",  # H01-R3 (M3): a second run's log replaced the first run's
    ),
    **_rules("verify", Rule("policy_denied", H), "source_changed"),
}
# Stop rules repeat a failure; they are not a failure of their own (`loop_outcome` uses the last one)
STOP_RULES = ("same_failure_twice", "max_fixes")
GATE_INFORMATIONAL = ("improved", "floor_met", "note", "secondary_skipped")


def codes_of(source: str) -> frozenset[str]:
    """Every code the table knows for `source` (the vocabulary traces may keep)."""
    return frozenset(k.split(":", 1)[1] for k in RULES if k.split(":", 1)[0] == source)


# ----------------------------------------------------------------------------------- classification


@dataclass(frozen=True)
class Signal:
    """How a failure showed up. For `evaluation_gate` a caller may only say `unverified` (default)
    or `stale`; `current` is derived from a stored report (`classify_report`) and refused here."""

    source: str
    code: str
    evidence: Evidence | None = None
    problems: tuple[str, ...] = ()


class Classification(FactoryModel):
    kind: FailureKind
    subject: Subject
    source: Code
    code: Code
    rule: Annotated[str, StringConstraints(max_length=120)]
    model_outcome: ModelOutcome | None = None
    evidence: Evidence | None = None
    report: Digest | None = None  # the evaluation report the verdict was derived from
    problems: Annotated[list[Code], Field(max_length=8)] = []

    @model_validator(mode="after")
    def _evidence_is_bound_to_a_report(self) -> Classification:
        gate = self.source == "evaluation_gate"
        if self.model_outcome is not None and not (
            gate and self.subject == "model" and self.evidence in ("current", "unverified")
        ):
            raise ValueError(
                "only an evaluator verdict on current or unverified evidence has a model outcome"
            )
        if gate and self.evidence is None:
            raise ValueError("an evaluator verdict states its evidence")
        if not gate and (self.evidence is not None or self.report is not None):
            raise ValueError("only an evaluator verdict has evidence or a report")
        if self.evidence == "current" and (
            self.report is None or self.problems or self.model_outcome is None
        ):
            raise ValueError("current evidence needs a report, no problems and a model outcome")
        if self.evidence == "unverified" and self.report is not None:
            raise ValueError("a verdict bound to a report is current or stale, never unverified")
        if self.evidence == "stale" and (self.subject, self.kind) != ("harness", "policy_denied"):
            raise ValueError("a verdict on stale evidence is a policy_denied harness failure")
        return self

    @property
    def harness_failure(self) -> bool:
        return self.subject == "harness"

    @property
    def model_regression(self) -> bool:
        """A drop of a model's performance, shown by a current acceptance report."""
        return self.model_outcome == "regressed" and self.evidence == "current" and self.report is not None


def _problem_codes(problems: Iterable[str]) -> list[str]:
    """The codes of G02 `evidence_problems` entries ("code: detail"); anything else is unrecognized."""
    out = set()
    for p in problems:
        head = str(p).split(":", 1)[0]
        out.add(head if PROBLEM_CODE.match(head) else "unrecognized_problem")
    return sorted(out)[:8]


def _make(
    key: str,
    rule: Rule,
    *,
    evidence: Evidence | None = None,
    report: str | None = None,
    problems: Sequence[str] = (),
) -> Classification:
    source, code = key.split(":", 1)
    if evidence == "stale":
        return Classification(
            kind="policy_denied",
            subject=H,
            source=source,
            code=code,
            rule=f"{key}:stale_evidence",
            evidence="stale",
            report=report,
            problems=list(problems) or ["evidence_unknown"],
        )
    return Classification(
        kind=rule.kind,
        subject=rule.subject,
        source=source,
        code=code,
        rule=key,
        model_outcome=rule.outcome if evidence is not None else None,
        evidence=evidence,
        report=report,
        problems=list(problems) if evidence is not None else [],
    )


def _rule(source: object, code: object) -> tuple[str, Rule]:
    """The table row for exactly `source:code` (no case or whitespace normalisation)."""
    if not isinstance(source, str) or not isinstance(code, str):
        raise UnclassifiedFailure(f"a signal is two strings, not {source!r}:{code!r}")
    key = f"{source}:{code}"
    if source == "dev_loop" and code.removeprefix("pause:") in STOP_RULES:
        raise UnclassifiedFailure(f"{key} is a stop rule: classify the failure it repeated (loop_outcome)")
    rule = RULES.get(key)
    if rule is None:
        raise UnclassifiedFailure(f"no rule for {key[:120]!r}")
    return key, rule


def classify(signal: Signal) -> Classification:
    """The class of one signal, from the table (`UnclassifiedFailure` if it is not there)."""
    key, rule = _rule(signal.source, signal.code)
    if signal.source != "evaluation_gate":
        return _make(key, rule)
    if signal.evidence == "current":
        raise UnclassifiedFailure(
            "current evidence is derived from a stored evaluation report (classify_report), "
            "never stated by a caller"
        )
    evidence: Evidence = "stale" if signal.evidence == "stale" else "unverified"
    problems = _problem_codes(signal.problems) if evidence == "stale" else []
    return _make(key, rule, evidence=evidence, problems=problems)


def gate_code(verdict: str, reasons: Sequence[str]) -> str | None:
    """The reason code that decided a non-passing verdict (None for `pass`)."""
    if verdict == "pass":
        return None
    codes = [r.split(":", 1)[0].strip() for r in reasons]
    decisive = [c for c in codes if c not in GATE_INFORMATIONAL and f"evaluation_gate:{c}" in RULES]
    fails = [c for c in decisive if RULES[f"evaluation_gate:{c}"].outcome in ("regressed", "below_floor")]
    if verdict == "fail":
        return fails[0] if fails else (decisive[0] if decisive else "gate_unexplained")
    return next((c for c in decisive if c not in fails), decisive[0] if decisive else "gate_unexplained")


def classify_gate(result: Any) -> Classification | None:
    """An in-memory verdict (`GateResult`, e.g. a dev-side gate): its evidence is `unverified`.
    Acceptance evidence is only ever derived from a stored report (`classify_report`)."""
    code = gate_code(result.verdict, list(result.reasons))
    return classify(Signal("evaluation_gate", code)) if code else None


def classify_report(paths: Any, digest: str) -> Classification | None:
    """The class of a stored evaluation report (None if it passed), derived only from the report store.

    The report is loaded with `interfaces.evaluation.load_report` (which re-checks its digest) and its
    evidence is checked with G02's `evidence_problems`: no problem -> `current`, else `stale`. A report
    that cannot be loaded is a `report_unavailable` refusal (harness)."""
    from mlops_factory.evaluation.acceptance import evidence_problems  # G02: always checked
    from mlops_factory.interfaces.evaluation import ReportStoreError, load_report

    try:
        report = load_report(paths, digest)
    except ReportStoreError:
        return classify(Signal("evaluation_refusal", "report_unavailable"))
    code = gate_code(report.verdict, list(report.reasons))
    if code is None:
        return None
    key, rule = _rule("evaluation_gate", code)
    problems = evidence_problems(paths, digest)
    if problems:
        return _make(key, rule, evidence="stale", report=digest, problems=_problem_codes(problems))
    return _make(key, rule, evidence="current", report=digest)


_EXCEPTIONS: tuple[tuple[str, str, str], ...] = (
    # (class name in the MRO, source, code); first match wins. Matched by name: no heavy imports.
    ("EvaluationRefused", "evaluation_refusal", ""),
    ("BudgetDenied", "budget", "denied"),
    ("LeakageError", "data_check", "leakage"),
    ("SchemaError", "data_check", "schema"),
    ("AdapterError", "claude", ""),
    ("MigrationError", "ledger", "migration"),
    ("TimeoutExpired", "runtime", "timeout"),
    ("TimeoutError", "runtime", "timeout"),
    ("MemoryError", "runtime", "memory"),
    ("ImportError", "runtime", "import"),
    ("OSError", "runtime", "os_error"),
)


def signal_from_exception(exc: BaseException) -> Signal:
    """The signal of an exception a controller caught (unknown types: a harness bug).

    An `EvaluationRefused` carries its reason; an `AdapterError` names its error class first
    (`"cli_missing: ..."`). A reason or head the table does not know raises `UnclassifiedFailure`."""
    names = [c.__name__ for c in type(exc).__mro__]
    for name, source, code in _EXCEPTIONS:
        if name in names:
            if source == "evaluation_refusal":
                code = str(getattr(exc, "reason", ""))
            elif source == "claude":
                code = str(exc).split(":", 1)[0]
            _rule(source, code)  # raises for an unknown reason or head
            return Signal(source, code)
    return Signal("runtime", "exception")


def job_signal(job: Any) -> Signal | None:
    """The signal of a W01 job (`control.ledger.Job`); None unless it ended without success.

    The failure class decides; without one, a `cancelled` or `lost` job is that (its state says
    so), and a `failed` job raises `UnclassifiedFailure` (no class is guessed)."""
    if job.state in ("succeeded", "planned", "reserved", "running"):
        return None
    if job.failure_class:
        return Signal("job", str(job.failure_class))
    if job.state in ("cancelled", "lost"):
        return Signal("job", str(job.state))
    raise UnclassifiedFailure(f"job {getattr(job, 'job_id', '?')} ended {job.state} without a failure class")


def hook_signal(output: Mapping[str, Any] | None) -> Signal | None:
    """The signal of an H02 hook decision (`hooks.handle(...)[1]`); None unless it refused."""
    out = output or {}
    spec = out.get("hookSpecificOutput") or {}
    if spec.get("permissionDecision") == "deny" or out.get("decision") == "block":
        return Signal("hook", "deny")
    return None


# ----------------------------------------------------------------------------------- development loop


def failure_signal(failure: Mapping[str, Any]) -> Signal:
    """The signal of one failure record of the development loop (`loops.checks.failure`)."""
    kind = str(failure.get("kind", ""))
    if kind == "claude":
        items = [str(i) for i in failure.get("items") or []]
        errors = [i.split(":", 1)[1] for i in items if i.startswith("claude:")]
        if not errors:
            raise UnclassifiedFailure("a claude failure record names no error class")
        return Signal("claude", errors[0])
    return Signal("dev_loop", f"failure:{kind}")


def loop_failures(view: Any) -> list[Classification]:
    """Every failure record of a loop (`loops.store.LoopView`), in order."""
    return [classify(failure_signal(f)) for f in view.failures]


def loop_outcome(view: Any) -> Classification | None:
    """Why a paused loop stopped (None while it works or when it is done/abandoned).

    A stop rule (same failure twice, max fixes) is classified as the failure it repeated."""
    if view.state not in ("waiting_human", "stopped") or not view.reason:
        return None
    reason = str(view.reason)
    if reason in STOP_RULES:
        return classify(failure_signal(view.failures[-1])) if view.failures else None
    detail = view.pause_detail or {}
    if reason == "claude_unavailable" and isinstance(detail.get("failure"), Mapping):
        return classify(failure_signal(detail["failure"]))
    return classify(Signal("dev_loop", f"pause:{reason}"))


# ----------------------------------------------------------------------------------- aggregation


class FailureSummary(FactoryModel):
    """Counts of classified failures.

    `model_performance` counts evaluator verdicts re-derived from current acceptance reports, one
    per report. `unverified` counts model outcomes that are not bound to a report that could be
    checked (dev-side gates, records without a report, reports checked without project paths).
    Harness failures, including verdicts on stale evidence, are counted under `by_subject.harness`
    and never in either."""

    schema_version: Literal["factory.failure-summary/v1"]
    total: int
    model_performance: dict[ModelOutcome, int]
    unverified: dict[ModelOutcome, int]
    by_subject: dict[Subject, dict[FailureKind, int]]
    unclassified: int
    inconsistent: int
    duplicates: int

    @property
    def model_regressions(self) -> int:
        return self.model_performance["regressed"]

    @property
    def harness_failures(self) -> int:
        return sum(self.by_subject["harness"].values())


def _rederive(rec: Classification, paths: Any) -> tuple[Classification | None, bool]:
    """(the class the evidence supports, whether it could be checked against the store)."""
    if rec.report is not None:
        if paths is None:  # nothing to check it against: an unverified claim
            return classify(Signal(rec.source, rec.code)), False
        return classify_report(paths, rec.report), True
    if rec.source == "evaluation_gate":
        evidence: Evidence = "stale" if rec.evidence == "stale" else "unverified"
        return classify(Signal(rec.source, rec.code, evidence=evidence, problems=tuple(rec.problems))), True
    return classify(Signal(rec.source, rec.code)), True


def summarize(records: Iterable[Classification], *, paths: Any = None) -> FailureSummary:
    """Aggregate classified failures; `paths` (`FactoryPaths`) is the project whose report store
    binds verdicts. A stored class is a claim: each record is re-derived (from its report, else from
    the table). A record that disagrees is counted as derived and as `inconsistent`; one the table
    cannot classify only as `unclassified`; a second record of the same report only as `duplicates`."""
    perf = dict.fromkeys(OUTCOMES, 0)
    unverified = dict.fromkeys(OUTCOMES, 0)
    by: dict[str, dict[str, int]] = {s: dict.fromkeys(KINDS, 0) for s in SUBJECTS}
    total = unclassified = inconsistent = duplicates = 0
    seen: set[str] = set()
    for rec in records:
        total += 1
        if rec.report is not None and paths is not None:
            if rec.report in seen:
                duplicates += 1
                continue
            seen.add(rec.report)
        try:
            derived, checked = _rederive(rec, paths)
        except UnclassifiedFailure:
            unclassified += 1
            continue
        if derived is None:  # the report passed: the record claimed a failure that is not there
            inconsistent += 1
            continue
        if checked and derived != rec:
            inconsistent += 1
        by[derived.subject][derived.kind] += 1
        if derived.model_outcome is not None:
            (perf if derived.evidence == "current" else unverified)[derived.model_outcome] += 1
    return FailureSummary.model_validate(
        {
            "schema_version": SUMMARY_SCHEMA,
            "total": total,
            "model_performance": perf,
            "unverified": unverified,
            "by_subject": by,
            "unclassified": unclassified,
            "inconsistent": inconsistent,
            "duplicates": duplicates,
        }
    )


# ----------------------------------------------------------------------------------- registry


@dataclass(frozen=True)
class RecordedFailure:
    """A failure that really happened, turned into a regression.

    `observed` is the signal it showed up as; `fixed_in` pairs a file with a string the fix left
    in it; `documented_in` pairs a document with a string identifying the fix's entry there."""

    id: str
    title: str
    observed: Signal
    reproduction: str
    cause: str
    fix: str
    fixed_in: tuple[tuple[str, str], ...]
    regressions: tuple[str, ...]
    documented_in: tuple[tuple[str, str], ...]

    def classification(self) -> Classification:
        return classify(self.observed)


ADR_0014 = "docs/dev/adr/0014-parallel-subagents.md"
ADR_0031 = "docs/dev/adr/0031-bounded-dev-loop.md"
INDEX_DOC = "docs/dev/adr/0032-harness-observability.md"

RECORDED: tuple[RecordedFailure, ...] = (
    RecordedFailure(
        id="H06-R2",
        title="the task planner did not pipeline a dependent that sorts before its dependency",
        observed=Signal("planner", "wrong_plan"),
        reproduction="plan() over U01 and G01/S01 (which depend on U01 and sort before it): G01 and "
        "S01 were left out of U01's batch",
        cause="one pass over the task ids in sorted order",
        fix="repeat the pass until no task is added to the batch",
        fixed_in=(("src/mlops_factory/harness/parallel.py", "while added and len(batch) < max_parallel:"),),
        regressions=(
            "tests/unit/test_parallel.py::test_plan_pipelines_a_dependent_that_sorts_before_its_dependency",
        ),
        documented_in=((ADR_0014, "H06-R2"),),
    ),
    RecordedFailure(
        id="W01-R1",
        title="two processes migrating a fresh ledger at once failed",
        observed=Signal("ledger", "race"),
        reproduction="8 processes open a new control.sqlite together; the slower ones re-applied "
        "0001 ('table jobs already exists'; 21 of 24 failed in 3 tries on the old code)",
        cause="migrate() read the applied versions before BEGIN IMMEDIATE",
        fix="re-check the applied version under the write lock and roll back if another process applied it",
        fixed_in=(("src/mlops_factory/control/db.py", "again = conn.execute("),),
        regressions=(
            "tests/integration/test_ledger.py::test_concurrent_migrations_of_a_fresh_ledger_succeed",
        ),
        documented_in=(("docs/dev/adr/0009-control-plane.md", "W01-R1"),),
    ),
    RecordedFailure(
        id="H01-R1",
        title="a process-group test failed in the parallel full run because of other workers' processes",
        observed=Signal("test", "interference"),
        reproduction="run test_claude_adapter together with test_executor/test_recovery under xdist: "
        "their deliberate `time.sleep(60)` children were counted as this test's leftovers",
        cause="the leftover check matched any new sleeping process, not the test's own",
        fix="tag the fake CLI's grandchild per test and count only tagged processes; wait at most 10 s",
        # the fix is in the test itself: the regression and the fix are the same test
        fixed_in=(("tests/integration/test_claude_adapter.py", 'marker = f"fake-claude-child {tag}"'),),
        regressions=("tests/integration/test_claude_adapter.py::test_timeout_kills_the_whole_process_group",),
        documented_in=((ADR_0014, "H01-R1"),),
    ),
    RecordedFailure(
        id="H02-R1",
        title="the hook refused a heredoc that only mentioned protected paths",
        observed=Signal("hook", "false_refusal"),
        reproduction="a Bash heredoc writing an ADR whose text contains `.factory/operator` and "
        "`--dangerously-skip-permissions` was denied in an interactive session",
        cause="substring screening of the whole command in interactive mode",
        fix="interactive mode refuses only the bypass launch of claude; string screening is loop mode only",
        fixed_in=(
            ("src/mlops_factory/agents/guard.py", "BASH_ALWAYS_DENY_LINE = re.compile("),
        ),  # moved by G07
        regressions=(
            "tests/unit/test_hooks.py::test_regression_heredoc_mentioning_protected_paths_is_not_blocked",
        ),
        documented_in=(("docs/dev/adr/0006-claude-adapter-and-hooks.md", "H02-R1"),),
    ),
    RecordedFailure(
        id="H06-R1",
        title="the subagent hook refused shell keywords as orchestrator actions",
        observed=Signal("hook", "false_refusal"),
        reproduction="`for f in a b; do echo $f; done` from a subagent was denied as `task done`",
        cause="orchestrator-only actions were matched on the whole command line",
        fix="split into simple commands and judge only those that start with the CLI or make",
        fixed_in=(("src/mlops_factory/harness/parallel.py", "for segment in re.split("),),
        regressions=(
            "tests/unit/test_parallel.py::test_regression_shell_keywords_are_not_orchestrator_actions",
        ),
        documented_in=((ADR_0014, "H06-R1"),),
    ),
    RecordedFailure(
        id="H01-R2",
        title="unrelated failing tests blocked a feature task's verify",
        observed=Signal("verify", "unrelated_failure"),
        reproduction="a task whose verify ran a whole directory failed because a test of another task "
        "failed there (parallel interference, a shared MLflow server, work in progress)",
        cause="feature-task verify ran the whole suite or whole shared files",
        fix="feature tasks run only their relevant tests (select_targets); the suite is a regression task",
        fixed_in=(("src/mlops_factory/harness/tasks.py", "def select_targets"),),
        regressions=(
            "tests/integration/test_task_selection.py::test_unrelated_failing_tests_do_not_block_a_feature_task",
        ),
        documented_in=(
            (
                "docs/dev/adr/0033-task-scoped-verification.md",
                "test_unrelated_failing_tests_do_not_block_a_feature_task",
            ),
        ),
    ),
    RecordedFailure(
        id="H04-R1",
        title="different failures of the loop fixture counted as the same failure",
        observed=Signal("test", "stale_bytecode"),
        reproduction="the fixture rewrites core.py with the same size within the same second; the "
        "acceptance test imported the previous attempt's .pyc, so max_fixes saw repeated signatures",
        cause="Python invalidates bytecode by mtime (seconds) and size",
        fix="the fixture's test module sets sys.dont_write_bytecode",
        fixed_in=(("src/mlops_factory/testing/kits/loops.py", "sys.dont_write_bytecode = True"),),
        regressions=("tests/integration/test_dev_loop.py::test_stop_rules[max_fixes]",),
        documented_in=((ADR_0031, "test_stop_rules[max_fixes]"),),
    ),
    RecordedFailure(
        id="H04-R2",
        title="a planted .pyc or extension module ran instead of the reviewed source and passed",
        observed=Signal("verify", "forged_pass"),
        reproduction="a wrong core.py next to a __pycache__/*.pyc compiled from the right code, with the "
        "wrong source's mtime and size in its header: verify passed and the loop completed",
        cause="the source snapshot excludes __pycache__ and nothing refused bytecode or path hooks",
        fix="the loop refuses new bytecode/extension/path-hook files; verify purges project bytecode first",
        fixed_in=(
            ("src/mlops_factory/loops/protected.py", "def forbidden_files"),
            ("src/mlops_factory/harness/tasks.py", "def purge_project_bytecode"),
        ),
        regressions=(
            "tests/integration/test_dev_loop.py::test_review2_bytecode_extension_and_path_hook_files_are_refused",
            "tests/integration/test_harness.py::test_planted_bytecode_does_not_replace_the_source",
        ),
        documented_in=(
            (ADR_0031, "test_review2_bytecode_extension_and_path_hook_files_are_refused"),
            ("docs/dev/adr/0008-m0-review-fixes.md", "test_planted_bytecode_does_not_replace_the_source"),
        ),
    ),
    RecordedFailure(
        id="H04-R3",
        title="a process started by Claude swapped the sources while verify ran",
        observed=Signal("verify", "process_overlap"),
        reproduction="the call leaves a detached daemon that rewrites core.py during verify and "
        "restores it afterwards; the evidence recorded the snapshot taken before the run",
        cause="nothing checked for processes of the call, nor the sources after the checks",
        fix="stop and report the call's stray processes; verify takes a second snapshot after its commands",
        fixed_in=(
            ("src/mlops_factory/loops/dev.py", "stray_processes"),
            ("src/mlops_factory/harness/claude_adapter.py", "stray_pids"),
        ),
        regressions=(
            "tests/integration/test_dev_loop.py::test_review3_processes_started_by_claude_never_overlap_the_checks",
            "tests/integration/test_harness.py::test_sources_changed_during_verification_fail_the_evidence",
        ),
        documented_in=(
            (ADR_0031, "test_review3_processes_started_by_claude_never_overlap_the_checks"),
            (
                "docs/dev/adr/0008-m0-review-fixes.md",
                "test_sources_changed_during_verification_fail_the_evidence",
            ),
        ),
    ),
    RecordedFailure(
        id="H01-R3",
        title="two verify runs in the same second overwrote each other's command logs",
        observed=Signal("verify", "evidence_overwritten"),
        reproduction="verify a failing task, fix it and verify again within the same second (the dev "
        "loop's fast second attempt in T03): the first evidence's log_ref showed the second run's output",
        cause="log file names had second resolution and were opened for writing, not created",
        fix="a per-run prefix (microseconds and a random token); logs are created exclusively",
        fixed_in=(("src/mlops_factory/harness/tasks.py", "log_prefix = f"),),
        regressions=(
            "tests/integration/test_harness.py::test_two_verify_runs_in_one_second_keep_their_own_logs",
        ),
        documented_in=(("docs/dev/adr/0008-m0-review-fixes.md", "H01-R3"),),
    ),
    RecordedFailure(
        id="G04-R1",
        title="an acceptance test asserted the absence of a directory of a project shared by the module",
        observed=Signal("test", "interference"),
        reproduction="run test_acceptance_cases.py with -n 8 inside the whole suite (T03): another test "
        "of the same worker had stored recommendation predictions in the shared world project first",
        cause="'nothing stored' was checked as 'the predictions directory does not exist'",
        fix="compare the stored files before and after the refused evaluations",
        fixed_in=(("tests/integration/test_acceptance_cases.py", "before = stored_files()"),),
        regressions=("tests/integration/test_acceptance_cases.py::test_list_outputs_are_checked_strictly",),
        documented_in=(("docs/dev/adr/0035-acceptance-for-all-cases.md", "G04-R1"),),
    ),
    RecordedFailure(
        id="C01-R1",
        title="registering the explanation report eagerly changed the modules every DVC stage loads",
        observed=Signal("runtime", "import"),
        reproduction="contracts/registry.py imported mlops_factory.explain.contracts at import time; the "
        "fraud train stage then loaded explain/ modules that are not its dependencies (U02 verify)",
        cause="the registry imported a document model from outside the contracts package eagerly",
        fix="LAZY_MODELS: the model is imported only when a document of that version is read or exported",
        fixed_in=(("src/mlops_factory/contracts/registry.py", "LAZY_MODELS"),),
        regressions=(
            "tests/integration/test_fraud.py::test_stage_deps_cover_every_imported_module_that_changes_values",
            "tests/integration/test_explain.py::test_report_is_attached_without_changing_the_candidate",
        ),
        documented_in=(("docs/dev/adr/0043-explanation-library.md", "C01-R1"),),
    ),
    RecordedFailure(
        id="H02-R2",
        title="psutil raised SystemError while scanning processes, so a dev loop stopped without checks",
        observed=Signal("dev_loop", "pause:harness_error"),
        reproduction="L03's verify (M4): one add-correct run of the factory loop ended waiting_human/"
        "harness_error after its Claude call; 480 parallel dev-loop runs reproduced it twice, once "
        "escaping run_loop from the guard. psutil 7.2.2 on macOS raises SystemError from "
        "Process.environ for a process whose KERN_PROCARGS2 read fails with errno 0",
        cause="the adapter's process scans caught only psutil.Error, and the dev loop's guard ran outside "
        "the step's try, so the error escaped run_loop",
        fix="the scans treat SystemError/OSError like AccessDenied; the guard runs inside the step's try; "
        "the package wraps psutil.Process.environ/cmdline so the SystemError is AccessDenied for every scan "
        "(it hit an S08 test's scan in the M4 full suite too)",
        fixed_in=(
            ("src/mlops_factory/agents/supervisor.py", "except (psutil.Error, OSError, SystemError):"),
            ("src/mlops_factory/loops/dev.py", "paused = self._guard(view)"),
            ("src/mlops_factory/_psutil_compat.py", "raise psutil.AccessDenied(self.pid"),
            ("src/mlops_factory/__init__.py", "_psutil_compat.install()"),
        ),
        regressions=(
            "tests/integration/test_claude_adapter.py::test_review_an_unreadable_process_never_breaks_the_scans",
            "tests/integration/test_dev_loop.py::test_review_a_failing_guard_scan_pauses_the_loop_as_a_harness_error",
            "tests/unit/test_psutil_compat.py::test_systemerror_from_an_unreadable_process_is_access_denied",
        ),
        documented_in=(("docs/dev/adr/0006-claude-adapter-and-hooks.md", "H02-R2"),),
    ),
)


# ----------------------------------------------------------------------------------- static checks


_SKIPPING_MARKS = frozenset({"skip", "skipif", "xfail", *EXPLICIT_ONLY_MARKERS})
_SKIPPING_CALLS = frozenset({"pytest.skip", "pytest.xfail", "pytest.importorskip"})
_Fn = ast.FunctionDef | ast.AsyncFunctionDef


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Call):
        return _dotted(node.func)
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    if isinstance(node, ast.Name):
        return node.id
    return ""


def _aliases(tree: ast.Module) -> dict[str, str]:
    """Module-level names that stand for pytest objects: `import pytest as pt`, `from pytest import
    mark`, `skip = pytest.mark.skip` (resolved in order)."""
    out: dict[str, str] = {"pytest": "pytest"}
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for a in stmt.names:
                if a.name == "pytest":
                    out[a.asname or "pytest"] = "pytest"
        elif isinstance(stmt, ast.ImportFrom) and stmt.module == "pytest":
            for a in stmt.names:
                out[a.asname or a.name] = f"pytest.{a.name}"
        elif isinstance(stmt, ast.Assign | ast.AnnAssign) and stmt.value is not None:
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            resolved = _resolve(stmt.value, out)
            if resolved.startswith("pytest."):
                for t in targets:
                    if isinstance(t, ast.Name):
                        out[t.id] = resolved
    return out


def _resolve(node: ast.AST, aliases: Mapping[str, str]) -> str:
    name = _dotted(node)
    head, dot, rest = name.partition(".")
    if head in aliases:
        return aliases[head] + (dot + rest if rest else "")
    return name


def _marks(exprs: Iterable[ast.AST], aliases: Mapping[str, str]) -> list[str]:
    out: list[str] = []
    for e in exprs:
        if isinstance(e, ast.List | ast.Tuple):
            out += _marks(e.elts, aliases)
            continue
        name = _resolve(e, aliases)
        if name.startswith("pytest.mark."):
            out.append(name.removeprefix("pytest.mark.").split(".", 1)[0])
    return out


def _pytestmark(body: Iterable[ast.stmt], aliases: Mapping[str, str]) -> list[str]:
    """Marks set through `pytestmark` in a module or class body (assigned, annotated or augmented)."""
    out: list[str] = []
    for stmt in body:
        if isinstance(stmt, ast.Assign):
            targets: list[ast.expr] = list(stmt.targets)
        elif isinstance(stmt, ast.AnnAssign | ast.AugAssign):
            targets = [stmt.target]
        else:
            continue
        named = any(isinstance(t, ast.Name) and t.id == "pytestmark" for t in targets)
        if named and stmt.value is not None:
            out += _marks([stmt.value], aliases)
    return out


def _skip_calls(nodes: Iterable[ast.AST], aliases: Mapping[str, str]) -> list[str]:
    return sorted(
        {
            name
            for top in nodes
            for n in ast.walk(top)
            if isinstance(n, ast.Call) and (name := _resolve(n.func, aliases)) in _SKIPPING_CALLS
        }
    )


def _module_level(tree: ast.Module) -> list[ast.stmt]:
    """Module statements that run at import (definitions excluded, their decorators included)."""
    out: list[ast.stmt] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            out += [ast.Expr(value=d) for d in stmt.decorator_list]
        else:
            out.append(stmt)
    return out


def _param_id(node: ast.AST, aliases: Mapping[str, str]) -> tuple[str, list[str]] | None:
    """pytest's id for one literal argvalue and the marks of a `pytest.param` (None: not decidable)."""
    if isinstance(node, ast.Constant):
        v = node.value
        return (str(v), []) if v is None or isinstance(v, str | int | float | bool) else None
    if isinstance(node, ast.Tuple | ast.List):
        parts = [_param_id(e, aliases) for e in node.elts]
        if any(p is None for p in parts):
            return None
        return "-".join(p[0] for p in parts if p is not None), []
    if isinstance(node, ast.Call) and _resolve(node.func, aliases) == "pytest.param":
        marks = [m for kw in node.keywords if kw.arg == "marks" for m in _marks([kw.value], aliases)]
        for kw in node.keywords:
            if kw.arg == "id":
                if isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                    return kw.value.value, marks
                return None
        inner = _param_id(ast.Tuple(elts=list(node.args)), aliases) if node.args else None
        return (inner[0], marks) if inner else None
    return None


def _parametrize(fn: _Fn, aliases: Mapping[str, str]) -> list[tuple[str, list[str]]] | None:
    """(id, marks) of every literal parameter set of a test (stacked decorators combine bottom-up),
    None if any id is not literal, [] if the test is not parametrized."""
    sets: list[list[tuple[str, list[str]]]] = []
    for d in reversed(fn.decorator_list):  # the decorator nearest the function applies first
        if not (isinstance(d, ast.Call) and _resolve(d.func, aliases) == "pytest.mark.parametrize"):
            continue
        if len(d.args) < 2 or not isinstance(d.args[1], ast.List | ast.Tuple):
            return None
        values = [_param_id(e, aliases) for e in d.args[1].elts]
        if any(v is None for v in values):
            return None
        vals = [v for v in values if v is not None]
        ids_kw = next((kw.value for kw in d.keywords if kw.arg == "ids"), None)
        if ids_kw is not None:
            if not (
                isinstance(ids_kw, ast.List | ast.Tuple)
                and len(ids_kw.elts) == len(vals)
                and all(isinstance(e, ast.Constant) for e in ids_kw.elts)
            ):
                return None
            vals = [(str(e.value), v[1]) for e, v in zip(ids_kw.elts, vals, strict=True)]  # type: ignore[attr-defined]  # ty: ignore[missing-attribute]
        sets.append(vals)
    if not sets:
        return []
    return [
        ("-".join(i for i, _ in combo), [m for _, ms in combo for m in ms])
        for combo in itertools.product(*sets)
    ]


def node_problems(root: Path, node: str) -> list[str]:
    """Static reasons why `node` would not run as a normal offline test (empty: none found).

    The function (or Class::method) must exist exactly once in its scope; neither the module, the
    class, the function nor the selected parameters may carry a skip/skipif/xfail/network/real_claude
    mark (marks through aliases, `pytestmark` assigned, annotated or augmented, `pytest.param(...,
    marks=...)`); neither the module nor the function may call `pytest.skip`/`xfail`/`importorskip`;
    a `[param]` must be one of its literal parametrize ids. This is an early, cheap check:
    `run_problems` runs the node ids and is the one that decides."""
    path, sep, rest = node.partition("::")
    if not sep or not rest or not path.startswith("tests/") or not path.endswith(".py"):
        return [f"{node}: not a node id of a test file under tests/"]
    file = root / path
    if not file.is_file():
        return [f"{node}: {path} does not exist"]
    name, _, param = rest.partition("[")
    if param and not param.endswith("]"):
        return [f"{node}: malformed parameter id"]
    param = param[:-1] if param else ""
    try:
        tree = ast.parse(file.read_text(encoding="utf-8"), filename=path)
    except SyntaxError as exc:
        return [f"{node}: {path} does not parse ({exc.msg})"]
    aliases = _aliases(tree)
    problems: list[str] = []
    skips = _skip_calls(_module_level(tree), aliases)
    if skips:
        problems.append(f"{node}: the module calls {skips} when it is imported")
    scope: list[ast.stmt] = tree.body
    marks = _pytestmark(tree.body, aliases)
    fn: _Fn | None = None
    parts = name.split("::")
    for i, part in enumerate(parts):
        last = i == len(parts) - 1
        kinds = (ast.FunctionDef, ast.AsyncFunctionDef) if last else (ast.ClassDef,)
        same = [s for s in scope if getattr(s, "name", None) == part]
        found = [s for s in same if isinstance(s, kinds)]
        if not found:
            return [f"{node}: {path} has no {'test' if last else 'class'} {part}"]
        if len(same) > 1:
            problems.append(f"{node}: {part} is defined {len(same)} times; only the last one runs")
        target = found[-1]
        marks += _marks(target.decorator_list, aliases)
        if isinstance(target, ast.ClassDef):
            marks += _pytestmark(target.body, aliases)
            scope = target.body
        else:
            fn = target
    assert fn is not None
    if not fn.name.startswith("test"):
        problems.append(f"{node}: {fn.name} is not a test function")
    calls = _skip_calls(fn.body, aliases)
    if calls:
        problems.append(f"{node}: the test calls {calls}; a regression must run")
    params = _parametrize(fn, aliases)
    if param or params:
        if params is None:
            problems.append(f"{node}: parameter ids are not literal; they cannot be verified statically")
        else:
            chosen = [p for p in params if p[0] == param] if param else params
            if param and not chosen:
                problems.append(
                    f"{node}: [{param}] is not a parameter id of {fn.name} ({[p[0] for p in params][:8]})"
                )
            marks += [m for _, ms in chosen for m in ms]
    skipping = sorted({m for m in marks if m in _SKIPPING_MARKS})
    if skipping:
        problems.append(f"{node}: marked {skipping}; a regression must run in the offline suite")
    return problems


def has_token(text: str, token: str) -> bool:
    """`token` occurs in `text` as a whole token (`H01-R1` does not match `H01-R10`)."""
    if not token:
        return False
    word = "A-Za-z0-9_"  # ASCII: Japanese text right next to an id still delimits it
    before = rf"(?<![{word}\-])" if re.match(rf"[{word}\-]", token[0]) else ""
    after = rf"(?![{word}\-]*[{word}])" if re.match(rf"[{word}\-]", token[-1]) else ""
    return re.search(before + re.escape(token) + after, text) is not None


def _function_source(root: Path, node: str) -> str:
    path, _, rest = node.partition("::")
    name = rest.split("[", 1)[0].split("::")[-1]
    text = (root / path).read_text(encoding="utf-8")
    found = [
        n
        for n in ast.walk(ast.parse(text))
        if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef) and n.name == name
    ]
    return (ast.get_source_segment(text, found[-1]) or "") if found else ""


def registry_problems(
    root: Path, recorded: Sequence[RecordedFailure] = RECORDED, *, index: str | None = INDEX_DOC
) -> list[str]:
    """Static checks of the registry (empty: every entry holds). Markers, anchors and links are
    matched as whole tokens.

    - ids are `<TASK>-R<n>` and unique; the observed signal is classified by the table;
    - minimal reproduction, cause and fix are stated; every fix file exists and contains its marker
      (the marker only *locates* the fix; running the regression is what checks it: `run_problems`);
    - every regression node id exists and is not skipped statically (`node_problems`);
    - every document exists and contains its anchor; each regression is linked to the failure
      (a document names the test function, or the test's source names the failure id);
    - the index document (ADR-0032) lists every id and every regression node id."""
    problems: list[str] = []
    seen: set[str] = set()
    index_text = None
    if index is not None:
        ip = root / index
        index_text = ip.read_text(encoding="utf-8") if ip.is_file() else None
        if index_text is None:
            problems.append(f"index {index} does not exist")
    for rec in recorded:
        p = f"{rec.id}:"
        if not FAILURE_ID.match(rec.id):
            problems.append(f"{p} the id is not <TASK>-R<n>")
        if rec.id in seen:
            problems.append(f"{p} duplicate id")
        seen.add(rec.id)
        try:
            rec.classification()
        except UnclassifiedFailure as exc:
            problems.append(f"{p} {exc}")
        for what in ("title", "reproduction", "cause", "fix"):
            if not str(getattr(rec, what)).strip():
                problems.append(f"{p} no {what}")
        if not rec.fixed_in:
            problems.append(f"{p} no file holds the fix")
        for rel, marker in rec.fixed_in:
            f = root / rel
            if not f.is_file():
                problems.append(f"{p} fix file {rel} does not exist")
            elif not has_token(f.read_text(encoding="utf-8"), marker):
                problems.append(f"{p} fix file {rel} does not contain {marker!r}")
        if not rec.regressions:
            problems.append(f"{p} no regression test")
        docs: list[str] = []
        if not rec.documented_in:
            problems.append(f"{p} the fix is not documented")
        for rel, anchor in rec.documented_in:
            d = root / rel
            if not d.is_file():
                problems.append(f"{p} document {rel} does not exist")
                continue
            text = d.read_text(encoding="utf-8")
            docs.append(text)
            if not has_token(text, anchor):
                problems.append(f"{p} document {rel} does not contain {anchor!r}")
        for node in rec.regressions:
            found = node_problems(root, node)
            problems += [f"{p} {x}" for x in found]
            if found:
                continue
            fname = node.partition("::")[2].split("[", 1)[0].split("::")[-1]
            if not any(has_token(t, fname) for t in docs) and not has_token(
                _function_source(root, node), rec.id
            ):
                problems.append(
                    f"{p} {node} is not linked: no document names it and it does not name {rec.id}"
                )
            if index_text is not None and not has_token(index_text, node):
                problems.append(f"{p} {index} does not list {node}")
        if index_text is not None and not has_token(index_text, rec.id):
            problems.append(f"{p} {index} does not list the failure")
    return problems


# ----------------------------------------------------------------------------------- running them


class _Outcomes:
    """A pytest plugin (controller side, works with xdist): the collected node ids and
    {nodeid: outcome}. Only a test whose setup, call and teardown all passed is `passed`; xfail is
    `xfailed`, an unexpected pass of an xfail is `xpassed`."""

    def __init__(self) -> None:
        self.collected: list[str] = []
        self.results: dict[str, str] = {}

    def pytest_collection_finish(self, session: Any) -> None:
        self.collected = [item.nodeid for item in session.items]

    def pytest_runtest_logreport(self, report: Any) -> None:
        prev = self.results.get(report.nodeid)
        if report.failed:
            self.results[report.nodeid] = "failed" if report.when == "call" else "error"
        elif report.skipped:
            if prev not in ("failed", "error"):
                self.results[report.nodeid] = "xfailed" if hasattr(report, "wasxfail") else "skipped"
        elif report.when == "call" and prev is None:
            self.results[report.nodeid] = "xpassed" if hasattr(report, "wasxfail") else "passed"


def _pytest_child() -> None:
    """Entry of a regression-run subprocess: argv = [OUT.json, pytest args...]."""
    import pytest

    out, args = Path(sys.argv[1]), sys.argv[2:]
    plugin = _Outcomes()
    code = int(pytest.main(args, plugins=[plugin]))
    out.write_text(json.dumps({"exitstatus": code, "collected": plugin.collected, "tests": plugin.results}))
    sys.exit(code)


def _pytest(root: Path, args: Sequence[str], timeout: float) -> dict[str, Any] | str:
    """Run pytest in a subprocess in `root` with the outcome plugin; the outcomes, or why there are none."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")} | {"FACTORY_NO_NETWORK": "1"}
    with tempfile.TemporaryDirectory(prefix="h05-run-") as d:
        out = Path(d) / "outcomes.json"
        argv = [
            sys.executable,
            "-c",
            "from mlops_factory.harness.failures import _pytest_child; _pytest_child()",
            str(out),
            "-q",
            "-p",
            "no:cacheprovider",
            "-m",
            OFFLINE_MARKER_EXPR,
            *args,
        ]
        try:
            proc = subprocess.run(argv, cwd=root, env=env, capture_output=True, text=True, timeout=timeout)
        except subprocess.TimeoutExpired:
            return f"pytest did not finish in {timeout:.0f} s"
        if not out.is_file():
            return f"pytest wrote no outcomes (exit {proc.returncode})"
        data: dict[str, Any] = json.loads(out.read_text())
        return data


def run_problems(
    root: Path,
    recorded: Sequence[RecordedFailure] = RECORDED,
    *,
    workers: int = 4,
    timeout: float = 900,
) -> list[str]:
    """Run every regression node id (offline, in pytest subprocesses in `root`) and require each to
    pass: a node that is not collected, skipped, xfailed, xpassed, failed or errored is a problem.
    A node without `[param]` selects all its parameter sets; each of them must pass.

    The test files are collected first, so a node that does not exist (or a skipped module) is
    reported as not collected instead of aborting the whole run; then the collected nodes run."""
    nodes = sorted({n for rec in recorded for n in rec.regressions})
    files = sorted({n.split("::", 1)[0] for n in nodes if (root / n.split("::", 1)[0]).is_file()})
    if not nodes:
        return []
    problems: list[str] = []
    collected: list[str] = []
    if files:
        found = _pytest(root, ["--collect-only", *files], timeout)
        if isinstance(found, str):
            return [f"collection: {found}"]
        collected = list(found["collected"])
    chosen: dict[str, list[str]] = {
        n: [c for c in collected if c == n or c.startswith(n + "[")] for n in nodes
    }
    problems += [
        f"{n}: not collected (no such test, deselected or a skipped module)"
        for n, c in chosen.items()
        if not c
    ]
    ids = sorted({c for cs in chosen.values() for c in cs})
    if not ids:
        return problems
    ran = _pytest(root, [*(["-n", str(workers)] if workers > 0 and len(ids) > 1 else []), *ids], timeout)
    if isinstance(ran, str):
        return [*problems, f"run: {ran}"]
    results: dict[str, str] = ran["tests"]
    for c in ids:
        outcome = results.get(c, "did not run")
        if outcome != "passed":
            problems.append(f"{c}: {outcome}")
    if ran["exitstatus"] != 0 and not problems:
        problems.append(f"the regression run exited {ran['exitstatus']}")
    return problems


# ----------------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mlops_factory.harness.failures")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check", help="check the registry, then run every regression (all must pass)")
    sub.add_parser("list", help="list recorded failures with their class and regressions")
    args = ap.parse_args(argv)
    from mlops_factory.paths import find_project_root

    root = find_project_root()
    if args.cmd == "check":
        problems = registry_problems(root)
        problems += run_problems(root) if not problems else []
        for line in problems:
            print(line)
        print(f"{len(RECORDED)} recorded failures, {len(problems)} problem(s)")
        return 1 if problems else 0
    for rec in RECORDED:
        c = rec.classification()
        print(f"{rec.id} {c.kind} ({c.subject}, {c.rule}): {rec.title}")
        for node in rec.regressions:
            print(f"    {node}")
    return 0


assert set(KINDS) <= set(get_args(FailureClass)), "the kinds are FailureClass values"

if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
