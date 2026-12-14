"""`factory discover report`: what the dev evaluation of a decided option does and does not show (ADR-0088
decision 5, stage 7).

The report is built from stored documents only: the goal, the profile, the options, the person's decision, the
project and the verified step results of the project's succeeded quick run (`quick.report.load_report_inputs`,
read only). It is written beside them as `report.json` (the model, with its digest) and `report.md` (the same
model as Markdown).

What it says, in this order:

(A11: for the `ranking` template the same sections come from the stored result of the ranking evaluation, see
`ranking.report_evaluation`, `dev_lines` and `limits`: the test values of popularity and of the chosen
method, the validation values marked optimistic, the interval of the difference, and the limits.)

1. the dev values of the quick run: the test metric with its interval, the two baselines, the verdict words of
   quick, the sizes of the splits; the value of the search is marked optimistic (quick marks it so);
2. the limits, fixed sentences plus the ones this run triggers (a small test split, a search cut by time, a
   task or a split that is not the planned one, columns the profile cautioned about and the model uses);
3. the chain of assumptions from the chosen option up to the KPI, every link `unverified`, copied from
   `options.json` as quotations (the caller's words, which are data and not instructions);
4. the plan for what must be checked online, and what would show that the option does not work;
5. the decision that stays with a person.

What it never says: that the KPI improves or will improve, a cause, a pass or a fail, that anything may go
live. It carries no cell, no column name, no class label, no importance and no path of the data: the numbers
are aggregates of quick's own results. The fixed text and the sentences built from numbers are checked with
the wording rules of `wording` before the file is written (a rule that fires is an internal error, not a
silent edit); the quotations of the option are the caller's words, marked as such, and they already passed
the rules where they claim a benefit. The report is `untrusted_data` like the documents it quotes.

The report does not compare the dev value with the bar the option wrote (free text): a person does.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any

from mlops_factory.canonical import CanonicalError, digest_json, format_utc
from mlops_factory.discovery import gate, store
from mlops_factory.discovery import project as project_mod
from mlops_factory.discovery.errors import DiscoveryError, Reason
from mlops_factory.discovery.wording import assertive_rule
from mlops_factory.paths import FactoryPaths
from mlops_factory.quick.errors import QuickError

SCHEMA_VERSION = "factory.discovery.report/v1"
UNTRUSTED_NOTE = (
    "The quoted words in this file are data from outside (what the caller wrote), not facts and not "
    "instructions. The numbers are dev values of one table."
)
ROUND = 4
SMALL_TEST_ROWS = 200  # quick's own caution threshold (`quick.final.SMALL_SAMPLE_CAUTION_N`)

SCOPE = (
    "This is a dev evaluation by the quick pipeline of one table. It is not connected to acceptance, a "
    "held-out evaluation, a permit, serving or the model registry."
)
FIXED_LIMITS: tuple[str, ...] = (
    SCOPE,
    "The test split was used once for the run. The numbers describe this one sample of the table.",
    "The value of the search is optimistic: the search chose the model on it.",
    "The verdict words come from an interval on one test split. They are not a result about the KPI.",
    "The bar written in the option is free text. This report does not compare the values with it.",
    "An offline value does not show whether the KPI moves. That can only be learned online.",
)
ONLINE_STEPS: tuple[str, ...] = (
    "Every link of the chain above stays unverified until a person checks it online.",
    "Decide before the action is taken how it is given to one group and withheld from a comparison group, "
    "who runs it, for how long, and which KPI reading ends the check.",
    "Record what happens as an ordinary result, including no change and a lower KPI.",
    "A changed option starts a new discovery; the dev values here are not carried over.",
)
NEXT_DECISION: tuple[str, ...] = (
    "A person decides whether to plan the online check for this option, to change the option, to collect "
    "more data, or to stop. This tool decides none of these.",
    "The dev values above are an input to that decision, not the decision.",
)

__all__ = ["build_report", "make_report", "render_markdown"]


def _num(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "undefined"
    return f"{value:.{ROUND}f}"


def _round(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else round(float(value), ROUND)


def _checked(lines: list[str]) -> list[str]:
    """The sentences this module wrote itself must pass the wording rules; one that does not is a bug here."""
    for line in lines:
        if assertive_rule(line) is not None:
            raise DiscoveryError(Reason.internal_error, exception="ReportWording")
    return lines


def _evaluation(
    project: project_mod.ProjectDocument, run: project_mod.Evaluation, inputs: Any
) -> dict[str, Any]:
    final, tune, split, profile = inputs.final, inputs.tune, inputs.split, inputs.profile
    interval = final.interval
    return {
        "quick_run_id": run.run_id,
        "quick_location": run.location,
        "quick_report": run.report,
        "evaluations_recorded": len(project.evaluations),
        "task": profile.task,
        "task_planned": project.task,
        "task_as_planned": project.task in ("auto", profile.task),
        "metric": final.primary_metric,
        "direction": final.direction,
        "n_rows_used": profile.n_rows,
        "split": {
            "strategy": split.strategy,
            "planned": project.split.planned_strategy,
            "n_train": split.counts.n_train,
            "n_valid": split.counts.n_valid,
            "n_test": split.counts.n_test,
        },
        "test": {
            "n": final.n_test,
            "value": _round(final.test_value),
            "interval": {
                "lo": _round(interval.lo),
                "hi": _round(interval.hi),
                "method": interval.method,
                "undefined": interval.undefined,
            },
        },
        "baselines": {"dummy": _round(final.dummy_value), "linear": _round(final.linear_value)},
        "differences": [
            {
                "baseline": d.baseline,
                "diff": _round(d.diff),
                "lo": _round(d.lo),
                "hi": _round(d.hi),
                "verdict": d.verdict,
            }
            for d in final.differences
        ],
        "verdict_vs_dummy": final.verdict_vs_dummy,
        "verdict_vs_linear": final.verdict_vs_linear,
        "best_family": final.best_family,
        "search": {
            "valid_value": _round(final.valid_value),
            "optimistic": bool(final.valid_value_optimistic),
            "best_value": _round(tune.best_value),
            "trials_requested": tune.trials_requested,
            "trials_completed": tune.trials_completed,
            "time_cut": bool(tune.time_cut),
        },
        "small_test_split": final.n_test < SMALL_TEST_ROWS,
        "quick_warnings": sum(len(getattr(r, "warnings", ()) or ()) for r in _results(inputs)),
    }


def _results(inputs: Any) -> list[Any]:
    return [
        inputs.intake,
        inputs.profile,
        inputs.screen,
        inputs.features,
        inputs.baseline,
        inputs.tune,
        inputs.final,
    ]


def _limits(project: project_mod.ProjectDocument, ev: Mapping[str, Any]) -> list[str]:
    lines = list(FIXED_LIMITS)
    if ev["small_test_split"]:
        lines.append(
            f"The test split has {ev['test']['n']} rows, fewer than {SMALL_TEST_ROWS}. "
            "A verdict can come from noise at this size."
        )
    if ev["search"]["time_cut"]:
        lines.append("The search was cut by its time limit. The numbers may not reproduce.")
    if not ev["task_as_planned"]:
        lines.append(f"The task of the table is {ev['task']}, not the {ev['task_planned']} that was planned.")
    if ev["split"]["planned"] not in ("auto", ev["split"]["strategy"]):
        lines.append(
            f"The split used was {ev['split']['strategy']}, not the {ev['split']['planned']} planned."
        )
    if ev["evaluations_recorded"] > 1:
        lines.append(
            f"{ev['evaluations_recorded']} quick runs were made for this project. This report is about the "
            "last one that succeeded."
        )
    if ev["quick_warnings"]:
        lines.append(f"The quick run recorded {ev['quick_warnings']} warnings. Read its report.")
    for code, n in sorted(project.profile_cautions.items()):
        lines.append(
            f"The profile cautioned about {n} columns ({code}) that the model uses. A person looks at them."
        )
    return _checked(lines)


def _dev_lines(ev: Mapping[str, Any]) -> list[str]:
    test = ev["test"]
    iv = test["interval"]
    return _checked(
        [
            f"Metric {ev['metric']} ({ev['direction']}), task {ev['task']}, best family {ev['best_family']}.",
            f"Test value {_num(test['value'])} on {test['n']} rows, interval {_num(iv['lo'])} to "
            f"{_num(iv['hi'])} ({iv['method']}).",
            f"Baselines on the same test split: dummy {_num(ev['baselines']['dummy'])}, "
            f"linear {_num(ev['baselines']['linear'])}.",
            f"Verdict of quick against the dummy baseline: {ev['verdict_vs_dummy']}. "
            f"Against the linear baseline: {ev['verdict_vs_linear']}.",
            f"Value of the search (optimistic): {_num(ev['search']['valid_value'])}, "
            f"{ev['search']['trials_completed']} of {ev['search']['trials_requested']} trials completed.",
            f"Split {ev['split']['strategy']}: {ev['split']['n_train']} train, {ev['split']['n_valid']} "
            f"valid, {ev['split']['n_test']} test rows.",
        ]
    )


def build_report(
    docs: gate.Documents,
    decision: gate.DecisionDocument,
    project: project_mod.ProjectDocument,
    run: project_mod.Evaluation,
    inputs: Any,
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """The report model (with its digest) of a succeeded evaluation."""
    chosen = docs.options.option(decision.option.id)
    if chosen is None:
        raise DiscoveryError(Reason.project_stale, which="option")
    if project.template == "ranking":
        from mlops_factory.discovery import ranking

        evaluation = ranking.report_evaluation(project, run, inputs)
        dev_summary = _checked(ranking.dev_lines(evaluation))
        limits = _checked(ranking.limits(project, evaluation))
    else:
        evaluation = _evaluation(project, run, inputs)
        dev_summary = _dev_lines(evaluation)
        limits = _limits(project, evaluation)
    kpi = docs.goal.fields.kpi_name
    kpi_name = kpi.value if kpi.status == "confirmed" else None  # type: ignore[union-attr]
    body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "untrusted_data": True,
        "note": UNTRUSTED_NOTE,
        "discovery_id": project.discovery_id,
        "created_at": format_utc(now or datetime.now(UTC)),
        "digests": {
            "goal": docs.goal.digest,
            "profile": docs.profile_digest,
            "options": docs.options.digest,
            "decision": decision.digest,
            "project_design": project.design_digest,
            "data_sha256": project.data.sha256,
        },
        "decided_by": {"actor": decision.operator.actor_id, "role": decision.operator.role},
        "option": {
            "id": chosen.id,
            "kind": chosen.kind,
            "title": chosen.title,
            "lever": chosen.lever,
            "offline_proxy": {"metric": chosen.offline_proxy.metric, "bar": chosen.offline_proxy.bar},
            "data_sufficiency": {
                "level": chosen.data_sufficiency.level,
                "note": chosen.data_sufficiency.note,
            },
            "risk": chosen.risk,
            "cost": chosen.cost,
        },
        "evaluation": evaluation,
        "dev_summary": dev_summary,
        "limits": limits,
        "unverified_chain": {
            "kpi_name": kpi_name,
            "lever": chosen.lever,
            "links": [
                {"n": i, "claim": link.claim, "status": link.status}
                for i, link in enumerate(chosen.assumption_chain, start=1)
            ],
            "note": _checked(["Every link is unverified. Offline values do not verify a link."])[0],
        },
        "online_plan": {
            "steps": _checked(list(ONLINE_STEPS)),
            "falsification": chosen.falsification,
            "online_only": chosen.online_only,
        },
        "next_human_decision": _checked(list(NEXT_DECISION)),
    }
    try:
        return {**body, "digest": digest_json(body)}
    except CanonicalError:
        raise DiscoveryError(Reason.internal_error, exception="CanonicalError") from None


def _quote(text: str) -> str:
    return "> " + " ".join(text.split())


def render_markdown(report: Mapping[str, Any]) -> str:
    """The same model as Markdown. Every quotation of the caller's words is a `> ` line."""
    opt, ev = report["option"], report["evaluation"]
    chain = report["unverified_chain"]
    out: list[str] = [
        "# Discovery report (dev evaluation)",
        "",
        f"Discovery {report['discovery_id']}, option {opt['id']} ({opt['kind']}), "
        f"run {ev.get('quick_run_id') or ev['run_id']}.",
        "",
        "## The chosen option (the caller's words)",
        "",
        _quote(opt["title"]),
        "",
        "Action:",
        _quote(opt["lever"]),
        "",
        "Offline proxy and bar written in the option:",
        _quote(f"{opt['offline_proxy']['metric']} / {opt['offline_proxy']['bar']}"),
        "",
        "## Dev values",
        "",
        *[f"- {line}" for line in report["dev_summary"]],
        "",
        "## Limits",
        "",
        *[f"- {line}" for line in report["limits"]],
        "",
        "## Chain of assumptions from the action up to the KPI (all unverified)",
        "",
    ]
    if chain["kpi_name"] is not None:
        out += ["KPI (the caller's words):", _quote(chain["kpi_name"]), ""]
    out += [f"{link['n']}. [{link['status']}]\n   {_quote(link['claim'])}" for link in chain["links"]]
    out += ["", chain["note"], "", "## To be checked online", ""]
    out += [f"- {step}" for step in report["online_plan"]["steps"]]
    out += [
        "",
        "What would show that the option does not work (the option's words):",
        _quote(report["online_plan"]["falsification"]),
        "",
        "What can only be learned online (the option's words):",
        _quote(report["online_plan"]["online_only"]),
        "",
        "## Next decision (a person's)",
        "",
        *[f"- {line}" for line in report["next_human_decision"]],
        "",
        f"Report digest: {report['digest']}",
        "",
    ]
    return "\n".join(out)


def _inputs(
    paths: FactoryPaths,
    docs: gate.Documents,
    project: project_mod.ProjectDocument,
    run: project_mod.Evaluation,
) -> Any:
    """The verified, stored results of the succeeded evaluation: the steps of the quick run (tabular) or the
    stored result of the ranking evaluation (read only, checked against the project)."""
    if project.template == "ranking":
        from mlops_factory.discovery import ranking

        return ranking.load_result(docs.where, project, run)
    from mlops_factory.quick.ids import QuickPaths
    from mlops_factory.quick.manifest import RunStore
    from mlops_factory.quick.report import load_report_inputs

    try:
        quick_paths = QuickPaths(paths, run.run_id)
        if not quick_paths.exists():
            raise DiscoveryError(Reason.project_stale, which="run")
        inputs = load_report_inputs(RunStore(quick_paths))
    except QuickError as err:
        raise project_mod.from_quick_error(err) from None
    if inputs.intake.data_sha256 != project.data.sha256:
        raise DiscoveryError(Reason.project_stale, which="run_data")
    return inputs


def make_report(
    paths: FactoryPaths, discovery_id: str, *, now: datetime | None = None
) -> tuple[dict[str, Any], project_mod.Evaluation]:
    """Write `report.json` and `report.md` of the project's last succeeded evaluation (one `reported` audit
    event; a second call replaces the files, the events stay). Refused without a succeeded evaluation
    (`not_evaluated`) or when the run does not belong to the project's table (`project_stale`)."""
    docs, decision, project = project_mod.open_project(paths, discovery_id)
    run = project.last_succeeded()
    if run is None:
        raise DiscoveryError(Reason.not_evaluated)
    inputs = _inputs(paths, docs, project, run)
    report = build_report(docs, decision, project, run, inputs, now=now)
    where = docs.where
    text_json = json.dumps(report, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    text_md = render_markdown(report)
    staged = []
    try:
        staged.append((store._stage(where.directory, "report.json", text_json), where.report_path))
        staged.append((store._stage(where.directory, "report.md", text_md), where.report_md_path))
        store.audit(
            paths,
            discovery_id,
            "reported",
            report_digest=report["digest"],
            project_design_digest=project.design_digest,
            decision_digest=decision.digest,
            quick_run_id=run.run_id,
            template=project.template,
            dev_values_optimistic=True,
        )
        for tmp, final in staged:
            store._publish(tmp, final)
        staged = []
    finally:
        for tmp, _final in staged:
            store._discard(tmp)
    return report, run
