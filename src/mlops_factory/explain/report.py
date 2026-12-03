"""Global explanation reports and local explanations of frozen candidates (E01).

    build_report(paths, candidate, *, profile="lite", seed=0)      -> ExplanationReport (not stored)
    explain_candidate(paths, candidate, *, profile, seed)         -> (report, Attachment)  build + attach
    explain_local(paths, candidate, records, *, seed, budget)     -> [LocalExplanation]   (not stored)
    explain_requests(predictor, units, records, *, score, ...)     -> [LocalExplanation]   (already loaded)

The candidate is loaded only through `serving.loader.load_predictor` (R02 verification of the bundle,
loader from `interfaces.predictor.LOADERS`, signature check). The dev rows, units and labels come from
the case spec (`explain.registry`), i.e. trusted-side code reading the candidate's split.

A report is a pure function of (candidate, split, contracts, explainer source, profile, seed): no
clock, no host name, so the same inputs give the same digest. The plan of predictor evaluations is
computed first and the report is refused (`BudgetExceeded`) before any call when it exceeds the budget.

E02: the case context may anchor the score (vision, recommendation), name what the metric is computed
from (`predictions`), what the randomization control replaces (`score_fields`, `scramble`), the CI
clusters / time blocks (sample counts), and other units for local explanations (`local_units`: words,
baskets) with extra local fields (`local_detail`). Reports always use the fixed global units.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from mlops_factory.contracts.manifests import CandidateManifest
from mlops_factory.explain.checks import (
    CHECKS_VERSION,
    CONTROL_ROWS,
    DUMMY_ROWS,
    STABILITY_ROWS,
    check_faithfulness,
    completeness_check,
    faithfulness_plan,
    fallback_summary,
)
from mlops_factory.explain.contracts import (
    LIMITATIONS,
    MAX_RANK_CORRELATION,
    CallCount,
    CheckResult,
    ExplanationReport,
    Interval,
    LocalExplanation,
    MethodRef,
    MetricRef,
    SampleRef,
    UnitContribution,
    UnitImportance,
    report_warnings,
    status_of,
)
from mlops_factory.explain.data import SAMPLE_SIZES, rows_digest, sample_indices
from mlops_factory.explain.importance import (
    DEFAULT_REPEATS,
    DEFAULT_RESAMPLES,
    PERMUTATION_VERSION,
    PermutationImportance,
    contribution_summary,
    permutation_importance,
    permutation_plan,
    score_predictions,
)
from mlops_factory.explain.registry import spec_for
from mlops_factory.explain.scoring import (
    Anchor,
    BudgetExceeded,
    CallBudget,
    Evaluator,
    ExplanationError,
    LocalBudget,
    ReportBudget,
    ScoreFn,
    check_inputs,
)
from mlops_factory.explain.shapley import (
    DEFAULT_PERMUTATIONS,
    MAX_EXACT_UNITS,
    SHAPLEY_VERSION,
    Game,
    ShapleyExplainer,
    fill,
)
from mlops_factory.explain.source import explainer_digest
from mlops_factory.explain.specs import LocalDetail, group_counts
from mlops_factory.explain.store import Attachment, attach_report
from mlops_factory.explain.units import (
    UnitSet,
    references_of,
    request_digest,
    same_units,
    truncation_of,
    units_digest,
)
from mlops_factory.interfaces.predictor import Predictor
from mlops_factory.paths import FactoryPaths
from mlops_factory.serving.loader import load_predictor

MAX_RESAMPLES = 10_000
MAX_REPEATS = 10

# Explanations are computed for a candidate.v1 (the M5 documents). A candidate.v2 has a recorded inference
# backend the case specs do not read yet, so it is refused explicitly, never explained by guesswork.
V2_UNSUPPORTED = "explanations of a candidate.v2 are not supported yet (the case specs read candidate.v1)"


def refuse_v2(paths: FactoryPaths, candidate: str) -> None:
    """Raise `ExplanationError(V2_UNSUPPORTED)` when `candidate` is a candidate.v2, from the stored
    document alone: nothing is verified or loaded (no predictor, no booster), so the refusal does not depend
    on what the process imported before. An unreadable or unknown digest is left to `load_predictor`."""
    from mlops_factory.lineage.docs import LineageError
    from mlops_factory.lineage.freeze import load_candidate_any

    try:
        manifest = load_candidate_any(paths, candidate)
    except LineageError:
        return
    if not isinstance(manifest, CandidateManifest):
        raise ExplanationError(V2_UNSUPPORTED)


def _interval(iv: Any) -> Interval:
    return Interval(
        value=iv.value,
        ci_low=iv.low,
        ci_high=iv.high,
        level=iv.level,
        method=iv.method,
        resamples=iv.resamples,
        undefined=iv.undefined,
        reason=iv.reason,
    )


def _shapley_method(explainer: ShapleyExplainer, k: int) -> MethodRef:
    params: dict[str, int | float | str] = {
        "max_exact_units": explainer.max_exact_units,
        "seed": explainer.seed,
    }
    name = explainer.method_for(k)
    if name == "sampled_shapley":
        params["permutations"] = explainer.permutations
    else:
        params["coalitions"] = 1 << k
    return MethodRef(name=name, version=SHAPLEY_VERSION, params=params)


def report_plan(n: int, k: int, explainer: ShapleyExplainer, repeats: int) -> int:
    return faithfulness_plan(explainer, n, k) + permutation_plan(n, k, repeats)


def build_report(
    paths: FactoryPaths,
    candidate: str,
    *,
    profile: str = "lite",
    seed: int = 0,
    budget: ReportBudget | None = None,
    permutations: int = DEFAULT_PERMUTATIONS,
    repeats: int = DEFAULT_REPEATS,
    resamples: int = DEFAULT_RESAMPLES,
) -> ExplanationReport:
    if profile not in SAMPLE_SIZES:
        raise ExplanationError(f"unknown profile {profile!r}; choose from {sorted(SAMPLE_SIZES)}")
    if seed < 0:
        raise ExplanationError("seed must be non-negative")
    if not 100 <= resamples <= MAX_RESAMPLES or not 1 <= repeats <= MAX_REPEATS or permutations < 2:
        raise ExplanationError(
            f"resamples must be in 100..{MAX_RESAMPLES}, repeats in 1..{MAX_REPEATS}, permutations >= 2"
        )
    limit = budget or ReportBudget()
    refuse_v2(paths, candidate)  # before anything is loaded
    loaded = load_predictor(paths, candidate, warmup=False)
    manifest, predictor = loaded.manifest, loaded.predictor
    if not isinstance(manifest, CandidateManifest):
        raise ExplanationError(V2_UNSUPPORTED)
    spec = spec_for(manifest.case)
    ctx = spec.context(paths, manifest)
    rows = sample_indices(len(ctx.requests), SAMPLE_SIZES[profile], seed)
    # the trusted requests are explained; the candidate's validate only accepts or rejects them
    requests = [dict(ctx.requests[int(i)]) for i in rows]
    check_inputs(predictor, requests)
    y = ctx.y_true[rows]
    names = same_units(ctx.units, requests)
    k = len(names)
    explainer = ShapleyExplainer(seed=seed, permutations=permutations)
    planned = report_plan(len(requests), k, explainer, repeats)
    calls = CallBudget(limit.max_evaluations, what=f"explanation report of {candidate}")
    calls.require(planned, f"planned for {len(requests)} rows and {k} units")
    positives, negatives = spec.label_counts(y)
    subjects, time_blocks = group_counts(ctx, rows)
    evaluation = ctx.contracts.evaluation

    faith = check_faithfulness(
        explainer,
        predictor,
        ctx.units,
        requests,
        score=spec.score,
        score_fields=ctx.score_fields or (spec.score_field,),
        budget=calls,
        seed=seed,
        positives=positives,
        negatives=negatives,
        min_samples=evaluation.min_samples,
        resamples=resamples,
        level=evaluation.ci.level,
        sampler_for=lambda positions: spec.sampler(ctx, rows[positions]),
        anchor=ctx.anchor,
        scramble=ctx.scramble,
        subjects=subjects,
        time_blocks=time_blocks,
        keep_outputs=ctx.fallback_of is not None,
    )
    fallback = fallback_summary(faith.games, ctx.fallback_of) if ctx.fallback_of is not None else None
    pi = permutation_importance(
        Evaluator(predictor, spec.score, calls),
        ctx.units,
        requests,
        y,
        metric=ctx.metric,
        params=ctx.metric_params,
        seed=seed,
        repeats=repeats,
        resamples=resamples,
        level=evaluation.ci.level,
        sampler=spec.sampler(ctx, rows),
        predictions=ctx.predictions or score_predictions,
    )
    summary = contribution_summary(faith.attributions)
    by_unit = {u.unit: u for u in pi.units}
    importance = [
        UnitImportance(
            unit=s.unit,
            permutation_importance=_interval(by_unit[s.unit].interval),
            mean_abs_contribution=s.mean_abs,
            mean_contribution=s.mean,
            positive_share=s.positive_share,
            negative_share=s.negative_share,
            share_of_abs_contribution=s.share_of_abs,
        )
        for s in summary
    ]
    checks: list[CheckResult] = list(faith.checks)
    return ExplanationReport(
        schema_version="factory.explanation.report/v1",
        candidate=manifest.content_digest(),
        case=manifest.case,
        model_id=manifest.model_id,
        explainer=explainer_digest(),
        methods=[
            _shapley_method(explainer, k),
            MethodRef(
                name="permutation_importance",
                version=PERMUTATION_VERSION,
                params={
                    "repeats": pi.repeats,
                    "resamples": pi.resamples,
                    "level": pi.level,
                    "ci_method": pi.method,
                    "seed": seed,
                },
            ),
            MethodRef(
                name="faithfulness_checks",
                version=CHECKS_VERSION,
                params={
                    "control_rows": CONTROL_ROWS,
                    "dummy_rows": DUMMY_ROWS,
                    "stability_rows": STABILITY_ROWS,
                    "max_rank_correlation": MAX_RANK_CORRELATION,
                    "resamples": resamples,
                },
            ),
        ],
        unit_set=ctx.units.name,
        units=units_digest(ctx.units),
        unit_references=list(ctx.units.references()),
        split_manifest=manifest.split_manifest,
        data_contract=ctx.contracts.data_digest,
        evaluation_contract=ctx.contracts.evaluation_digest,
        sample=SampleRef(
            file=ctx.dev_file,
            available_rows=len(ctx.requests),
            rows=len(requests),
            positives=positives,
            negatives=negatives,
            row_ids=rows_digest([ctx.row_ids[int(i)] for i in rows]),
        ),
        seed=seed,
        profile=profile,  # ty: ignore[invalid-argument-type]
        metric=_metric_ref(pi),
        prediction_mean=float(np.mean([a.prediction for a in faith.attributions])),
        reference_prediction=float(np.mean([a.reference_prediction for a in faith.attributions])),
        importance=importance,
        checks=checks,
        status=status_of(checks),
        reasons=list(faith.reasons),
        warnings=report_warnings(importance, pi.metric, fallback, len(requests)),
        limitations=list(LIMITATIONS),
        calls=CallCount(
            evaluations=calls.evaluations,
            batches=calls.batches,
            planned_evaluations=planned,
            max_evaluations=limit.max_evaluations,
            max_batch=predictor.info.max_batch,
        ),
        fallback=fallback,
    )


def _metric_ref(pi: PermutationImportance) -> MetricRef:
    return MetricRef(
        name=pi.metric,
        direction=pi.direction,  # ty: ignore[invalid-argument-type]
        params=dict(pi.params),
        value=pi.value,
    )


def reproduce_report(paths: FactoryPaths, report: ExplanationReport) -> ExplanationReport:
    """Build the report again from the parameters it records (profile, seed, permutations, repeats,
    resamples, budget). A report is a pure function of its inputs, so an honest report reproduces with
    the same digest; any number that was not computed from those inputs does not."""
    methods = {m.name: m.params for m in report.methods}
    shapley = methods.get("sampled_shapley") or methods.get("exact_shapley") or {}
    pi = methods.get("permutation_importance", {})
    checks = methods.get("faithfulness_checks", {})

    def as_int(params: Mapping[str, Any], key: str, default: int) -> int:
        v = params.get(key, default)
        if isinstance(v, bool) or not isinstance(v, int):
            raise ExplanationError(f"report method parameter {key!r} is not an integer")
        return v

    return build_report(
        paths,
        report.candidate,
        profile=report.profile,
        seed=report.seed,
        budget=ReportBudget(report.calls.max_evaluations),
        permutations=as_int(shapley, "permutations", DEFAULT_PERMUTATIONS),
        repeats=as_int(pi, "repeats", DEFAULT_REPEATS),
        resamples=as_int(checks, "resamples", DEFAULT_RESAMPLES),
    )


def reproduces(paths: FactoryPaths, report: ExplanationReport) -> bool:
    return reproduce_report(paths, report).content_digest() == report.content_digest()


def explain_candidate(
    paths: FactoryPaths,
    candidate: str,
    *,
    profile: str = "lite",
    seed: int = 0,
    budget: ReportBudget | None = None,
) -> tuple[ExplanationReport, Attachment]:
    """Build the global report and attach it to the candidate (idempotent for the same inputs)."""
    report = build_report(paths, candidate, profile=profile, seed=seed, budget=budget)
    return report, attach_report(paths, report)


# ----------------------------------------------------------------------------- local explanations


def local_plan(explainer: ShapleyExplainer, k: int) -> int:
    """Evaluations of one local explanation: the coalitions plus, for sampled Shapley, the single-unit
    ablations of the counterfactual cue (exact Shapley has them in its table already)."""
    return explainer.plan(k) + (0 if k <= explainer.max_exact_units else k)


def explain_requests(
    predictor: Predictor,
    units: UnitSet,
    records: Sequence[Mapping[str, Any]],
    *,
    score: ScoreFn,
    threshold: Callable[[Mapping[str, Any]], float | None] | None = None,
    seed: int = 0,
    budget: LocalBudget | None = None,
    permutations: int = DEFAULT_PERMUTATIONS,
    request: Callable[[Mapping[str, Any]], dict[str, Any]] | None = None,
    anchor: Anchor | None = None,
    detail: LocalDetail | None = None,
) -> list[LocalExplanation]:
    """Local explanations of `records` for an already loaded predictor. Refuses (`BudgetExceeded`) before
    any predictor call when there are too many records or one would need too many evaluations; invalid
    records raise the predictor's `InvalidInput` (the same input checks as inference).

    The explained request of each record is `request(record)` (the case spec's trusted builder; a deep
    copy of the record by default), never the candidate's `validate` output; explanation `i` is about
    record `i`, and there is exactly one per record.

    `units` may depend on the request (`units.VariableUnits`: words, baskets); `anchor` fixes the score
    from the output for the request (vision, recommendation); `detail(game)` adds case fields to the
    explanation (the game keeps the outputs it evaluated)."""
    limit = budget or LocalBudget()
    if len(records) > limit.max_records:
        raise BudgetExceeded(
            f"{len(records)} records requested, more than the local-explanation limit of "
            f"{limit.max_records}; refused (nothing is truncated)"
        )
    if not records:
        return []
    explainer = ShapleyExplainer(seed=seed, permutations=permutations)
    check_inputs(predictor, records)
    build = request or (lambda r: copy.deepcopy(dict(r)))
    rows = [build(r) for r in records]
    for i, row in enumerate(rows):
        need = local_plan(explainer, len(units.units(row)))
        if need > limit.max_evaluations:
            raise BudgetExceeded(
                f"record {i} needs {need} predictor evaluations, more than the per-explanation budget of "
                f"{limit.max_evaluations}; refused (nothing is truncated)"
            )
    info = predictor.info
    digest = explainer_digest()
    unit_digest = units_digest(units)
    out = []
    for row in rows:
        reference = list(references_of(units, row))
        note = truncation_of(units, row)
        calls = CallBudget(limit.max_evaluations, what="local explanation")
        evaluator = Evaluator(predictor, score, calls)
        output = evaluator.outputs([row])[0]
        game = Game(units, row, evaluator, anchor=anchor, keep_outputs=detail is not None)
        game.bind(output)
        attribution = explainer.explain([game])[0]
        completeness_check([attribution])  # raises AxiomViolation on an implementation error
        fill([game], [[game.full ^ (1 << i) for i in range(game.k)]])
        t = threshold(output) if threshold is not None else None
        fx = game.cache[game.full]
        contributions = []
        for i, name in enumerate(game.names):
            without = game.cache[game.full ^ (1 << i)]
            contributions.append(
                UnitContribution(
                    unit=name,
                    contribution=float(attribution.values[i]),
                    ablation=fx - without,
                    crosses_threshold=None if t is None else (fx >= t) != (without >= t),
                )
            )
        if [r.unit for r in reference] != list(game.names):
            raise ExplanationError(f"{units.name}: the request's units differ from the unit references")
        extra = detail(game) if detail is not None else {}
        out.append(
            LocalExplanation(
                schema_version="factory.explanation.local/v1",
                candidate=info.candidate,
                case=info.case,  # ty: ignore[invalid-argument-type]
                model_id=info.model_id,
                explainer=digest,
                method=_shapley_method(explainer, game.k),
                unit_set=units.name,
                units=unit_digest,
                input=request_digest(row),
                reference=reference,
                contributions=contributions,
                prediction=fx,
                reference_prediction=attribution.reference_prediction,
                threshold=t,
                completeness_residual=attribution.residual,
                evaluations=calls.evaluations,
                max_evaluations=limit.max_evaluations,
                seed=seed,
                truncated=note is not None,
                truncation_note=note,
                **extra,
            )
        )
    return out


def explain_local(
    paths: FactoryPaths,
    candidate: str,
    records: Sequence[Mapping[str, Any]],
    *,
    seed: int = 0,
    budget: LocalBudget | None = None,
) -> list[LocalExplanation]:
    """Local explanations for a frozen candidate (references from its dev split). Not stored."""
    limit = budget or LocalBudget()
    if len(records) > limit.max_records:  # refuse before loading anything
        raise BudgetExceeded(
            f"{len(records)} records requested, more than the local-explanation limit of "
            f"{limit.max_records}; refused (nothing is truncated)"
        )
    refuse_v2(paths, candidate)  # before anything is loaded
    loaded = load_predictor(paths, candidate, warmup=False)
    if not isinstance(loaded.manifest, CandidateManifest):
        raise ExplanationError(V2_UNSUPPORTED)
    spec = spec_for(loaded.manifest.case)
    ctx = spec.context(paths, loaded.manifest)
    return explain_requests(
        loaded.predictor,
        ctx.local_units or ctx.units,
        records,
        score=spec.score,
        threshold=spec.threshold,
        seed=seed,
        budget=limit,
        request=lambda record: spec.request(ctx, record),
        anchor=ctx.anchor,
        detail=ctx.local_detail,
    )


__all__ = [
    "MAX_EXACT_UNITS",
    "build_report",
    "explain_candidate",
    "explain_local",
    "explain_requests",
    "local_plan",
    "report_plan",
    "reproduce_report",
    "reproduces",
]
