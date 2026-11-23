"""Checks that decide whether an explanation may be used as evidence (E01, docs/design/13-explainability.md).

- completeness: Shapley contributions sum to v(full) - v(0) (relative tolerance `AXIOM_TOL`).
  A violation raises `AxiomViolation`: an implementation error, no report is made.
- dummy: a unit without effect in any coalition (exact tables) gets 0, and every unit of a constant
  control predictor gets 0. `AxiomViolation` for Shapley attributions, `fail` for other explainers.
- deletion: replacing units in the explanation's order (largest |phi| first; equal magnitudes in a
  seeded random order, never by unit index) changes the output more than a random order: `pass` when
  the bootstrap CI of the mean normalized area difference over rows is above 0. Since
  `explanation-checks/4` (E02 review) a CI that includes 0 is missing evidence, not evidence against:
  `fail` only when the CI upper bound is below `DELETION_NO_GAIN` (the order is shown to be no better
  than a random one by more than that margin), `inconclusive` otherwise.
- model_randomization: the *magnitudes* |phi| for a control predictor with scrambled outputs must have a
  low rank correlation with the real magnitudes (signs alone cannot pass it): `pass` when the CI upper
  bound is below `MAX_RANK_CORRELATION`, `fail` when the lower bound reaches it, `inconclusive` between.
  Since `explanation-checks/3` (E02) the correlation of a row is taken over its *active* units only: a
  unit whose replacement does not change the request (`units.inert_units`: an empty history, a token
  class without words, a background patch, a value equal to its reference) is 0 for every predictor,
  so it says nothing about the model and would only inflate the correlation.
- stability: the same requests and seed give the same attributions (fresh cache, new predictor calls);
  for sampled Shapley another seed stays within `SEED_STABILITY_BOUND`; otherwise `inconclusive`.
- sample: at least `MIN_SAMPLE_ROWS` rows and the evaluation contract's `min_samples` (positives and
  negatives; E02: also `subjects` = distinct CI clusters and `time_blocks` = distinct time blocks, as the
  gate counts them); otherwise `inconclusive`.

The limits live in `explain.contracts`, whose report validator re-derives every status from them.
Bootstrap intervals resample with the case's sampler (`sampler_for`: the evaluation contract's CI method,
e.g. clusters or time blocks) and default to rows. `status_of` turns the checks into `faithful` /
`unfaithful` / `inconclusive`. Shortcut suspicion is a warning for people, never a status.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import rankdata

from mlops_factory.contracts.contracts import MinSamples
from mlops_factory.evaluation.bootstrap import RowSampler, Sampler, replicate, rng_for, summarize
from mlops_factory.explain.contracts import (
    AXIOM_TOL,
    DELETION_NO_GAIN,
    DETERMINISM_TOL,
    MAX_RANK_CORRELATION,
    MIN_SAMPLE_ROWS,
    SEED_STABILITY_BOUND,
    SHAPLEY_METHODS,
    CheckResult,
    FallbackSummary,
    Status,
    UnitFallback,
    deletion_status,
    reasons_for,
    shortcut_messages,
    status_of,
)
from mlops_factory.explain.importance import (
    DEFAULT_LEVEL,
    DEFAULT_RESAMPLES,
    ContributionSummary,
    PermutationImportance,
)
from mlops_factory.explain.scoring import (
    Anchor,
    AxiomViolation,
    CallBudget,
    ConstantPredictor,
    Evaluator,
    ExplanationError,
    ScoreFn,
    Scramble,
    ScrambledPredictor,
)
from mlops_factory.explain.shapley import (
    DEFAULT_PERMUTATIONS,
    Attribution,
    Explainer,
    Game,
    ShapleyExplainer,
    fill,
    sampled_shapley,
)
from mlops_factory.explain.units import UnitSet, inert_units
from mlops_factory.interfaces.predictor import Predictor

CHECKS_VERSION = "explanation-checks/4"
MIN_DELETION_ROWS = 10
MIN_CORRELATION_ROWS = 5
CONTROL_ROWS = 50
DUMMY_ROWS = 16
STABILITY_ROWS = 8
TIE_DIGITS = 12

SamplerFor = Callable[[np.ndarray], Sampler]
"""Bootstrap sampler over a subset of the explained rows, given their positions in the request list."""

__all__ = [
    "AXIOM_TOL",
    "DETERMINISM_TOL",
    "MAX_RANK_CORRELATION",
    "MIN_SAMPLE_ROWS",
    "SEED_STABILITY_BOUND",
    "reasons_for",
]


def _scale(a: Attribution) -> float:
    return max(1.0, abs(a.prediction), abs(a.reference_prediction))


def rows_sampler(positions: np.ndarray) -> Sampler:
    return RowSampler(len(positions))


def _interval(
    values: np.ndarray,
    positions: np.ndarray,
    *,
    sampler_for: SamplerFor,
    seed: int,
    label: str,
    resamples: int,
    level: float,
) -> Any:
    """Percentile bootstrap interval of the mean of `values` (one per explained row at `positions`)."""
    data = np.asarray(values, dtype=np.float64)
    sampler = sampler_for(np.asarray(positions, dtype=np.int64))
    if sampler.n_units < 1:
        raise ExplanationError("the bootstrap sampler has no units")

    def stat(idx: np.ndarray) -> float | None:
        return float(np.mean(data[idx])) if len(idx) else None

    reps = replicate([stat], sampler, resamples=resamples, rng=rng_for(seed, label))[:, 0]
    return summarize(float(np.mean(data)), reps, level=level, method=sampler.method)


# ----------------------------------------------------------------------------- axioms


def completeness_check(attributions: Sequence[Attribution]) -> CheckResult:
    shapley = [a for a in attributions if a.method in SHAPLEY_METHODS]
    if not shapley:
        return CheckResult(
            name="completeness",
            status="not_applicable",
            n=0,
            detail="completeness applies to Shapley attributions only",
        )
    worst = max(abs(a.residual) / _scale(a) for a in shapley)
    if worst > AXIOM_TOL:
        raise AxiomViolation(
            f"completeness violated: contributions differ from f(x) - f(reference) by {worst:.3g} "
            f"(relative) on {len(shapley)} Shapley attributions"
        )
    return CheckResult(
        name="completeness",
        status="pass",
        value=worst,
        threshold=AXIOM_TOL,
        n=len(shapley),
        detail="sum of contributions equals f(x) - f(reference) on every row (largest relative residual)",
    )


def _table_dummies(attr: Attribution, game: Game) -> tuple[int, float]:
    """(dummy units found, largest |phi| among them) from a complete coalition table."""
    if attr.method != "exact_shapley" or len(game.cache) < (1 << game.k):
        return 0, 0.0
    table = game.table()
    masks = np.arange(1 << game.k)
    found, worst = 0, 0.0
    for i in range(game.k):
        bit = 1 << i
        without = masks[(masks & bit) == 0]
        if np.all(table[without | bit] == table[without]):
            found += 1
            worst = max(worst, abs(float(attr.values[i])) / _scale(attr))
    return found, worst


def dummy_check(
    attributions: Sequence[Attribution], games: Sequence[Game], constant: Sequence[Attribution]
) -> CheckResult:
    """Units without effect get 0 (from the exact tables), and so does every unit of the constant control."""
    found, worst = 0, 0.0
    for a, g in zip(attributions, games, strict=True):
        f, w = _table_dummies(a, g)
        found += f
        worst = max(worst, w)
    const_worst = max((float(np.max(np.abs(a.values))) / _scale(a) for a in constant), default=0.0)
    shapley = all(a.method in SHAPLEY_METHODS for a in (*attributions, *constant))
    bad = worst > AXIOM_TOL or const_worst > AXIOM_TOL
    detail = (
        f"{found} (row, unit) pairs without any effect got |phi| <= {worst:.3g}; a constant control "
        f"predictor on {len(constant)} rows got |phi| <= {const_worst:.3g} (relative)"
    )
    if bad and shapley:
        raise AxiomViolation("dummy axiom violated: " + detail)
    return CheckResult(
        name="dummy",
        status="fail" if bad else "pass",
        value=max(worst, const_worst),
        threshold=AXIOM_TOL,
        n=len(constant),
        detail=detail,
    )


# ----------------------------------------------------------------------------- deletion test


def _deletion_masks(game: Game, order: Sequence[int]) -> list[int]:
    """Coalitions after replacing the first 1..k-1 units of `order`."""
    masks, m = [], game.full
    for u in list(order)[:-1]:
        m &= ~(1 << int(u))
        masks.append(m)
    return masks


def explanation_order(attr: Attribution, game: Game, seed: int) -> list[int]:
    """Units by decreasing |phi|. Equal magnitudes (to `TIE_DIGITS` relative digits) are ordered by a
    seeded random key per request, so a tie never falls back to the unit index (which could happen to
    match the true importance order and pass the test for an uninformative explanation)."""
    key = np.round(np.abs(attr.values) / _scale(attr), TIE_DIGITS)
    tiebreak = rng_for(seed, f"deletion-ties:{game.digest}").random(game.k)
    return [int(i) for i in np.lexsort((tiebreak, -key))]


def deletion_check(
    attributions: Sequence[Attribution],
    games: Sequence[Game],
    *,
    seed: int,
    resamples: int = DEFAULT_RESAMPLES,
    level: float = DEFAULT_LEVEL,
    sampler_for: SamplerFor = rows_sampler,
) -> CheckResult:
    """Mean over rows of (area of the explanation-order deletion curve - area of a random-order curve),
    each curve |f(x) - f(x with the first j units replaced)| for j = 1..k-1, normalized per row."""
    usable = [(i, a, g) for i, (a, g) in enumerate(zip(attributions, games, strict=True)) if g.k >= 2]
    if len(usable) < MIN_DELETION_ROWS:
        return CheckResult(
            name="deletion",
            status="inconclusive",
            n=len(usable),
            detail=f"{len(usable)} rows with at least two units; the deletion test needs {MIN_DELETION_ROWS}",
        )
    plans = []
    for _, a, g in usable:
        expl = explanation_order(a, g, seed)
        rand = [int(i) for i in rng_for(seed, f"deletion:{g.digest}").permutation(g.k)]
        plans.append((_deletion_masks(g, expl), _deletion_masks(g, rand)))
    fill(
        [g for _, _, g in usable],
        [[g.full, 0, *e, *r] for (_, _, g), (e, r) in zip(usable, plans, strict=True)],
    )
    diffs = []
    for (_, _a, g), (e, r) in zip(usable, plans, strict=True):
        fx = g.cache[g.full]
        ce = np.array([abs(fx - g.cache[m]) for m in e])
        cr = np.array([abs(fx - g.cache[m]) for m in r])
        s = max(abs(fx - g.cache[0]), float(ce.max()), float(cr.max()))
        diffs.append(0.0 if s == 0.0 else float(ce.mean() - cr.mean()) / s)
    d = np.array(diffs)
    if not np.any(d != 0.0):
        return CheckResult(
            name="deletion",
            status="inconclusive",
            value=0.0,
            n=len(d),
            detail="the explanation order and random orders change the output identically on every row",
        )
    positions = np.array([i for i, _, _ in usable])
    iv = _interval(
        d,
        positions,
        sampler_for=sampler_for,
        seed=seed,
        label="deletion:bootstrap",
        resamples=resamples,
        level=level,
    )
    if not iv.ok:
        return CheckResult(
            name="deletion", status="inconclusive", value=iv.value, n=len(d), detail=str(iv.reason)
        )
    status = deletion_status((iv.low, iv.high), CHECKS_VERSION)
    numbers = f"(mean normalized difference {iv.value:.3g}, {level:.0%} CI [{iv.low:.3g}, {iv.high:.3g}])"
    detail = {
        "pass": "replacing units in the explanation's order changes the output more than a random order",
        "fail": "the explanation's order changes the output no more than a random order (CI upper bound "
        f"below {DELETION_NO_GAIN}) {numbers}",
        "inconclusive": "the deletion test cannot tell the explanation's order from a random order: the CI "
        f"includes no gain and gains of at least {DELETION_NO_GAIN} {numbers}",
    }[status]
    return CheckResult(
        name="deletion",
        status=status,  # type: ignore[arg-type]
        value=iv.value,
        threshold=0.0,
        ci_low=iv.low,
        ci_high=iv.high,
        n=len(d),
        detail=detail,
    )


# ----------------------------------------------------------------------------- model randomization


def rank_correlation(a: np.ndarray, b: np.ndarray) -> float | None:
    """Spearman correlation (average ranks for ties); None when either side is constant."""
    if len(a) != len(b) or len(a) < 2:
        return None
    ra, rb = rankdata(a), rankdata(b)
    sa, sb = float(np.std(ra)), float(np.std(rb))
    if sa == 0.0 or sb == 0.0:
        return None
    return float(np.mean((ra - ra.mean()) * (rb - rb.mean())) / (sa * sb))


def randomization_check(
    real: Sequence[Attribution],
    control: Sequence[Attribution],
    *,
    seed: int,
    resamples: int = DEFAULT_RESAMPLES,
    level: float = DEFAULT_LEVEL,
    sampler_for: SamplerFor = rows_sampler,
    inert: Sequence[frozenset[int]] | None = None,
) -> CheckResult:
    """Rank correlation of the magnitudes |phi| (real vs scrambled-output control), mean over rows, over
    each row's active units (`inert[i]`: the units that cannot change row i)."""
    limit = MAX_RANK_CORRELATION
    corr = []
    for i, (a, c) in enumerate(zip(real, control, strict=True)):
        skip = inert[i] if inert is not None else frozenset()
        active = np.array([j for j in range(len(a.values)) if j not in skip], dtype=np.int64)
        corr.append(rank_correlation(np.abs(a.values[active]), np.abs(c.values[active])))
    positions = np.array([i for i, c in enumerate(corr) if c is not None], dtype=np.int64)
    defined = np.array([c for c in corr if c is not None], dtype=np.float64)
    if len(defined) < MIN_CORRELATION_ROWS:
        return CheckResult(
            name="model_randomization",
            status="inconclusive",
            n=len(defined),
            threshold=limit,
            detail=f"rank correlation of |phi| defined on {len(defined)} of {len(corr)} rows "
            f"(needs {MIN_CORRELATION_ROWS}; constant magnitudes or fewer than two active units have no "
            "ranks)",
        )
    iv = _interval(
        defined,
        positions,
        sampler_for=sampler_for,
        seed=seed,
        label="randomization:bootstrap",
        resamples=resamples,
        level=level,
    )
    if not iv.ok:
        return CheckResult(
            name="model_randomization",
            status="inconclusive",
            value=iv.value,
            threshold=limit,
            n=len(defined),
            detail=str(iv.reason),
        )
    if iv.high < limit:
        status, text = (
            "pass",
            "attribution magnitudes for the scrambled-output control differ from the real ones",
        )
    elif iv.low >= limit:
        status, text = "fail", "attribution magnitudes barely change when the model's outputs are scrambled"
    else:
        status, text = "inconclusive", "the rank correlation with the scrambled-output control is uncertain"
    return CheckResult(
        name="model_randomization",
        status=status,  # type: ignore[arg-type]
        value=iv.value,
        threshold=limit,
        ci_low=iv.low,
        ci_high=iv.high,
        n=len(defined),
        detail=f"{text} (mean Spearman of |phi| {iv.value:.3g}, "
        f"{level:.0%} CI [{iv.low:.3g}, {iv.high:.3g}])",
    )


# ----------------------------------------------------------------------------- stability, sample


def _max_rel_diff(a: Sequence[Attribution], b: Sequence[Attribution]) -> float:
    worst = 0.0
    for x, y in zip(a, b, strict=True):
        if x.units != y.units:
            return math.inf
        worst = max(worst, float(np.max(np.abs(x.values - y.values))) / _scale(x))
    return worst


def _relative_to_size(a: Sequence[Attribution], b: Sequence[Attribution]) -> float:
    worst = 0.0
    for x, y in zip(a, b, strict=True):
        size = max(float(np.max(np.abs(x.values))), float(np.max(np.abs(y.values))))
        if size > 0.0:
            worst = max(worst, float(np.max(np.abs(x.values - y.values))) / size)
    return worst


def stability_check(
    first: Sequence[Attribution],
    again: Sequence[Attribution],
    *,
    other_seed: Sequence[Attribution] | None = None,
    sampled_vs_exact: float | None = None,
) -> CheckResult:
    """`value`/`threshold` are the binding constraint: the determinism difference against
    `DETERMINISM_TOL`, or (sampled Shapley, deterministic) the seed drift against `SEED_STABILITY_BOUND`."""
    det = _max_rel_diff(first, again)
    notes = [f"recomputation with the same seed differs by {det:.3g} (relative) on {len(first)} rows"]
    value, threshold = det, DETERMINISM_TOL
    if det > DETERMINISM_TOL:
        notes.append("the explanation is not deterministic (predictor or explainer)")
    elif other_seed is not None:
        drift = _relative_to_size(first, other_seed)
        value, threshold = drift, SEED_STABILITY_BOUND
        notes.append(f"another seed changes sampled Shapley by {drift:.3g} of the largest contribution")
        if drift > SEED_STABILITY_BOUND:
            notes.append(f"more than the bound {SEED_STABILITY_BOUND}")
    if sampled_vs_exact is not None:
        notes.append(
            f"sampled Shapley ({DEFAULT_PERMUTATIONS} permutations) is within {sampled_vs_exact:.3g} of "
            "the exact values (relative to the largest contribution; informative)"
        )
    return CheckResult(
        name="stability",
        status="pass" if value <= threshold else "inconclusive",
        value=value if math.isfinite(value) else None,
        threshold=threshold,
        n=len(first),
        detail="; ".join(notes),
    )


def sample_check(
    rows: int,
    *,
    positives: int | None = None,
    negatives: int | None = None,
    min_samples: MinSamples | None = None,
    min_rows: int = MIN_SAMPLE_ROWS,
    subjects: int | None = None,
    time_blocks: int | None = None,
) -> CheckResult:
    short = []
    if rows < min_rows:
        short.append(f"{rows} rows < {min_rows}")
    need_pos = min_samples.positives if min_samples is not None else None
    need_neg = min_samples.negatives if min_samples is not None else None
    need_subjects = min_samples.subjects if min_samples is not None else None
    need_blocks = min_samples.time_blocks if min_samples is not None else None
    if need_pos is not None:
        if positives is None:
            short.append("positives not counted")
        elif positives < need_pos:
            short.append(f"{positives} positives < min_samples {need_pos}")
    if need_neg is not None:
        if negatives is None:
            short.append("negatives not counted")
        elif negatives < need_neg:
            short.append(f"{negatives} negatives < min_samples {need_neg}")
    if need_subjects is not None:
        if subjects is None:
            short.append("subjects not counted")
        elif subjects < need_subjects:
            short.append(f"{subjects} subjects < min_samples {need_subjects}")
    if need_blocks is not None:
        if time_blocks is None:
            short.append("time blocks not counted")
        elif time_blocks < need_blocks:
            short.append(f"{time_blocks} time blocks < min_samples {need_blocks}")
    counts = f"{rows} rows" + (
        f", {positives} positives, {negatives} negatives" if positives is not None else ""
    )
    if need_subjects is not None:
        counts += f", {subjects} subjects"
    if need_blocks is not None:
        counts += f", {time_blocks} time blocks"
    return CheckResult(
        name="sample",
        status="inconclusive" if short else "pass",
        value=float(rows),
        threshold=float(min_rows),
        n=rows,
        detail=("sample too small: " + "; ".join(short)) if short else f"sample is adequate ({counts})",
    )


def shortcut_warnings(
    summary: Sequence[ContributionSummary], importance: PermutationImportance | None = None
) -> list[str]:
    """`contracts.shortcut_messages` on library objects (the report re-derives the same text)."""
    return shortcut_messages(
        [(s.unit, s.share_of_abs) for s in summary],
        [(u.unit, u.interval.value, u.interval.low) for u in importance.units] if importance else [],
        importance.metric if importance else None,
    )


# ----------------------------------------------------------------------------- all checks


@dataclass(frozen=True)
class Faithfulness:
    attributions: list[Attribution]
    games: list[Game]
    checks: tuple[CheckResult, ...]
    status: Status
    reasons: tuple[str, ...]


FallbackOf = Callable[[Mapping[str, Any]], str]
"""The candidate's fallback value of an output (`none` when its model answered)."""


def fallback_summary(games: Sequence[Game], fallback_of: FallbackOf) -> FallbackSummary:
    """Fallback use on the explained rows, from the outputs the games kept: the request itself, the
    all-replaced reference and each single-unit replacement (exact games have all of them)."""
    names: set[str] = set()
    rows = reference_rows = 0
    switches = [0] * (games[0].k if games else 0)
    for g in games:
        if g.outputs is None:
            raise ExplanationError("fallback counts need the outputs of the games")
        try:
            own = fallback_of(g.outputs[g.full])
            ref = fallback_of(g.outputs[0])
            alone = [fallback_of(g.outputs[g.full ^ (1 << i)]) for i in range(g.k)]
        except KeyError as exc:
            raise ExplanationError("fallback counts need the full, empty and single-unit coalitions") from exc
        for value in (own, ref, *alone):
            if value != "none":
                names.add(value)
        rows += own != "none"
        reference_rows += ref != "none"
        for i, value in enumerate(alone):
            switches[i] += (value != "none") != (own != "none")
    return FallbackSummary(
        names=sorted(names),
        rows=rows,
        reference_rows=reference_rows,
        by_unit=[UnitFallback(unit=n, switches=c) for n, c in zip(games[0].names, switches, strict=True)],
    )


def fallback_detail(game: Game, fallback_of: FallbackOf, basis: str) -> dict[str, Any]:
    """`basis`, `fallback`, `reference_fallback` and `fallback_units` of a local explanation (the game
    kept its outputs; the explainer evaluated the full, empty and single-unit coalitions)."""
    assert game.outputs is not None
    try:
        own = fallback_of(game.outputs[game.full])
        ref = fallback_of(game.outputs[0])
        alone = [fallback_of(game.outputs[game.full ^ (1 << i)]) for i in range(game.k)]
    except KeyError as exc:
        raise ExplanationError("fallback fields need the full, empty and single-unit coalitions") from exc
    return {
        "basis": "model" if own == "none" else basis,
        "fallback": own,
        "reference_fallback": ref,
        "fallback_units": [
            n for n, v in zip(game.names, alone, strict=True) if (v != "none") != (own != "none")
        ],
    }


def faithfulness_plan(explainer: ShapleyExplainer, n: int, k: int) -> int:
    """Upper bound of the predictor evaluations `check_faithfulness` makes with the library's explainer
    for `n` requests with `k` units (explanations, the reference output, both controls, the deletion
    curves of sampled Shapley and the stability recomputation)."""
    per = explainer.plan(k)
    exact = k <= explainer.max_exact_units
    deletion = 0 if exact else 2 * max(0, k - 1)
    stability = min(n, STABILITY_ROWS) * per * (1 if exact else 2)
    return n * (per + deletion) + 1 + min(n, DUMMY_ROWS) * per + min(n, CONTROL_ROWS) * per + stability


def check_faithfulness(
    explainer: Explainer,
    predictor: Predictor,
    units: UnitSet,
    requests: Sequence[Mapping[str, Any]],
    *,
    score: ScoreFn,
    score_fields: Sequence[str],
    budget: CallBudget,
    seed: int = 0,
    positives: int | None = None,
    negatives: int | None = None,
    min_samples: MinSamples | None = None,
    resamples: int = DEFAULT_RESAMPLES,
    level: float = DEFAULT_LEVEL,
    sampler_for: SamplerFor = rows_sampler,
    anchor: Anchor | None = None,
    scramble: Scramble | None = None,
    subjects: int | None = None,
    time_blocks: int | None = None,
    keep_outputs: bool = False,
) -> Faithfulness:
    """Explain `requests` (built by the trusted side) with `explainer` and run every check against the
    real predictor and the two control predictors. Raises `AxiomViolation` when a Shapley attribution
    breaks an axiom.

    `anchor` (E02): every game, controls included, binds its score from the output for its own request
    (the control's own output for a control game). `scramble`: how the randomization control replaces an
    output (default: the `score_fields` by a seeded hash of the request)."""
    if not requests:
        raise ExplanationError("no requests to explain")
    evaluator = Evaluator(predictor, score, budget)
    games = [Game(units, r, evaluator, anchor=anchor, keep_outputs=keep_outputs) for r in requests]
    attributions = explainer.explain(games)
    if len(attributions) != len(games):
        raise ExplanationError("the explainer returned a different number of attributions")
    checks = [completeness_check(attributions)]

    # dummy: a predictor whose output is the real output for the all-reference request
    reference_output = evaluator.outputs([units.compose(games[0].request, 0)])[0]
    constant = ConstantPredictor(predictor, reference_output)
    c_eval = Evaluator(constant, score, budget)
    c_attr = explainer.explain([Game(units, r, c_eval, anchor=anchor) for r in requests[:DUMMY_ROWS]])
    checks.append(dummy_check(attributions, games, c_attr))

    checks.append(
        deletion_check(
            attributions, games, seed=seed, resamples=resamples, level=level, sampler_for=sampler_for
        )
    )

    preds = [a.prediction for a in attributions]
    scrambled = ScrambledPredictor(
        predictor, score_fields, seed=seed, low=min(preds), high=max(preds), scramble=scramble
    )
    s_eval = Evaluator(scrambled, score, budget)
    m = min(len(requests), CONTROL_ROWS)
    s_attr = explainer.explain([Game(units, r, s_eval, anchor=anchor) for r in requests[:m]])
    # an anchored score is the same at the full coalition by construction (e.g. 1.0 = every recommended
    # item kept), so the control must change the coalition values, not necessarily v(full)
    if all(
        s.prediction == a.prediction
        and s.reference_prediction == a.reference_prediction
        and np.array_equal(s.values, a.values)
        for s, a in zip(s_attr, attributions, strict=False)
    ):
        raise ExplanationError(f"scrambling the output fields {list(score_fields)} does not change the score")
    checks.append(
        randomization_check(
            attributions[:m],
            s_attr,
            seed=seed,
            resamples=resamples,
            level=level,
            sampler_for=sampler_for,
            inert=[inert_units(units, r) for r in requests[:m]],
        )
    )

    st = min(len(requests), STABILITY_ROWS)
    fresh = Evaluator(predictor, score, budget)
    again_games = [Game(units, r, fresh, anchor=anchor) for r in requests[:st]]
    again = explainer.explain(again_games)
    other = None
    vs_exact = None
    if isinstance(explainer, ShapleyExplainer):
        if any(a.method == "sampled_shapley" for a in attributions[:st]):
            alt = ShapleyExplainer(
                seed=explainer.seed + 1,
                permutations=explainer.permutations,
                max_exact_units=explainer.max_exact_units,
            )
            other = alt.explain([Game(units, r, fresh, anchor=anchor) for r in requests[:st]])
        else:
            # every coalition is cached already: no further predictor call
            sampled = sampled_shapley(again_games, permutations=DEFAULT_PERMUTATIONS, seed=seed)
            vs_exact = _relative_to_size(again, sampled)
    checks.append(stability_check(attributions[:st], again, other_seed=other, sampled_vs_exact=vs_exact))
    checks.append(
        sample_check(
            len(requests),
            positives=positives,
            negatives=negatives,
            min_samples=min_samples,
            subjects=subjects,
            time_blocks=time_blocks,
        )
    )
    return Faithfulness(
        attributions=attributions,
        games=games,
        checks=tuple(checks),
        status=status_of(checks),
        reasons=tuple(reasons_for(checks)),
    )
