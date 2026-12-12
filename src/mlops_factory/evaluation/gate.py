"""Quality gate on dev predictions (G01): pass / fail / inconclusive with explicit reasons.

Two separate rules (docs/dev/adr/0022-evaluation-gates.md):

- **initial baseline** (no previous model, `baseline is None`): only `absolute_floor` is used. For a
  `maximize` metric the gate passes when the CI lower bound >= floor and fails when the CI upper
  bound < floor (mirrored for `minimize`: the floor is the worst acceptable value). Margins may still
  be pending.
- **update candidate**: paired comparison with the current model on the same rows. The oriented
  delta (positive = better) passes when its CI lower bound > `min_improvement`, fails when its CI
  upper bound < -`non_inferiority_margin` or a required slice's delta CI upper bound is below
  -its margin, and is inconclusive otherwise. `absolute_floor` is not used.

Inconclusive whenever the evidence cannot support a decision: a needed threshold (including
`ci.max_width`) is `Unknown` (nothing is decided then), a class is missing, labels are missing, the
sample is below `min_samples` (a slice uses its own `min_samples` when set), cluster/block/slice ids or
the multiclass `n_classes` are not provided, the metric is undefined on too many resamples, the CI is
wider than `ci.max_width` (else the `max_ci_width` argument), or a required slice is too small or
undecided. Every reason starts with a code
(`threshold_pending:`, `class_missing:`, `min_samples:`, `evidence_missing:`, `metric_undefined:`,
`ci_too_wide:`, `slice_too_small:`, `slice_undefined:`, `slice_inconclusive:`, `slice_regression:`,
`improved:`, `regressed:`, `no_clear_difference:`, `floor_met:`, `below_floor:`, `floor_uncertain:`,
`secondary_skipped:`, `note:`).

Secondary metrics are reported as comparisons but not gated (the contract has no margins for them).
Slices are gated only for update candidates (their margins are non-inferiority margins); their CIs use
a Bonferroni-adjusted level 1 - (1 - level) / number_of_slices.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from mlops_factory.contracts.base import MetricSpec, Unknown
from mlops_factory.contracts.contracts import CISpec, EvaluationContract, MinSamples, SliceSpec
from mlops_factory.evaluation.bootstrap import (
    DEFAULT_MAX_UNDEFINED_FRACTION,
    BootstrapError,
    Interval,
    PairedInterval,
    Sampler,
    make_sampler,
    metric_interval,
    paired_interval,
)
from mlops_factory.evaluation.metrics import METRICS, MetricDef, class_labels, get_metric, observed_alert_rate
from mlops_factory.interfaces.evaluation import (
    CASE_KIND,
    Comparison,
    Estimate,
    GateResult,
    TaskKind,
    Verdict,
)

Mode = Literal["initial", "update"]

DEFAULT_SLICE_METRIC: dict[str, str] = {
    # vision slices are `label == k`: macro-F1 is undefined on a single true class, accuracy on the
    # slice equals that class's recall (the contract's per-class recall).
    "vision_demo": "accuracy",
}


class GateError(ValueError):
    """The gate was configured or called incorrectly (not: the evidence is insufficient)."""


@dataclass(frozen=True)
class GateInputs:
    """Row-aligned arrays. Labels come from the trusted split, predictions from the saved files."""

    y_true: np.ndarray
    candidate: np.ndarray
    baseline: np.ndarray | None = None
    """None means the candidate is an initial baseline (no previous model)."""
    slices: Mapping[str, np.ndarray] = field(default_factory=dict)
    """Slice name -> boolean row mask, for the slices declared in the contract."""
    clusters: np.ndarray | None = None
    """Cluster ids for `cluster_bootstrap` (e.g. customer_id, dup_group)."""
    blocks: np.ndarray | None = None
    """Orderable time-unit ids for `block_bootstrap` / `min_samples.time_blocks` (e.g. the day)."""
    days: np.ndarray | None = None
    """Day ids for metrics with a per-day cap (`recall_at_daily_review_cap`)."""


def _fmt(x: float | None) -> str:
    return "None" if x is None else f"{x:.4f}"


def _ci(iv: Interval) -> str:
    return f"[{_fmt(iv.low)}, {_fmt(iv.high)}]"


# ---------------------------------------------------------------- configuration checks


def check_metric(spec: MetricSpec, case: str) -> MetricDef:
    try:
        metric = get_metric(spec.name)
    except KeyError as exc:
        raise GateError(str(exc)) from None
    if metric.direction != spec.direction:
        raise GateError(
            f"contract direction {spec.direction!r} for {spec.name!r} contradicts the metric "
            f"library ({metric.direction!r})"
        )
    kind = CASE_KIND[case]
    if metric.kind != kind:
        raise GateError(f"metric {spec.name!r} is for {metric.kind} tasks, case {case!r} is {kind}")
    return metric


def slice_metric_for(contract: EvaluationContract, override: str | None = None) -> MetricDef:
    name = override or DEFAULT_SLICE_METRIC.get(contract.case, contract.primary_metric.name)
    metric = METRICS.get(name)
    if metric is None or metric.kind != CASE_KIND[contract.case]:
        raise GateError(f"slice metric {name!r} is not a {CASE_KIND[contract.case]} metric")
    return metric


def pending_thresholds(contract: EvaluationContract, mode: Mode) -> list[str]:
    """Reasons for every threshold that the decision in `mode` needs but that is still Unknown."""
    out: list[str] = []

    def add(path: str, value: object) -> None:
        if isinstance(value, Unknown):
            out.append(
                f"threshold_pending: {path} is Unknown (owner {value.owner.value}, "
                f"resolution_task {value.resolution_task}); no decision is made"
            )

    add("ci.max_width", contract.ci.max_width)
    if mode == "initial":
        add("absolute_floor", contract.absolute_floor)
    else:
        add("min_improvement", contract.min_improvement)
        add("non_inferiority_margin", contract.non_inferiority_margin)
        for s in contract.slices:
            if s.required:
                add(f"slices[{s.name}].non_inferiority_margin", s.non_inferiority_margin)
    return out


def _rows(inputs: GateInputs) -> int:
    n = len(inputs.y_true)
    named: dict[str, np.ndarray | None] = {
        "candidate": inputs.candidate,
        "baseline": inputs.baseline,
        "clusters": inputs.clusters,
        "blocks": inputs.blocks,
        "days": inputs.days,
    }
    for name, arr in named.items():
        if arr is not None and len(arr) != n:
            raise GateError(f"{name} has {len(arr)} rows, y_true has {n}")
    for name, mask in inputs.slices.items():
        m = np.asarray(mask)
        if m.dtype != bool or m.shape != (n,):
            raise GateError(f"slice {name!r} must be a boolean mask of {n} rows")
    return n


def truth_for(metric: MetricDef, y_true: np.ndarray, days: np.ndarray | None) -> np.ndarray | None:
    """y_true in the layout the metric expects; None when needed ids are missing."""
    if metric.truth != "label+day":
        return y_true
    if days is None:
        return None
    codes = np.unique(np.asarray(days), return_inverse=True)[1]
    labels = class_labels(y_true, "binary labels")
    if labels is None:  # a missing label: keep it as NaN so the metric reports undefined
        return np.column_stack([np.asarray(y_true, dtype=np.float64), codes.astype(np.float64)])
    return np.column_stack([labels, codes.astype(np.int64)])


def sampler_for(
    ci: CISpec,
    n: int,
    clusters: np.ndarray | None,
    blocks: np.ndarray | None,
    block_length: int | None,
) -> tuple[Sampler | None, str | None]:
    try:
        return make_sampler(ci.method, n, clusters=clusters, blocks=blocks, block_length=block_length), None
    except BootstrapError as exc:
        key = ci.cluster_key if ci.method == "cluster_bootstrap" else ci.block
        return None, f"{exc} (contract ci.method={ci.method}, key={key})"


# ---------------------------------------------------------------- sample adequacy


def sample_problems(
    kind: TaskKind,
    y_true: np.ndarray,
    min_samples: MinSamples,
    *,
    clusters: np.ndarray | None = None,
    blocks: np.ndarray | None = None,
    n_classes: int | None = None,
    is_slice: bool = False,
) -> list[tuple[str, str]]:
    """(code, detail) for every way the rows fall short of the contract's minimum evidence."""
    n = len(y_true)
    if n == 0:
        return [("min_samples", "no rows")]
    out: list[tuple[str, str]] = []
    if kind in ("binary", "multiclass"):
        raw = np.asarray(y_true)
        checked = class_labels(raw[:, 0] if raw.ndim == 2 else raw, "labels")
        if checked is None:
            return [("evidence_missing", "labels are missing (non-finite) for some rows")]
    if kind == "binary":
        pos, neg = _binary_counts(y_true)
        assert pos is not None and neg is not None
        if pos == 0:
            out.append(("class_missing", "no positive rows"))
        if neg == 0:
            out.append(("class_missing", "no negative rows"))
        if min_samples.positives is not None and 0 < pos < min_samples.positives:
            out.append(("min_samples", f"positives {pos} < min_samples.positives {min_samples.positives}"))
        if min_samples.negatives is not None and 0 < neg < min_samples.negatives:
            out.append(("min_samples", f"negatives {neg} < min_samples.negatives {min_samples.negatives}"))
    elif kind == "multiclass":
        labels = class_labels(y_true, "labels")
        assert labels is not None
        if is_slice:
            if min_samples.positives is not None and n < min_samples.positives:
                out.append(("min_samples", f"rows {n} < min_samples.positives {min_samples.positives}"))
        elif n_classes is None:
            out.append(
                (
                    "evidence_missing",
                    "n_classes is required for multiclass metrics (the class set is not inferred from "
                    "the observed labels)",
                )
            )
        else:
            outside = sorted({int(v) for v in labels if not 0 <= v < n_classes})
            if outside:
                raise GateError(
                    f"labels {outside[:10]} are outside 0..{n_classes - 1} (n_classes={n_classes})"
                )
            classes = np.arange(n_classes)
            counts = {int(c): int(np.sum(labels == c)) for c in classes}
            missing = [c for c, k in counts.items() if k == 0]
            if missing:
                out.append(("class_missing", f"classes {missing} have no rows"))
            low = {c: k for c, k in counts.items() if 0 < k < (min_samples.positives or 0)}
            if low:
                out.append(
                    (
                        "min_samples",
                        f"classes {sorted(low)} have fewer rows than min_samples.positives "
                        f"{min_samples.positives} (smallest {min(low.values())})",
                    )
                )
    if min_samples.subjects is not None:
        if kind == "ranking":
            subjects = sum(1 for rel in y_true if rel is not None and len(rel) > 0)
            what = "subjects with relevant items"
        elif clusters is not None:
            subjects = len(np.unique(np.asarray(clusters)))
            what = "distinct clusters"
        else:
            subjects = n
            what = "rows"
        if subjects < min_samples.subjects:
            out.append(("min_samples", f"{what} {subjects} < min_samples.subjects {min_samples.subjects}"))
    if min_samples.time_blocks is not None:
        if blocks is None:
            out.append(("evidence_missing", "time-block ids are needed for min_samples.time_blocks"))
        else:
            u = len(np.unique(np.asarray(blocks)))
            if u < min_samples.time_blocks:
                out.append(
                    ("min_samples", f"time blocks {u} < min_samples.time_blocks {min_samples.time_blocks}")
                )
    return out


# ---------------------------------------------------------------- estimates


def _binary_counts(y_true: np.ndarray) -> tuple[int | None, int | None]:
    raw = np.asarray(y_true)
    labels = class_labels(raw[:, 0] if raw.ndim == 2 else raw, "binary labels")
    if labels is None:
        return None, None
    pos = int(np.sum(labels == 1))
    return pos, len(labels) - pos


def _estimate(iv: Interval, n: int, kind: TaskKind, y_true: np.ndarray) -> Estimate:
    pos, neg = _binary_counts(y_true) if kind == "binary" else (None, None)
    return Estimate(iv.value, iv.low, iv.high, n=n, n_positive=pos, n_negative=neg, method=iv.method)


def _shift(iv: Interval, floor: float, direction: str) -> Interval:
    """Candidate interval relative to the floor, oriented so that positive = better than the floor."""

    def f(x: float | None, sign: float) -> float | None:
        return None if x is None else sign * (x - floor)

    if direction == "maximize":
        low, high = f(iv.low, 1.0), f(iv.high, 1.0)
    else:
        low, high = f(iv.high, -1.0), f(iv.low, -1.0)
    return Interval(
        f(iv.value, 1.0 if direction == "maximize" else -1.0),
        low,
        high,
        iv.level,
        iv.method,
        iv.resamples,
        iv.undefined,
        iv.se,
        iv.reason,
    )


NA = Estimate(None, method="not_applicable")


# ---------------------------------------------------------------- gate


@dataclass
class _Acc:
    blocking: list[str] = field(default_factory=list)
    decision: list[str] = field(default_factory=list)
    slice_msgs: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    comparisons: list[Comparison] = field(default_factory=list)
    slices: dict[str, Verdict] = field(default_factory=dict)
    primary: Verdict = "inconclusive"

    def decide(self, verdict: Verdict, reason: str) -> None:
        self.primary = verdict
        self.decision.append(reason)


def evaluate_gate(
    contract: EvaluationContract,
    inputs: GateInputs,
    *,
    metric_params: Mapping[str, Mapping[str, float]] | None = None,
    candidate_params: Mapping[str, Mapping[str, float]] | None = None,
    baseline_params: Mapping[str, Mapping[str, float]] | None = None,
    seed: int = 0,
    max_ci_width: float | None = None,
    slice_metric: str | None = None,
    block_length: int | None = None,
    max_undefined_fraction: float = DEFAULT_MAX_UNDEFINED_FRACTION,
) -> GateResult:
    """Decide pass / fail / inconclusive for a candidate on dev predictions.

    The width of the deciding interval (the candidate CI for an initial baseline, the delta CI for
    an update) is limited by `contract.ci.max_width` when it is set (an `Unknown` value is a pending
    threshold); only when the contract leaves it unset (None) is the `max_ci_width` argument used
    (None = no width limit). For multiclass cases the primary metric's `n_classes` parameter is
    required evidence: without it the gate is inconclusive rather than inferring the classes.

    `metric_params` apply to both models; `candidate_params` / `baseline_params` override them per
    model for values frozen into each model (e.g. `{"recall_at_alert_rate": {"threshold": t}}`, the
    dev-chosen cut in the candidate's inference config), so no cut is re-derived on the evaluated rows."""
    metric = check_metric(contract.primary_metric, contract.case)
    for spec in contract.secondary_metrics:
        check_metric(spec, contract.case)
    kind = CASE_KIND[contract.case]
    params = _Params.of(metric_params, candidate_params, baseline_params)
    n = _rows(inputs)
    mode: Mode = "initial" if inputs.baseline is None else "update"
    missing = params.missing(metric, update=mode == "update")
    if missing:
        raise GateError(f"primary metric {metric.name!r} needs parameters {missing}")
    acc = _Acc()

    pending = pending_thresholds(contract, mode)
    acc.blocking += pending
    n_classes = n_classes_from(params.cand(metric.name))
    width_limit = _width_limit(contract, max_ci_width)
    for code, detail in sample_problems(
        kind,
        inputs.y_true,
        contract.min_samples,
        clusters=inputs.clusters,
        blocks=inputs.blocks,
        n_classes=n_classes,
    ):
        acc.blocking.append(f"{code}: {detail}")
    if n == 0:
        return GateResult("inconclusive", tuple(acc.blocking))

    sampler, why = sampler_for(contract.ci, n, inputs.clusters, inputs.blocks, block_length)
    truth = truth_for(metric, inputs.y_true, inputs.days)
    if why is not None:
        acc.blocking.append(f"evidence_missing: {why}")
    if truth is None:
        acc.blocking.append(f"evidence_missing: {metric.name} needs day ids")
    if sampler is not None and truth is not None:
        _primary(
            contract,
            metric,
            kind,
            inputs,
            truth,
            sampler,
            params,
            seed,
            width_limit,
            max_undefined_fraction,
            decide=not pending,
            acc=acc,
        )
        _secondaries(contract, kind, inputs, sampler, params, seed, max_undefined_fraction, acc)
        if mode == "update":
            _slices(
                contract,
                kind,
                inputs,
                params,
                seed,
                block_length,
                slice_metric,
                max_undefined_fraction,
                decide=not pending,
                acc=acc,
            )
    verdict = _combine(acc, contract)
    if acc.blocking:
        # no decision is reported when the evidence cannot support one (estimates stay in comparisons)
        acc.decision.clear()
        acc.slice_msgs[:] = [
            m for m in acc.slice_msgs if m.startswith(("slice_too_small:", "slice_undefined:"))
        ]
        acc.slices = dict.fromkeys(acc.slices, "inconclusive")
    reasons = (*acc.blocking, *acc.decision, *acc.slice_msgs, *acc.notes)
    return GateResult(
        verdict,
        reasons or ("no_clear_difference: no decision rule applied",),
        tuple(acc.comparisons),
        dict(acc.slices),
    )


@dataclass(frozen=True)
class _Params:
    """Metric parameters: shared ones, overridden per model (each model's own frozen threshold)."""

    common: dict[str, dict[str, float]]
    candidate: dict[str, dict[str, float]]
    baseline: dict[str, dict[str, float]]

    @staticmethod
    def of(*maps: Mapping[str, Mapping[str, float]] | None) -> _Params:
        common, cand, base = ({k: dict(v) for k, v in (m or {}).items()} for m in maps)
        return _Params(common, cand, base)

    def cand(self, name: str) -> dict[str, float]:
        return {**self.common.get(name, {}), **self.candidate.get(name, {})}

    def base(self, name: str) -> dict[str, float]:
        return {**self.common.get(name, {}), **self.baseline.get(name, {})}

    def missing(self, metric: MetricDef, *, update: bool) -> list[str]:
        have = set(self.cand(metric.name))
        if update:
            have &= set(self.base(metric.name))
        return [x for x in metric.required_params if x not in have]


def _alert_rate_notes(metric: MetricDef, inputs: GateInputs, params: _Params, acc: _Acc) -> None:
    """Report the observed alert rate of each model's frozen cut next to the cap (not gated)."""
    if metric.name != "recall_at_alert_rate":
        return
    models = [("candidate", inputs.candidate, params.cand(metric.name))]
    if inputs.baseline is not None:
        models.append(("baseline", inputs.baseline, params.base(metric.name)))
    for who, pred, prm in models:
        cap = prm.get("alert_rate")
        if "threshold" not in prm:
            acc.notes.append(
                f"note: {metric.name} for the {who} re-picks the top floor(alert_rate*n) rows "
                "(dev exploration only); acceptance must use the candidate's frozen threshold"
            )
            continue
        rate = observed_alert_rate(pred, prm["threshold"])
        over = rate is not None and cap is not None and rate > cap
        acc.notes.append(
            f"note: {metric.name} {who} frozen threshold {_fmt(prm['threshold'])} alerts "
            f"{_fmt(rate)} of rows (alert_rate cap {_fmt(cap)}{', over the cap' if over else ''})"
        )


def n_classes_from(params: Mapping[str, float]) -> int | None:
    if "n_classes" not in params:
        return None
    value = params["n_classes"]
    if not math.isfinite(value) or value < 1 or value != int(value):
        raise GateError(f"n_classes must be a positive whole number, got {value!r}")
    return int(value)


def _width_limit(contract: EvaluationContract, argument: float | None) -> float | None:
    """`contract.ci.max_width` wins when set; Unknown is reported by `pending_thresholds`."""
    field_value = contract.ci.max_width
    if isinstance(field_value, Unknown):
        return None
    if field_value is not None:
        return float(field_value)
    return argument


def _combine(acc: _Acc, contract: EvaluationContract) -> Verdict:
    if acc.blocking:
        return "inconclusive"
    required = {s.name for s in contract.slices if s.required}
    slice_verdicts = [v for name, v in acc.slices.items() if name in required]
    if acc.primary == "fail" or "fail" in slice_verdicts:
        return "fail"
    if any(v != "pass" for v in slice_verdicts):
        return "inconclusive"
    return acc.primary


def _primary(
    contract: EvaluationContract,
    metric: MetricDef,
    kind: TaskKind,
    inputs: GateInputs,
    truth: np.ndarray,
    sampler: Sampler,
    params: _Params,
    seed: int,
    max_ci_width: float | None,
    max_undefined_fraction: float,
    *,
    decide: bool,
    acc: _Acc,
) -> None:
    ci = contract.ci
    n = len(truth)
    direction = metric.direction
    p = params.cand(metric.name)
    _alert_rate_notes(metric, inputs, params, acc)
    if inputs.baseline is None:
        iv = metric_interval(
            metric.fn,
            truth,
            inputs.candidate,
            sampler=sampler,
            resamples=ci.resamples,
            level=ci.level,
            seed=seed,
            params=p,
            max_undefined_fraction=max_undefined_fraction,
        )
        floor = contract.absolute_floor
        if isinstance(floor, Unknown):
            ref, delta = (
                Estimate(None, method="absolute_floor_pending"),
                Estimate(None, method="absolute_floor_pending"),
            )
            rel = None
        else:
            rel = _shift(iv, float(floor), direction)
            ref = Estimate(float(floor), n=n, method="absolute_floor")
            delta = _estimate(rel, n, kind, inputs.y_true)
        acc.comparisons.append(
            Comparison(metric.name, direction, _estimate(iv, n, kind, inputs.y_true), ref, delta)
        )
        if not iv.ok:
            acc.blocking.append(f"metric_undefined: {metric.name}: {iv.reason}")
            return
        if max_ci_width is not None and iv.width is not None and iv.width > max_ci_width:
            acc.blocking.append(
                f"ci_too_wide: {metric.name} CI width {_fmt(iv.width)} > max_ci_width {_fmt(max_ci_width)}"
            )
            return
        if not decide or rel is None or isinstance(floor, Unknown):
            return
        bound = "lower" if direction == "maximize" else "upper"
        assert rel.low is not None and rel.high is not None
        if rel.low >= 0:
            acc.decide(
                "pass",
                f"floor_met: {metric.name} CI {_ci(iv)} {bound} bound meets "
                f"absolute_floor {_fmt(float(floor))}",
            )
        elif rel.high < 0:
            acc.decide(
                "fail",
                f"below_floor: {metric.name} CI {_ci(iv)} is entirely worse than "
                f"absolute_floor {_fmt(float(floor))}",
            )
        else:
            acc.decide(
                "inconclusive",
                f"floor_uncertain: {metric.name} CI {_ci(iv)} contains absolute_floor {_fmt(float(floor))}",
            )
        return

    pi = paired_interval(
        metric.fn,
        truth,
        inputs.candidate,
        inputs.baseline,
        direction=direction,
        sampler=sampler,
        resamples=ci.resamples,
        level=ci.level,
        seed=seed,
        params=p,
        baseline_params=params.base(metric.name),
        max_undefined_fraction=max_undefined_fraction,
    )
    acc.comparisons.append(_comparison(metric, kind, pi, n, inputs.y_true))
    bad = [
        (who, iv)
        for who, iv in (("candidate", pi.candidate), ("baseline", pi.baseline), ("delta", pi.delta))
        if not iv.ok
    ]
    if bad:
        for who, iv in bad:
            acc.blocking.append(f"metric_undefined: {metric.name} ({who}): {iv.reason}")
        return
    d = pi.delta
    if max_ci_width is not None and d.width is not None and d.width > max_ci_width:
        acc.blocking.append(
            f"ci_too_wide: {metric.name} delta CI width {_fmt(d.width)} > max_ci_width {_fmt(max_ci_width)}"
        )
        return
    mi, margin = contract.min_improvement, contract.non_inferiority_margin
    if not decide or isinstance(mi, Unknown) or isinstance(margin, Unknown):
        return
    assert d.low is not None and d.high is not None
    if d.low > mi:
        acc.decide(
            "pass", f"improved: {metric.name} delta CI {_ci(d)} lower bound > min_improvement {_fmt(mi)}"
        )
    elif d.high < -margin:
        acc.decide(
            "fail",
            f"regressed: {metric.name} delta CI {_ci(d)} upper bound "
            f"< -non_inferiority_margin {_fmt(margin)}",
        )
    else:
        acc.decide(
            "inconclusive",
            f"no_clear_difference: {metric.name} delta CI {_ci(d)} is neither above "
            f"min_improvement {_fmt(mi)} nor below -non_inferiority_margin {_fmt(margin)}",
        )


def _comparison(
    metric: MetricDef, kind: TaskKind, pi: PairedInterval, n: int, y_true: np.ndarray
) -> Comparison:
    return Comparison(
        metric.name,
        metric.direction,
        _estimate(pi.candidate, n, kind, y_true),
        _estimate(pi.baseline, n, kind, y_true),
        _estimate(pi.delta, n, kind, y_true),
    )


def _secondaries(
    contract: EvaluationContract,
    kind: TaskKind,
    inputs: GateInputs,
    sampler: Sampler,
    params: _Params,
    seed: int,
    max_undefined_fraction: float,
    acc: _Acc,
) -> None:
    ci = contract.ci
    for spec in contract.secondary_metrics:
        metric = get_metric(spec.name)
        p = params.cand(metric.name)
        missing = params.missing(metric, update=inputs.baseline is not None)
        if missing:
            acc.notes.append(f"secondary_skipped: {metric.name} needs parameters {missing} (reported only)")
            continue
        truth = truth_for(metric, inputs.y_true, inputs.days)
        if truth is None:
            acc.notes.append(f"secondary_skipped: {metric.name} needs day ids (reported only)")
            continue
        _alert_rate_notes(metric, inputs, params, acc)
        n = len(truth)
        if inputs.baseline is None:
            iv = metric_interval(
                metric.fn,
                truth,
                inputs.candidate,
                sampler=sampler,
                resamples=ci.resamples,
                level=ci.level,
                seed=seed,
                params=p,
                max_undefined_fraction=max_undefined_fraction,
            )
            acc.comparisons.append(
                Comparison(metric.name, metric.direction, _estimate(iv, n, kind, inputs.y_true), NA, NA)
            )
        else:
            pi = paired_interval(
                metric.fn,
                truth,
                inputs.candidate,
                inputs.baseline,
                direction=metric.direction,
                sampler=sampler,
                resamples=ci.resamples,
                level=ci.level,
                seed=seed,
                params=p,
                baseline_params=params.base(metric.name),
                max_undefined_fraction=max_undefined_fraction,
            )
            acc.comparisons.append(_comparison(metric, kind, pi, n, inputs.y_true))


def _slice_level(ci: CISpec, n_slices: int) -> float:
    return 1.0 - (1.0 - ci.level) / max(n_slices, 1)


def _slices(
    contract: EvaluationContract,
    kind: TaskKind,
    inputs: GateInputs,
    params: _Params,
    seed: int,
    block_length: int | None,
    slice_metric: str | None,
    max_undefined_fraction: float,
    *,
    decide: bool,
    acc: _Acc,
) -> None:
    if not contract.slices:
        return
    assert inputs.baseline is not None
    metric = slice_metric_for(contract, slice_metric)
    p = (params.cand(metric.name), params.base(metric.name))
    if params.missing(metric, update=True):
        raise GateError(f"slice metric {metric.name!r} needs parameters {list(metric.required_params)}")
    level = _slice_level(contract.ci, len(contract.slices))
    for spec in contract.slices:
        verdict, msg = _one_slice(
            spec,
            contract,
            metric,
            kind,
            inputs,
            p,
            seed,
            block_length,
            level,
            max_undefined_fraction,
            decide=decide,
        )
        acc.slices[spec.name] = verdict
        if msg is None:
            continue
        if not spec.required:
            acc.notes.append(f"note: (slice not required) {msg}")
        elif msg.startswith("evidence_missing:"):
            acc.blocking.append(msg)
        else:
            acc.slice_msgs.append(msg)


def _one_slice(
    spec: SliceSpec,
    contract: EvaluationContract,
    metric: MetricDef,
    kind: TaskKind,
    inputs: GateInputs,
    params: tuple[dict[str, float], dict[str, float]],
    seed: int,
    block_length: int | None,
    level: float,
    max_undefined_fraction: float,
    *,
    decide: bool,
) -> tuple[Verdict, str | None]:
    assert inputs.baseline is not None
    mask = inputs.slices.get(spec.name)
    if mask is None:
        return "inconclusive", f"evidence_missing: slice {spec.name!r} mask not provided"
    m = np.asarray(mask)

    def sub(a: np.ndarray | None) -> np.ndarray | None:
        return None if a is None else np.asarray(a)[m]

    y = inputs.y_true[m]
    problems = sample_problems(
        kind,
        y,
        spec.min_samples or contract.min_samples,
        clusters=sub(inputs.clusters),
        blocks=sub(inputs.blocks),
        is_slice=True,
    )
    if problems:
        return "inconclusive", f"slice_too_small: slice {spec.name!r}: " + "; ".join(d for _c, d in problems)
    truth = truth_for(metric, y, sub(inputs.days))
    sampler, why = sampler_for(contract.ci, len(y), sub(inputs.clusters), sub(inputs.blocks), block_length)
    if truth is None or sampler is None:
        return "inconclusive", f"evidence_missing: slice {spec.name!r}: {why or 'day ids missing'}"
    cand, base = inputs.candidate[m], inputs.baseline[m]
    pi = paired_interval(
        metric.fn,
        truth,
        cand,
        base,
        direction=metric.direction,
        sampler=sampler,
        resamples=contract.ci.resamples,
        level=level,
        seed=seed,
        label=f"slice:{spec.name}",
        params=params[0],
        baseline_params=params[1],
        max_undefined_fraction=max_undefined_fraction,
    )
    d = pi.delta
    if not d.ok:
        return "inconclusive", f"slice_undefined: slice {spec.name!r} {metric.name}: {d.reason}"
    margin = spec.non_inferiority_margin
    if not decide or margin is None or isinstance(margin, Unknown):  # None: report-only slice (ADR-0026)
        return "inconclusive", None
    assert d.low is not None and d.high is not None
    if d.high < -margin:
        return "fail", (
            f"slice_regression: slice {spec.name!r} {metric.name} delta CI {_ci(d)} upper bound "
            f"< -non_inferiority_margin {_fmt(margin)}"
        )
    if d.low > -margin:
        return "pass", None
    return "inconclusive", (
        f"slice_inconclusive: slice {spec.name!r} {metric.name} delta CI {_ci(d)} "
        f"contains -non_inferiority_margin {_fmt(margin)}"
    )
