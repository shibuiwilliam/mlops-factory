"""The six drift signals and the check that combines them into a `DriftReport` (O02).

Rules (docs/design/12-drift-detection.md, ADR-0019):

- **quality** first. Per monitored input: the field is present (schema), its present values are numbers
  (numeric fields), the missing rate does not exceed the baseline's by more than
  `quality.max_missing_rate_increase`, the share of values outside the known categories does not exceed
  the field's `max_unknown_rate` (0 for a closed set), and the share outside a declared `valid_range`
  does not exceed `quality.max_out_of_range_rate`. The share of online `rejected` records, or of a
  batch job's failed rows, is compared with `quality.max_rejected_rate`. A field that fails, or whose
  quality cannot be decided (a limit unknown; `quality_monitored: false` opts a field out), gets no
  decided drift verdict in that window.
- While quality fails, or a monitored field's quality is undecided, the **prediction**, **label_prior**
  and **concept** results of the window are withheld (`inconclusive`, statistics kept): their changes
  may come from the broken inputs. A failed quality signal makes the report `quality_failure` (X13).
- **input** / **prediction**: per numeric field PSI on the baseline's fixed bins and KS against the
  baseline's quantile sketch; per categorical field Jensen–Shannon distance and a chi-square test, with
  unseen categories (below the quality limit) pooled into one extra bucket. The p-values of the tested
  fields of one signal are adjusted together (`multiplicity`, Holm by default). A field drifts only if its
  adjusted p-value is below `alpha` **and** its effect (PSI or JS) exceeds the threshold.
- **label_prior**: the same tests on the matured labels against the reference label distribution.
- **concept**: the primary metric on the mature cohort vs the reference cohort; independent bootstrap
  replicates give a CI of the oriented delta (positive = better). drift if the whole CI lies below
  `-max_degradation`, no_drift if it lies above, inconclusive otherwise. Immature labels never count.
- **operational**: error rate and p95 latency of online records (a batch job has none: its failed rows
  are rejected inputs, a quality signal).

Any needed threshold or minimum that is `unknown`, a window or cohort below its minimum count, an
untestable field, or a missing reference makes the verdict `inconclusive` (statistics are still
reported). A signal is `drift` if one of its fields drifts; `no_drift` only when every testable field
was tested and none drifts.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from mlops_factory.evaluation.bootstrap import RowSampler, replicate, rng_for, summarize
from mlops_factory.evaluation.metrics import MetricParamError, get_metric
from mlops_factory.monitoring.drift.baseline import (
    Baseline,
    CategoricalProfile,
    NumericProfile,
    Population,
    categorical_column,
)
from mlops_factory.monitoring.drift.config import DriftThresholds, FeatureSpec, MonitoringConfig, known
from mlops_factory.monitoring.drift.report import (
    DRIFT_KINDS,
    Diagnosis,
    DriftReport,
    DriftVerdict,
    FieldResult,
    LabelRef,
    ReportVerdict,
    SignalKind,
    SignalResult,
    Statistic,
    StatValue,
    WindowRef,
    WindowSourceRef,
    assert_aggregate_only,
)
from mlops_factory.monitoring.drift.stats import (
    CDF,
    Multiplicity,
    QuantileSketch,
    adjust_pvalues,
    bin_counts,
    chi2_contingency,
    js_distance,
    ks_against_cdf,
    ks_pvalue,
    mixture_cdf,
    psi,
)
from mlops_factory.monitoring.drift.windows import VERIFIED_SPLITS, WINDOW_SPLITS, LabelCohort, Window

NOT_IMPLEMENTED = "drift statistics for {kind} fields are not implemented for this case (O03)"


def _r(x: float | None, digits: int = 6) -> float | None:
    if x is None or not math.isfinite(x):
        return None
    return round(float(x), digits)


def _cnt(v: int) -> str:
    return str(int(v))


# ---------------------------------------------------------------- reference selection


@dataclass(frozen=True)
class _Reference:
    """The reference of one field for one window: global, or the seasons the window contains."""

    parts: tuple[tuple[float, NumericProfile | CategoricalProfile], ...]
    problem: str | None = None


def _reference(
    key: str,
    population: Population | None,
    seasonal: Mapping[str, Population],
    seasons: np.ndarray | None,
) -> _Reference:
    if population is None or key not in population.fields:
        return _Reference((), "no reference profile for this field")
    if not seasonal or seasons is None:
        return _Reference(((1.0, population.fields[key]),))
    labels = [s for s in seasons if s is not None]
    if not labels:
        return _Reference((), "the window carries no season values")
    values, counts = np.unique(np.asarray(labels, dtype=object), return_counts=True)
    parts: list[tuple[float, NumericProfile | CategoricalProfile]] = []
    missing = 0
    for value, count in zip(values, counts, strict=True):
        pop = seasonal.get(str(value))
        prof = pop.fields.get(key) if pop is not None else None
        if prof is None or prof.n == 0:
            missing += 1
            continue
        parts.append((float(count), prof))
    if missing:
        return _Reference((), f"{missing} season(s) of the window have no reference")
    return _Reference(tuple(parts))


# ---------------------------------------------------------------- per-field tests


@dataclass
class _Tested:
    result: FieldResult
    p_value: float | None
    effect: float | None
    effect_name: str


def _numeric_test(key: str, x: np.ndarray, ref: _Reference, min_rows: int | None) -> _Tested:
    xs = x[np.isfinite(x)]
    if ref.problem is not None:
        return _Tested(
            FieldResult(
                field=key, kind="numeric", verdict="inconclusive", n_current=int(xs.size), reason=ref.problem
            ),
            None,
            None,
            "psi",
        )
    profs: list[tuple[float, NumericProfile]] = []
    for w, prof in ref.parts:
        if not isinstance(prof, NumericProfile):
            raise ValueError(f"{key}: the reference profile is not numeric")
        if prof.n > 0:
            profs.append((w, prof))
    edges = profs[0][1].edges if profs else []
    total_w = sum(w for w, _ in profs) or 1.0
    expected = np.zeros(len(edges) + 1)
    cdfs: list[tuple[float, CDF]] = []
    n_ref = 0
    for w, prof in profs:
        counts = np.asarray(prof.counts, dtype=float)
        expected += (w / total_w) * counts / max(counts.sum(), 1.0)
        cdfs.append((w, QuantileSketch(tuple(prof.quantiles)).cdf))
        n_ref += prof.n
    if xs.size == 0 or n_ref == 0:
        return _Tested(
            FieldResult(
                field=key,
                kind="numeric",
                verdict="inconclusive",
                n_reference=n_ref,
                n_current=int(xs.size),
                reason="no finite values in the window" if xs.size == 0 else "empty reference",
            ),
            None,
            None,
            "psi",
        )
    actual = bin_counts(xs, edges).astype(float)
    value_psi = psi(expected, actual)
    d = ks_against_cdf(mixture_cdf(cdfs), xs)
    p = ks_pvalue(d, n_ref, int(xs.size))
    small = min_rows is not None and xs.size < min_rows
    res = FieldResult(
        field=key,
        kind="numeric",
        verdict="inconclusive",
        n_reference=n_ref,
        n_current=int(xs.size),
        stats=[
            StatValue(name="psi", value=_r(value_psi)),
            StatValue(name="ks", value=_r(d), p_value=_r(p, 9)),
        ],
        reason=f"fewer than the minimum {_cnt(min_rows)} values" if small and min_rows else None,
    )
    return _Tested(res, None if small else p, value_psi, "psi")


def _categorical_counts(values: np.ndarray, known_categories: Sequence[str]) -> tuple[np.ndarray, int, int]:
    """(counts per known category, unseen count, missing count)."""
    index = {c: i for i, c in enumerate(known_categories)}
    counts = np.zeros(len(known_categories))
    unseen = missing = 0
    for v in values:
        if v is None:
            missing += 1
        elif v in index:
            counts[index[v]] += 1
        else:
            unseen += 1
    return counts, unseen, missing


def _categorical_test(key: str, values: np.ndarray, ref: _Reference, min_rows: int | None) -> _Tested:
    if ref.problem is not None:
        n = int(sum(v is not None for v in values))
        return _Tested(
            FieldResult(
                field=key, kind="categorical", verdict="inconclusive", n_current=n, reason=ref.problem
            ),
            None,
            None,
            "js",
        )
    cats = sorted({c for _, p in ref.parts if isinstance(p, CategoricalProfile) for c in p.counts})
    total_w = sum(w for w, _ in ref.parts)
    ref_frac = np.zeros(len(cats) + 1)
    n_ref = 0
    for w, p in ref.parts:
        assert isinstance(p, CategoricalProfile)
        c = np.array([p.counts.get(k, 0) for k in cats] + [0], dtype=float)
        ref_frac += (w / total_w) * c / max(c.sum(), 1.0)
        n_ref += p.n
    counts, unseen, _ = _categorical_counts(values, cats)
    cur = np.r_[counts, unseen]
    n_cur = int(cur.sum())
    if n_cur == 0 or n_ref == 0:
        return _Tested(
            FieldResult(
                field=key,
                kind="categorical",
                verdict="inconclusive",
                n_reference=n_ref,
                n_current=n_cur,
                reason="no values in the window" if n_cur == 0 else "empty reference",
            ),
            None,
            None,
            "js",
        )
    js = js_distance(ref_frac, cur)
    chi = chi2_contingency(list(ref_frac * n_ref), list(cur))
    small = min_rows is not None and n_cur < min_rows
    res = FieldResult(
        field=key,
        kind="categorical",
        verdict="inconclusive",
        n_reference=n_ref,
        n_current=n_cur,
        stats=[
            StatValue(name="js", value=_r(js)),
            StatValue(name="chi2", value=_r(chi.statistic), p_value=_r(chi.p_value, 9)),
            StatValue(name="unknown_rate", value=_r(unseen / n_cur)),
        ],
        reason=f"fewer than the minimum {_cnt(min_rows)} values" if small and min_rows else None,
    )
    return _Tested(res, None if small else chi.p_value, js, "js")


def _decide_family(
    tested: list[_Tested],
    thresholds: DriftThresholds,
    method: Multiplicity,
    *,
    blocked: str | None = None,
) -> tuple[list[FieldResult], list[str]]:
    """Multiplicity control across the tested fields, then the per-field verdicts.

    `blocked` (e.g. the minimum window size is unknown) keeps every verdict inconclusive."""
    alpha = known(thresholds.alpha)
    limits = {"psi": known(thresholds.psi), "js": known(thresholds.js)}
    testable = [t for t in tested if t.p_value is not None]
    adjusted = adjust_pvalues([t.p_value for t in testable if t.p_value is not None], method)  # type: ignore[arg-type]
    adj_by_id = {id(t): a for t, a in zip(testable, adjusted, strict=True)}
    out: list[FieldResult] = []
    reasons: list[str] = []
    unknown_used = False
    for t in tested:
        res = t.result
        if t.p_value is None:
            out.append(res)
            continue
        p_adj = adj_by_id[id(t)]
        limit = limits[t.effect_name]
        stats = [
            s.model_copy(
                update={
                    "p_adjusted": _r(p_adj, 9) if s.p_value is not None else None,
                    "threshold": (
                        alpha if s.p_value is not None else (limit if s.name == t.effect_name else None)
                    ),
                }
            )
            for s in res.stats
        ]
        if alpha is None or limit is None or blocked is not None:
            unknown_used |= alpha is None or limit is None
            reason = (
                blocked if alpha is not None and limit is not None else "threshold unknown (not calibrated)"
            )
            out.append(res.model_copy(update={"stats": stats, "reason": reason}))
            continue
        assert t.effect is not None
        # compared as reported (rounded), so the verdict can be re-derived from the report alone
        effect = _r(t.effect)
        drift = p_adj < alpha and effect is not None and effect > limit
        out.append(res.model_copy(update={"stats": stats, "verdict": "drift" if drift else "no_drift"}))
    if unknown_used:
        reasons.append(
            "thresholds unknown (not calibrated): verdicts are inconclusive until calibrated or decided"
        )
    return out, reasons


def _family_verdict(fields: list[FieldResult], tested_count: int) -> DriftVerdict:
    if any(f.verdict == "drift" for f in fields):
        return "drift"
    if tested_count == 0 or any(f.verdict == "inconclusive" for f in fields):
        return "inconclusive"
    return "no_drift"


# ---------------------------------------------------------------- quality


def _rate(num: int, den: int) -> float | None:
    return None if den <= 0 else num / den


@dataclass(frozen=True)
class QualityResult:
    signal: SignalResult
    failed: frozenset[str]
    """Input keys that failed a quality check in this window."""
    undecided: frozenset[str]
    """Monitored input keys whose quality could not be decided (a limit is unknown, no records)."""

    @property
    def records_ok(self) -> bool:
        return self.signal.verdict == "ok"


def quality_signal(window: Window, baseline: Baseline, config: MonitoringConfig) -> QualityResult:
    """Quality and schema of the window's inputs, and the share of rejected records / failed rows."""
    q = config.quality
    failed_keys: set[str] = set()
    undecided: set[str] = set()
    fields: list[FieldResult] = []
    unknown_limits = False
    for spec in config.inputs:
        key = spec.key
        if (
            spec.kind not in ("numeric", "categorical")
            or key in window.unrecorded
            or not spec.quality_monitored
        ):
            continue
        stats: list[StatValue] = []
        fails: list[str] = []
        unknown_here = False
        if key not in window.columns:
            fields.append(
                FieldResult(
                    field=key,
                    kind=spec.kind,
                    verdict="failed",
                    n_current=0,
                    stats=[StatValue(name="present", value=0.0)],
                    reason="schema: the field is missing from the window",
                )
            )
            failed_keys.add(key)
            continue
        n = window.input_rows
        ref = baseline.inputs.fields.get(key)
        if spec.kind == "numeric":
            x = window.numeric.get(key, np.array([]))
            invalid = int(window.invalid.get(key, 0))
            missing = int(np.sum(~np.isfinite(x))) - invalid
            stats.append(StatValue(name="invalid_rate", value=_r(_rate(invalid, n)), threshold=0.0))
            if invalid:
                fails.append("schema: present values that are not numbers")
            if spec.valid_range is not None:
                xs = x[np.isfinite(x)]
                lo, hi = spec.valid_range
                oor = _rate(int(np.sum((xs < lo) | (xs > hi))), int(xs.size))
                limit = known(q.max_out_of_range_rate)
                stats.append(StatValue(name="out_of_range_rate", value=_r(oor), threshold=limit))
                if limit is None:
                    unknown_here = True
                elif oor is not None and oor > limit:
                    fails.append("values outside the declared range (unit or scale error)")
        else:
            vals = window.categorical.get(key, np.array([], dtype=object))
            missing = int(sum(v is None for v in vals))
            present = len(vals) - missing
            cats = list(ref.counts) if isinstance(ref, CategoricalProfile) else list(spec.categories or [])
            if spec.categories is not None:
                cats = list(spec.categories)
            _, unseen, _ = _categorical_counts(vals, cats)
            unk = _rate(unseen, present)
            limit = (
                known(spec.max_unknown_rate)
                if spec.max_unknown_rate is not None
                else known(q.max_unknown_rate)
            )
            stats.append(StatValue(name="unknown_rate", value=_r(unk), threshold=limit))
            if limit is None:
                unknown_here = True
            elif unk is not None and unk > limit:
                fails.append("unknown categories above the tolerated rate")
        base_missing = None
        if ref is not None and (ref.n + ref.missing) > 0:
            base_missing = ref.missing / (ref.n + ref.missing)
        miss = _rate(missing, n)
        inc = None if miss is None or base_missing is None else max(0.0, miss - base_missing)
        limit_m = known(q.max_missing_rate_increase)
        stats.append(StatValue(name="missing_rate", value=_r(miss)))
        stats.append(StatValue(name="missing_rate_increase", value=_r(inc), threshold=limit_m))
        if limit_m is None:
            unknown_here = True
        elif inc is not None and inc > limit_m:
            fails.append("missing values above the baseline rate (burst)")
        if fails:
            failed_keys.add(key)
            verdict = "failed"
        elif unknown_here or n == 0:
            undecided.add(key)
            verdict = "inconclusive"
        else:
            verdict = "ok"
        unknown_limits |= unknown_here
        fields.append(
            FieldResult(
                field=key,
                kind=spec.kind,
                verdict=verdict,
                n_current=n,
                stats=stats,
                reason="; ".join(fails) if fails else ("limit unknown" if unknown_here else None),
            )
        )
    reasons: list[str] = []
    service_fail = False
    record_rate: tuple[Statistic, int] | None = None
    if window.source == "online" and window.rows:
        record_rate = ("rejected_rate", int(window.status.get("rejected", 0)))
    elif window.source == "batch" and window.rows and window.failed_rows is not None:
        record_rate = ("failed_row_rate", int(window.failed_rows))  # rows the predictor rejected
    if record_rate is not None:
        name, bad_records = record_rate
        rr = bad_records / window.rows
        limit_r = known(q.max_rejected_rate)
        bad = limit_r is not None and rr > limit_r
        fields.append(
            FieldResult(
                field="records",
                kind="service",
                verdict="failed" if bad else ("inconclusive" if limit_r is None else "ok"),
                n_current=window.rows,
                stats=[StatValue(name=name, value=_r(rr), threshold=limit_r)],
                reason="rejected (invalid) inputs above the tolerated rate" if bad else None,
            )
        )
        service_fail = bad
        unknown_limits |= limit_r is None
    if window.rows == 0:
        verdict = "inconclusive"
        reasons.append("no records in the window")
    elif not fields:
        verdict = "inconclusive"
        reasons.append("no monitored field of this source can be quality-checked here")
    elif failed_keys or service_fail:
        verdict = "failed"
        reasons.append(
            f"quality failure in {_cnt(len(failed_keys) + int(service_fail))} check group(s);"
            " the failing fields are excluded from drift tests (quality is not drift)"
        )
    elif unknown_limits or any(f.verdict == "inconclusive" for f in fields):
        verdict = "inconclusive"
        reasons.append("quality limits unknown for some checks")
    else:
        verdict = "ok"
        reasons.append("schema, missing values, categories and ranges within limits")
    if window.unrecorded:
        reasons.append("not recorded by this source: " + ",".join(sorted(window.unrecorded)))
    return QualityResult(
        SignalResult(kind="quality", verdict=verdict, n_current=window.rows, fields=fields, reasons=reasons),
        frozenset(failed_keys),
        frozenset(undecided),
    )


QUALITY_FAILED = "excluded: quality failure in this window (see the quality signal)"
QUALITY_UNDECIDED = (
    "quality limits unknown: this field's quality cannot be decided, so its drift is not decided"
)


def quality_exclusions(quality: QualityResult) -> tuple[dict[str, str], dict[str, str]]:
    """(`excluded`, `withheld`) for `input_signal`: failed fields are not tested; fields whose quality
    is undecided are tested but get no decided verdict."""
    return dict.fromkeys(quality.failed, QUALITY_FAILED), dict.fromkeys(quality.undecided, QUALITY_UNDECIDED)


def _withheld(signal: SignalResult, reason: str) -> SignalResult:
    """The signal with its statistics kept but no decided verdict (its inputs are not trustworthy)."""
    fields = [
        f.model_copy(update={"verdict": "inconclusive", "reason": reason})
        if f.verdict != "inconclusive"
        else f
        for f in signal.fields
    ]
    return signal.model_copy(
        update={"verdict": "inconclusive", "fields": fields, "reasons": [reason, *signal.reasons]}
    )


# ---------------------------------------------------------------- input / prediction


def _distribution_signal(
    kind: str,
    specs: Sequence[FeatureSpec],
    numeric: Mapping[str, np.ndarray],
    categorical: Mapping[str, np.ndarray],
    columns: frozenset[str],
    population: Population | None,
    seasonal: Mapping[str, Population],
    seasons: np.ndarray | None,
    n_current: int,
    config: MonitoringConfig,
    thresholds: DriftThresholds,
    excluded: Mapping[str, str],
    unrecorded: frozenset[str],
    withheld: Mapping[str, str] | None = None,
) -> SignalResult:
    """`excluded` fields are not tested at all (their data are broken); `withheld` fields are tested
    (statistics reported) but get no decided verdict (their quality could not be decided)."""
    withheld = withheld or {}
    min_rows = known(config.min_window_rows)
    min_rows_i = None if min_rows is None else int(min_rows)
    tested: list[_Tested] = []
    stub: list[FieldResult] = []
    for spec in specs:
        key = spec.key
        if key in unrecorded:
            continue
        if spec.kind not in ("numeric", "categorical"):
            stub.append(
                FieldResult(
                    field=key,
                    kind=spec.kind,
                    verdict="inconclusive",
                    n_current=n_current,
                    reason=NOT_IMPLEMENTED.format(kind=spec.kind),
                )
            )
            continue
        if key in excluded:
            stub.append(
                FieldResult(
                    field=key, kind=spec.kind, verdict="inconclusive", n_current=0, reason=excluded[key]
                )
            )
            continue
        if key not in columns:
            stub.append(
                FieldResult(
                    field=key,
                    kind=spec.kind,
                    verdict="inconclusive",
                    n_current=0,
                    reason="field not in the window",
                )
            )
            continue
        ref = _reference(key, population, seasonal, seasons)
        if spec.kind == "numeric":
            tested.append(_numeric_test(key, numeric[key], ref, min_rows_i))
        else:
            tested.append(_categorical_test(key, categorical[key], ref, min_rows_i))
    blocked = "minimum window size unknown (not calibrated)" if min_rows is None else None
    decided, reasons = _decide_family(tested, thresholds, config.multiplicity, blocked=blocked)
    decided = [
        f.model_copy(update={"verdict": "inconclusive", "reason": withheld[f.field]})
        if f.field in withheld
        else f
        for f in decided
    ]
    fields = decided + stub
    n_tested = sum(1 for t in tested if t.p_value is not None)
    verdict = _family_verdict(fields, n_tested)
    if blocked is not None:
        reasons.append(blocked)
    elif min_rows is not None and n_current < min_rows:
        reasons.append(f"window below the minimum of {_cnt(int(min_rows))} records")
    if verdict == "drift":
        reasons.insert(0, "drift in: " + ",".join(f.field for f in fields if f.verdict == "drift"))
    elif verdict == "no_drift":
        reasons.insert(0, f"no field drifts ({_cnt(n_tested)} tested, {config.multiplicity} adjusted)")
    if excluded:
        reasons.append("excluded after a quality failure: " + ",".join(sorted(excluded)))
    if unrecorded:
        reasons.append("not recorded by this source: " + ",".join(sorted(unrecorded)))
    if not reasons:
        reasons.append("inconclusive: no testable field")
    return SignalResult(
        kind=kind,  # type: ignore[arg-type]
        verdict=verdict,
        n_current=n_current,
        fields=fields,
        multiplicity=config.multiplicity,
        reasons=reasons,
    )


def input_signal(
    window: Window,
    baseline: Baseline,
    config: MonitoringConfig,
    *,
    excluded: Mapping[str, str] | None = None,
    withheld: Mapping[str, str] | None = None,
    seasonal: bool = True,
) -> SignalResult:
    use_seasons = seasonal and bool(baseline.seasonal_inputs)
    return _distribution_signal(
        "input",
        config.inputs,
        window.numeric,
        window.categorical,
        window.columns,
        baseline.inputs,
        baseline.seasonal_inputs if use_seasons else {},
        window.seasons if use_seasons else None,
        window.input_rows,
        config,
        config.input,
        excluded or {},
        window.unrecorded,
        withheld,
    )


def prediction_signal(
    window: Window, baseline: Baseline, config: MonitoringConfig, *, seasonal: bool = True
) -> SignalResult:
    if not config.outputs:
        return SignalResult(
            kind="prediction",
            verdict="inconclusive",
            n_current=window.scored_rows,
            reasons=["no output fields are declared for this case (O03)"],
        )
    use_seasons = seasonal and bool(baseline.seasonal_outputs)
    excluded = {k: "output values that are not numbers" for k, v in window.output_invalid.items() if v}
    return _distribution_signal(
        "prediction",
        config.outputs,
        window.outputs_numeric,
        window.outputs_categorical,
        window.output_columns,
        baseline.outputs,
        baseline.seasonal_outputs if use_seasons else {},
        window.output_seasons if use_seasons else None,
        window.scored_rows,
        config,
        config.prediction,
        excluded,
        frozenset(),
    )


# ---------------------------------------------------------------- labels


def _no_labels(kind: str, reason: str, cohort: LabelCohort | None) -> SignalResult:
    reasons = [reason]
    if cohort is not None and cohort.immature:
        reasons.append(f"{_cnt(cohort.immature)} immature label(s) excluded")
    return SignalResult(
        kind=kind,  # type: ignore[arg-type]
        verdict="inconclusive",
        n_current=0 if cohort is None else cohort.mature,
        reasons=reasons,
    )


def label_prior_signal(
    cohort: LabelCohort | None, baseline: Baseline, config: MonitoringConfig
) -> SignalResult:
    if cohort is None:
        return _no_labels("label_prior", "no label cohort for this window", None)
    spec = config.label
    if spec is not None and spec.kind not in ("numeric", "categorical"):
        return _no_labels("label_prior", NOT_IMPLEMENTED.format(kind=spec.kind), cohort)
    if spec is None or baseline.labels is None or spec.key not in baseline.labels.fields:
        return _no_labels("label_prior", "no reference label distribution", cohort)
    min_labels = known(config.min_mature_labels)
    if min_labels is None:
        return _no_labels("label_prior", "minimum mature labels unknown (not decided)", cohort)
    if cohort.mature < min_labels:
        return _no_labels(
            "label_prior",
            f"{_cnt(cohort.mature)} mature labels, below the minimum {_cnt(int(min_labels))}",
            cohort,
        )
    ref = _Reference(((1.0, baseline.labels.fields[spec.key]),))
    if spec.kind == "numeric":
        t = _numeric_test(spec.key, np.asarray(cohort.labels, dtype=float), ref, None)
    else:
        t = _categorical_test(spec.key, categorical_column(_series(cohort.labels)), ref, None)
    decided, reasons = _decide_family([t], config.label_prior, config.multiplicity)
    fields = [f.model_copy(update={"kind": "label"}) for f in decided]
    verdict = _family_verdict(fields, 1 if t.p_value is not None else 0)
    reasons.insert(0, f"{_cnt(cohort.mature)} mature labels tested")
    if cohort.immature:
        reasons.append(f"{_cnt(cohort.immature)} immature label(s) excluded")
    return SignalResult(
        kind="label_prior",
        verdict=verdict,
        n_current=cohort.mature,
        fields=fields,
        multiplicity=None,
        reasons=reasons,
    )


def _series(values: np.ndarray) -> pd.Series:
    return pd.Series(list(values), dtype=object)


def concept_signal(cohort: LabelCohort | None, baseline: Baseline, config: MonitoringConfig) -> SignalResult:
    spec = config.concept
    if spec is None:
        return _no_labels("concept", "no concept metric declared for this case (O03)", cohort)
    if cohort is None:
        return _no_labels("concept", "no label cohort for this window", None)
    if baseline.concept is None:
        return _no_labels("concept", "no reference metric for the concept signal", cohort)
    if cohort.predictions is None:
        return _no_labels("concept", "the cohort has no aligned predictions", cohort)
    min_labels = known(config.min_mature_labels)
    if min_labels is None:
        return _no_labels("concept", "minimum mature labels unknown (not decided)", cohort)
    if cohort.mature < min_labels:
        return _no_labels(
            "concept",
            f"{_cnt(cohort.mature)} mature labels, below the minimum {_cnt(int(min_labels))}"
            " (performance is not judged on immature labels)",
            cohort,
        )
    metric = get_metric(spec.metric)
    if metric.kind == "ranking":
        return _no_labels("concept", NOT_IMPLEMENTED.format(kind="ranking"), cohort)
    y, p = cohort.labels, np.asarray(cohort.predictions, dtype=float)
    if metric.kind == "multiclass":
        if not np.all(np.isfinite(p)) or not np.all(p == np.round(p)):
            return _no_labels("concept", "predicted labels are not integral class labels", cohort)
        p = p.astype(np.int64)
    try:
        point = metric.fn(y, p, **spec.params)
    except MetricParamError as exc:
        return _no_labels(
            "concept", f"metric cannot be computed on this cohort ({type(exc).__name__})", cohort
        )

    def stat(idx: np.ndarray) -> float | None:
        return metric.fn(y[idx], p[idx], **spec.params)

    cur = replicate(
        [stat], RowSampler(len(y)), resamples=spec.resamples, rng=rng_for(spec.seed, "concept-window")
    )[:, 0]
    ref = np.asarray(baseline.concept.replicates, dtype=float)
    k = min(len(cur), len(ref))
    sign = 1.0 if metric.direction == "maximize" else -1.0
    delta_reps = sign * (cur[:k] - ref[:k])
    delta_point = None if point is None else sign * (point - baseline.concept.value)
    iv = summarize(delta_point, delta_reps, level=spec.level, method="independent_bootstrap")
    margin = known(spec.max_degradation)
    stats = [
        StatValue(name="metric", value=_r(point)),
        StatValue(name="metric_delta", value=_r(delta_point), threshold=None if margin is None else -margin),
    ]
    field = FieldResult(
        field=spec.metric,
        kind="metric",
        verdict="inconclusive",
        n_reference=baseline.concept.n,
        n_current=cohort.mature,
        stats=stats,
    )
    reasons = [f"{_cnt(cohort.mature)} mature labels; {spec.metric} delta CI at level {spec.level}"]
    if cohort.immature:
        reasons.append(f"{_cnt(cohort.immature)} immature label(s) excluded")
    if not iv.ok or iv.low is None or iv.high is None:
        reasons.append(f"metric interval unusable: {iv.reason}")
        verdict: DriftVerdict = "inconclusive"
    elif margin is None:
        reasons.append("degradation margin unknown (human-owned, not decided)")
        verdict = "inconclusive"
    elif iv.high < -margin:
        verdict = "drift"
        reasons.insert(0, f"degraded beyond the margin: CI [{iv.low:.6g}, {iv.high:.6g}]")
    elif iv.low >= -margin:
        verdict = "no_drift"
        reasons.insert(0, f"no degradation beyond the margin: CI [{iv.low:.6g}, {iv.high:.6g}]")
    else:
        verdict = "inconclusive"
        reasons.insert(0, f"CI [{iv.low:.6g}, {iv.high:.6g}] straddles the margin")
    field = field.model_copy(update={"verdict": verdict})
    return SignalResult(
        kind="concept", verdict=verdict, n_current=cohort.mature, fields=[field], reasons=reasons
    )


# ---------------------------------------------------------------- operational


def operational_signal(window: Window, config: MonitoringConfig) -> SignalResult:
    lim = config.operational
    fields: list[FieldResult] = []
    unknown = False
    failed: list[str] = []
    if window.source == "online":
        if window.rows == 0:
            return SignalResult(
                kind="operational", verdict="inconclusive", n_current=0, reasons=["no records in the window"]
            )
        er = int(window.status.get("error", 0)) / window.rows
        limit = known(lim.max_error_rate)
        bad = limit is not None and er > limit
        unknown |= limit is None
        fields.append(
            FieldResult(
                field="errors",
                kind="service",
                verdict="failed" if bad else ("inconclusive" if limit is None else "ok"),
                n_current=window.rows,
                stats=[StatValue(name="error_rate", value=_r(er), threshold=limit)],
            )
        )
        if bad:
            failed.append("error rate above the limit")
        lat = window.latency_ms if window.latency_ms is not None else np.array([])
        limit_l = known(lim.max_p95_latency_ms)
        p50 = float(np.percentile(lat, 50)) if lat.size else None
        p95 = float(np.percentile(lat, 95)) if lat.size else None
        bad_l = limit_l is not None and p95 is not None and p95 > limit_l
        unknown |= limit_l is None
        fields.append(
            FieldResult(
                field="latency",
                kind="service",
                verdict="failed" if bad_l else ("inconclusive" if limit_l is None or p95 is None else "ok"),
                n_current=int(lat.size),
                stats=[
                    StatValue(name="latency_p50_ms", value=_r(p50, 3)),
                    StatValue(name="latency_p95_ms", value=_r(p95, 3), threshold=limit_l),
                ],
            )
        )
        if bad_l:
            failed.append("p95 latency above the limit")
    else:
        return SignalResult(
            kind="operational",
            verdict="inconclusive",
            n_current=window.rows,
            reasons=["this source carries no operational records"],
        )
    if failed:
        return SignalResult(
            kind="operational", verdict="failed", n_current=window.rows, fields=fields, reasons=failed
        )
    if unknown or any(f.verdict == "inconclusive" for f in fields):
        return SignalResult(
            kind="operational",
            verdict="inconclusive",
            n_current=window.rows,
            fields=fields,
            reasons=["operational limits unknown (human-owned) or no measurements"],
        )
    return SignalResult(
        kind="operational",
        verdict="ok",
        n_current=window.rows,
        fields=fields,
        reasons=["within operational limits"],
    )


# ---------------------------------------------------------------- the check


def _diagnoses(
    signals: Mapping[SignalKind, SignalResult], config: MonitoringConfig, labels: LabelCohort | None
) -> list[Diagnosis]:
    out: list[Diagnosis] = []
    q, i, p = signals["quality"], signals["input"], signals["prediction"]
    lp, c, o = signals["label_prior"], signals["concept"], signals["operational"]
    if q.verdict == "failed":
        out.append("quarantine_inputs")
    if o.verdict == "failed":
        out.append("investigate_operations")
    if i.verdict == "drift":
        out.append("review_input_drift")
    if p.verdict == "drift":
        out.append("review_prediction_drift")
    if lp.verdict == "drift":
        out.append("review_label_prior")
    if c.verdict == "drift":
        out.append("propose_improvement_case")
    elif (i.verdict == "drift" or p.verdict == "drift") and c.verdict != "no_drift":
        out.append("confirm_with_mature_labels")
    min_labels = known(config.min_mature_labels)
    too_few = labels is None or labels.mature == 0 or (min_labels is not None and labels.mature < min_labels)
    if config.concept is not None and c.verdict == "inconclusive" and too_few:
        out.append("wait_for_labels")
    if config.status == "default" or any(
        any("not calibrated" in r for r in s.reasons) for s in signals.values()
    ):
        out.append("calibrate_thresholds")
    if any(any("below the minimum" in r for r in s.reasons) for s in (i, p)):
        out.append("collect_more_records")
    if not out:
        out.append("continue_monitoring")
    return list(dict.fromkeys(out))


def _overall(signals: Sequence[SignalResult]) -> ReportVerdict:
    if signals[0].verdict == "failed":
        return "quality_failure"
    drift = [s for s in signals if s.kind in DRIFT_KINDS]
    if any(s.verdict == "drift" for s in drift):
        return "drift"
    if all(s.verdict == "no_drift" for s in drift):
        return "no_drift"
    return "inconclusive"


def check_inputs(
    window: Window, baseline: Baseline, config: MonitoringConfig, labels: LabelCohort | None = None
) -> None:
    """Refuse inputs a check must not combine (raises ValueError)."""
    from mlops_factory.monitoring.drift.config import check_provenance

    # synthetic replay values never judge live records (L02, the O02 follow-up of ADR-0020)
    check_provenance(config, window_simulated=window.simulated)
    if baseline.case != config.case or window.case != config.case:
        raise ValueError("window, baseline and config are for different cases")
    if window.split not in WINDOW_SPLITS:
        raise ValueError(f"drift checks read only {WINDOW_SPLITS} windows; refused {window.split!r}")
    if window.split in VERIFIED_SPLITS and not window.rows_verified:
        raise ValueError(f"a {window.split} window must have its rows checked against the split assignment")
    # a config edited without validation (model_copy) cannot slip a void calibration through
    MonitoringConfig.model_validate(config.model_dump(mode="python"))
    if config.calibration is not None and config.calibration.baseline != baseline.content_digest():
        raise ValueError(
            f"monitoring config v{config.version} was calibrated against another baseline; recalibrate"
        )
    if labels is not None and labels.window != window.digest:
        raise ValueError("the label cohort belongs to another window")


def withhold_if_untrusted(quality: QualityResult, signals: Sequence[SignalResult]) -> list[SignalResult]:
    """Prediction, label-prior and concept results are not decided while the window's inputs fail a
    quality check or have monitored fields whose quality cannot be decided (X13)."""
    if quality.signal.verdict == "failed":
        reason = (
            "not judged: quality failure in this window; outputs and labels may reflect the broken inputs"
        )
    elif quality.undecided:
        reason = "not judged: input quality undecided (limits unknown) for " + ",".join(
            sorted(quality.undecided)
        )
    else:
        return list(signals)
    return [_withheld(sig, reason) for sig in signals]


def check(
    window: Window,
    baseline: Baseline,
    config: MonitoringConfig,
    *,
    labels: LabelCohort | None = None,
    seasonal: bool = True,
    created_at: datetime | None = None,
) -> DriftReport:
    """Run the six signals on one window and return the (unstored, aggregate-only) report."""
    check_inputs(window, baseline, config, labels)
    quality = quality_signal(window, baseline, config)
    excl, held = quality_exclusions(quality)
    signals = [
        quality.signal,
        input_signal(window, baseline, config, excluded=excl, withheld=held, seasonal=seasonal),
        *withhold_if_untrusted(
            quality,
            [
                prediction_signal(window, baseline, config, seasonal=seasonal),
                label_prior_signal(labels, baseline, config),
                concept_signal(labels, baseline, config),
            ],
        ),
        operational_signal(window, config),
    ]
    by_kind = {s.kind: s for s in signals}
    seasonal_used = seasonal and bool(baseline.seasonal_inputs) and window.seasons is not None
    when = created_at or window.end or datetime.now(UTC)
    split = window.split
    report = DriftReport(
        schema_version="factory.drift/v1",
        case=config.case,
        candidate=window.candidate,
        release_id=window.release_id,
        monitoring_config=config.content_digest(),
        config_version=config.version,
        config_status=config.status,
        baseline=baseline.content_digest(),
        baseline_split=baseline.split,
        baseline_mode="seasonal" if seasonal_used else "global",
        window=WindowRef(
            source=window.source,
            digest=window.digest,
            rows=window.rows,
            start=window.start,
            end=window.end,
            split=split,  # type: ignore[arg-type]
            refs=[WindowSourceRef(kind=r.kind, digest=r.digest, path=r.path) for r in window.refs],
        ),
        labels=None
        if labels is None
        else LabelRef(
            digest=labels.digest,
            window=labels.window,
            mature=labels.mature,
            immature=labels.immature,
            unmatched=labels.unmatched,
            as_of=labels.as_of,
        ),
        signals=signals,
        verdict=_overall(signals),
        quality=quality.signal.verdict,  # type: ignore[arg-type]
        diagnoses=_diagnoses(by_kind, config, labels),
        simulated=window.simulated,
        created_at=when,
    )
    assert_aggregate_only(report)  # every report is checked when it is made, not only when stored
    return report
