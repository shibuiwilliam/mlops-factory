"""Threshold calibration on no-drift windows, measured out of sample, and power of injected shifts (O02).

`calibrate(config, baseline, fit_windows, held_out_windows, ...)` derives a new, `calibrated` version of
a monitoring config from windows known to hold no drift. Every window must be a `dev` (or `replay`)
window whose rows the split assignment puts in dev (`rows_verified`), not simulated, and the baseline
must be built from `train` (so no window shares rows with the reference). The fitting and held-out
windows must be different windows.

Fitted on `fit_windows`:

- `alpha` of the input and prediction signals (and of label_prior, see below) = the false-alarm cap
  (family-wise, after the config's multiplicity control across fields);
- the PSI / JS effect thresholds = the `1 - cap/(2k)` empirical quantile (method `higher`, rounded up)
  of the per-window maximum effect over the signal's fields, k (1 or 2) = the number of effect kinds the
  signal has (numeric PSI, categorical JS);
- `min_window_rows` = the size of the windows (rates and power hold for that size).

Measured on `held_out_windows` (never fitted on): the false-alarm rate of each calibrated signal, the
rate of record. If any exceeds the cap the calibration is refused; the in-sample rate is recorded for
information only. Drift rates are measured with the quality gate passed (the windows are clean: a
window with a schema or invalid-value failure is refused), so they hold once humans decide the quality
limits, which can only withhold more verdicts.

Not calibrated, recorded under `not_calibrated` with the reason (never as a rate of 0):

- quality limits: human-owned. The largest rates seen on the windows are recorded as `quality_observed`
  for the human who decides them, never applied. With all quality limits decided, the quality signal's
  false-alarm rate is measured on the held-out windows too;
- label_prior, unless `min_mature_labels` is decided and fit and held-out label cohorts (of the
  respective windows, each at least that large) are given;
- concept, operational and the rejected-record rate: human-owned values.

`estimate_power` records the detection rate of a synthetic shift at the windows' size as a
`PowerEstimate` (`simulated`), with the quality gate passed as above.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Literal

import numpy as np

from mlops_factory.canonical import digest_json
from mlops_factory.contracts.base import Unknown
from mlops_factory.monitoring.drift.baseline import Baseline
from mlops_factory.monitoring.drift.config import (
    CALIBRATED_SIGNALS,
    Calibration,
    DriftThresholds,
    MonitoringConfig,
    PowerEstimate,
    QualityLimits,
    SignalCalibration,
    known,
    signal_basis,
)
from mlops_factory.monitoring.drift.report import SignalResult
from mlops_factory.monitoring.drift.signals import (
    input_signal,
    label_prior_signal,
    prediction_signal,
    quality_exclusions,
    quality_signal,
    withhold_if_untrusted,
)
from mlops_factory.monitoring.drift.windows import LabelCohort, Window

CALIBRATION_SPLITS = ("dev", "replay")
RULE = (
    "alpha = cap (family-wise, {multiplicity}); effect threshold = quantile 1-cap/(2k) (higher, rounded up)"
    " of the per-window maximum PSI/JS over the fit windows; false-alarm rate of record measured on the"
    " held-out windows with the quality gate passed; min_window_rows = window size; quality limits not"
    " calibrated (human-owned)"
)


class CalibrationError(ValueError):
    """The windows cannot support a calibration (too few, not verified dev windows, overlapping fit and
    held-out sets, a quality failure, a held-out false-alarm rate above the cap)."""


@dataclass(frozen=True)
class PowerCheck:
    shift: str
    """Identifier of the injected shift, e.g. `mean_shift_0_5sd`."""
    signal: Literal["input", "prediction", "label_prior"]
    windows: Sequence[Window] = ()
    cohorts: Sequence[LabelCohort] = ()
    min_power: float = 0.8


OPEN_QUALITY = QualityLimits(
    max_missing_rate_increase=1.0, max_unknown_rate=1.0, max_out_of_range_rate=1.0, max_rejected_rate=1.0
)


def _open_quality(config: MonitoringConfig) -> QualityLimits:
    """Decided quality limits kept, unknown ones opened (the gate passes on clean windows)."""
    q = config.quality
    return QualityLimits(
        **{
            name: getattr(OPEN_QUALITY, name) if isinstance(getattr(q, name), Unknown) else getattr(q, name)
            for name in QualityLimits.model_fields
        }
    )


def _measuring(config: MonitoringConfig) -> MonitoringConfig:
    return config.model_copy(update={"quality": _open_quality(config)})


def _probe(config: MonitoringConfig, window_rows: int) -> MonitoringConfig:
    """A config that lets every statistic through, used only to read the effects off the signals."""
    open_t = DriftThresholds(alpha=1.0, psi=0.0, js=0.0)
    return config.model_copy(
        update={
            "input": open_t,
            "prediction": open_t,
            "label_prior": open_t,
            "min_window_rows": window_rows,
            "min_mature_labels": config.min_mature_labels if known(config.min_mature_labels) else 1,
            "quality": OPEN_QUALITY,
        }
    )


def _max_stat(signal: SignalResult, name: str) -> float | None:
    vals = [s.value for f in signal.fields for s in f.stats if s.name == name and s.value is not None]
    return max(vals) if vals else None


def _up(value: float, digits: int = 6) -> float:
    """Round up (a threshold rounded down would flag the very window it was taken from)."""
    scale = float(10**digits)
    return math.ceil(value * scale - 1e-9) / scale


def _threshold(values: list[float | None], cap: float, current: Any, kinds: int) -> Any:
    seen = [v for v in values if v is not None]
    if not seen:
        return current  # no field of this kind in the signal: nothing to calibrate
    level = 1.0 - cap / (2.0 * max(1, kinds))
    return _up(float(np.quantile(np.asarray(seen, dtype=float), level, method="higher")))


def _kinds(*families: list[float | None]) -> int:
    return sum(1 for f in families if any(v is not None for v in f))


def _check_windows(windows: Sequence[Window], what: str, config: MonitoringConfig) -> None:
    for w in windows:
        if w.case != config.case:
            raise CalibrationError(f"a {what} window is for another case")
        if w.simulated:
            raise CalibrationError(f"a simulated (shifted) window is not a no-drift {what} window")
        if w.split not in CALIBRATION_SPLITS or not w.rows_verified:
            raise CalibrationError(
                f"{what} windows must be dev/replay windows whose rows were checked against the split"
                f" assignment (got a {w.split} window)"
            )


def _observed(window: Window, baseline: Baseline, probe: MonitoringConfig) -> dict[str, float]:
    result = quality_signal(window, baseline, probe)
    if result.failed:
        raise CalibrationError(
            "a calibration window has a quality failure (schema or invalid values): "
            + ",".join(sorted(result.failed))
        )
    out: dict[str, float] = {}
    open_keys = {s.key for s in probe.inputs if s.kind == "categorical" and s.max_unknown_rate is None}
    for f in result.signal.fields:
        for s in f.stats:
            if s.value is None:
                continue
            if s.name == "unknown_rate" and f.field not in open_keys:
                continue
            if s.name in ("missing_rate_increase", "unknown_rate", "out_of_range_rate"):
                out[s.name] = max(out.get(s.name, 0.0), s.value)
    return out


def calibrate(
    config: MonitoringConfig,
    baseline: Baseline,
    fit_windows: Sequence[Window],
    held_out_windows: Sequence[Window],
    *,
    false_alarm_cap: float,
    calibrated_at: datetime,
    calibrated_by: str,
    fit_cohorts: Sequence[LabelCohort] = (),
    held_out_cohorts: Sequence[LabelCohort] = (),
    power_checks: Sequence[PowerCheck] = (),
) -> MonitoringConfig:
    """A new `calibrated` version of `config` (see the module docstring for the rules)."""
    cap = false_alarm_cap
    if not 0.0 < cap < 1.0:
        raise CalibrationError("the false-alarm cap must be in (0, 1)")
    need = math.ceil(2.0 / cap)
    for what, ws in (("fit", fit_windows), ("held-out", held_out_windows)):
        if len(ws) < need:
            raise CalibrationError(
                f"{len(ws)} {what} windows cannot resolve a false-alarm rate of {cap}; need {need}"
            )
        _check_windows(ws, what, config)
    if baseline.case != config.case:
        raise CalibrationError("baseline and config are for different cases")
    if baseline.split != "train":
        raise CalibrationError(
            f"calibration windows are dev rows; a {baseline.split} baseline would share rows with them"
        )
    fit_digests = {w.digest for w in fit_windows}
    held_digests = {w.digest for w in held_out_windows}
    if fit_digests & held_digests:
        raise CalibrationError("the held-out windows must not include fit windows")
    window_rows = min(w.input_rows for w in (*fit_windows, *held_out_windows))
    if window_rows < 1:
        raise CalibrationError("calibration windows must hold records")
    probe = _probe(config, window_rows)
    observed: dict[str, float] = {}
    for w in (*fit_windows, *held_out_windows):
        for k, v in _observed(w, baseline, probe).items():
            observed[k] = max(observed.get(k, 0.0), v)
    in_psi, in_js, out_psi, out_js = [], [], [], []
    for w in fit_windows:
        sig_in = input_signal(w, baseline, probe)
        in_psi.append(_max_stat(sig_in, "psi"))
        in_js.append(_max_stat(sig_in, "js"))
        sig_out = prediction_signal(w, baseline, probe)
        out_psi.append(_max_stat(sig_out, "psi"))
        out_js.append(_max_stat(sig_out, "js"))
    thresholds: dict[str, DriftThresholds] = {
        "input": DriftThresholds(
            alpha=cap,
            psi=_threshold(in_psi, cap, config.input.psi, _kinds(in_psi, in_js)),
            js=_threshold(in_js, cap, config.input.js, _kinds(in_psi, in_js)),
        ),
        "prediction": DriftThresholds(
            alpha=cap,
            psi=_threshold(out_psi, cap, config.prediction.psi, _kinds(out_psi, out_js)),
            js=_threshold(out_js, cap, config.prediction.js, _kinds(out_psi, out_js)),
        ),
        "label_prior": config.label_prior,
    }
    not_calibrated: dict[str, str] = {
        "quality": "quality limits are human-owned; the observed rates are recorded, not applied",
    }
    min_labels = known(config.min_mature_labels)
    labels_ok = False
    if min_labels is None:
        not_calibrated["label_prior"] = "minimum mature labels unknown (human-owned): not calibrated"
    elif not fit_cohorts or not held_out_cohorts:
        not_calibrated["label_prior"] = "no fit and held-out label cohorts were given: not calibrated"
    else:
        for what, cohorts, digests in (
            ("fit", fit_cohorts, fit_digests),
            ("held-out", held_out_cohorts, held_digests),
        ):
            for c in cohorts:
                if c.window not in digests:
                    raise CalibrationError(f"a {what} label cohort does not belong to a {what} window")
                if c.mature < min_labels:
                    raise CalibrationError(f"a {what} label cohort has fewer mature labels than the minimum")
        lp_psi, lp_js = [], []
        for c in fit_cohorts:
            sig = label_prior_signal(c, baseline, probe)
            lp_psi.append(_max_stat(sig, "psi"))
            lp_js.append(_max_stat(sig, "js"))
        thresholds["label_prior"] = DriftThresholds(
            alpha=cap,
            psi=_threshold(lp_psi, cap, config.label_prior.psi, _kinds(lp_psi, lp_js)),
            js=_threshold(lp_js, cap, config.label_prior.js, _kinds(lp_psi, lp_js)),
        )
        labels_ok = True
    interim = config.model_copy(update={**thresholds, "min_window_rows": window_rows})
    measuring = _measuring(interim)
    fit_rates = observed_false_alarms(measuring, baseline, fit_windows, fit_cohorts if labels_ok else ())
    held_rates = observed_false_alarms(
        measuring, baseline, held_out_windows, held_out_cohorts if labels_ok else ()
    )
    quality_decided = not any(
        isinstance(getattr(config.quality, n), Unknown) for n in QualityLimits.model_fields
    )
    if quality_decided:
        not_calibrated.pop("quality")
    else:
        fit_rates.pop("quality", None)
        held_rates.pop("quality", None)
    for name, families in (("input", (in_psi, in_js)), ("prediction", (out_psi, out_js))):
        if _kinds(*families) == 0:  # nothing was tested: no rate to speak of
            not_calibrated[name] = "no field of this signal could be tested on the windows: not calibrated"
            fit_rates.pop(name, None)
            held_rates.pop(name, None)
    over = {k: v for k, v in held_rates.items() if v > cap}
    if over:
        raise CalibrationError(f"held-out false-alarm rate above the cap {cap}: {over}")
    data = config.model_dump(mode="python")
    data.update(
        {
            "version": config.version + 1,
            "parent": config.content_digest(),
            "status": "calibrated",
            **{k: v.model_dump(mode="python") for k, v in thresholds.items()},
            "min_window_rows": window_rows,
            "calibration": None,
        }
    )
    final = MonitoringConfig.model_validate({**data, "status": "default", "version": 1, "parent": None})
    signals = {
        sig: SignalCalibration(
            basis=signal_basis(final, sig),
            held_out_false_alarm_rate=held_rates[sig],
            fit_false_alarm_rate=fit_rates[sig],
        )
        for sig in CALIBRATED_SIGNALS
        if sig in held_rates
    }
    power = [estimate_power(interim, baseline, pc) for pc in power_checks]
    calibration = Calibration(
        false_alarm_cap=cap,
        fit_windows=len(fit_windows),
        held_out_windows=len(held_out_windows),
        window_rows=window_rows,
        fit_digest=digest_json(sorted(fit_digests)),
        held_out_digest=digest_json(sorted(held_digests)),
        baseline=baseline.content_digest(),
        signals=signals,  # type: ignore[arg-type]
        not_calibrated=not_calibrated,  # type: ignore[arg-type]
        quality_observed={k: _up(v) for k, v in sorted(observed.items())},
        rule=RULE.format(multiplicity=config.multiplicity),
        calibrated_at=calibrated_at,
        calibrated_by=calibrated_by,
        power=power,
    )
    data["calibration"] = calibration.model_dump(mode="python")
    return MonitoringConfig.model_validate(data)


def _flags(config: MonitoringConfig, baseline: Baseline, window: Window) -> dict[str, bool]:
    """Which signals raise on a window, with the same gating as `signals.check`."""
    quality = quality_signal(window, baseline, config)
    excluded, withheld = quality_exclusions(quality)
    inp = input_signal(window, baseline, config, excluded=excluded, withheld=withheld)
    (pred,) = withhold_if_untrusted(quality, [prediction_signal(window, baseline, config)])
    return {
        "quality": quality.signal.verdict == "failed",
        "input": inp.verdict == "drift",
        "prediction": pred.verdict == "drift",
    }


def observed_false_alarms(
    config: MonitoringConfig,
    baseline: Baseline,
    windows: Sequence[Window],
    label_cohorts: Sequence[LabelCohort] = (),
) -> dict[str, float]:
    """Share of windows on which each signal raises (quality failed, or drift) under `config`."""
    counts = {"quality": 0, "input": 0, "prediction": 0}
    for w in windows:
        for k, v in _flags(config, baseline, w).items():
            counts[k] += v
    out = {k: v / len(windows) for k, v in counts.items()} if windows else {}
    if label_cohorts:
        hits = sum(label_prior_signal(c, baseline, config).verdict == "drift" for c in label_cohorts)
        out["label_prior"] = hits / len(label_cohorts)
    return out


def estimate_power(config: MonitoringConfig, baseline: Baseline, check: PowerCheck) -> PowerEstimate:
    """Detection rate of one injected shift at the windows' size under `config` (quality gate passed)."""
    measuring = _measuring(config)
    if check.signal == "label_prior":
        trials = len(check.cohorts)
        detected = sum(label_prior_signal(c, baseline, measuring).verdict == "drift" for c in check.cohorts)
        rows = min((c.mature for c in check.cohorts), default=0)
    else:
        trials = len(check.windows)
        detected = sum(_flags(measuring, baseline, w)[check.signal] for w in check.windows)
        rows = min((w.input_rows for w in check.windows), default=0)
    if trials == 0 or rows < 1:
        raise CalibrationError(f"power check {check.shift} has no windows")
    power = detected / trials
    return PowerEstimate(
        shift=check.shift,
        signal=check.signal,
        window_rows=rows,
        trials=trials,
        detected=detected,
        power=power,
        min_power=check.min_power,
        meets_min_power=power >= check.min_power,
    )
