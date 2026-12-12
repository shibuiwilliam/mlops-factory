"""Rolling-origin dev report of one forecast model (U03).

Scheme: every dev hour whose target was observed is an origin; the model (fitted once on train, no
refit per origin) predicts `[t, t + 1h)` from the 336 hours before `t` and the target-hour calendar.
The report holds aggregates only (no row-level targets or predictions):
- `metrics`: MAE (primary) and RMSE with a percentile block-bootstrap CI over day blocks (moving
  blocks of whole UTC days, `mlops_factory.evaluation.bootstrap`, contract `ci`); the metric values
  come from `mlops_factory.evaluation.metrics` (one definition per metric). With fewer day blocks than
  the contract's `min_samples.time_blocks` the status is `inconclusive` (never a pass);
- `by_weekday` / `by_hour`: MAE, RMSE and rows per target weekday (Sunday = 0) and hour;
- `slices`: the evaluation contract's slices (`hr in a-b`, `<calendar column> == v`, parsed strictly,
  never evaluated as code) with MAE and its block CI;
- `coverage`: dev grid hours, evaluable hours and missing targets (not evaluable, not predicted);
- `fallback`: how often the seasonal-naive rule answered, by step, and the MAE on those rows;
- `comparison` (comparison model only): paired block-bootstrap delta of MAE against the baseline on the
  same rows (positive = the candidate has the lower error). Dev exploration, not an acceptance verdict.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.cases.forecast_demo import features as ft
from mlops_factory.cases.forecast_demo.models import SOURCES
from mlops_factory.contracts.contracts import EvaluationContract
from mlops_factory.evaluation import metrics as lib
from mlops_factory.evaluation.bootstrap import Interval, make_sampler, metric_interval, paired_interval

SCHEMA = "factory.forecast.dev_report/v1"
METRICS = ("mae", "rmse")
_RANGE = re.compile(r"^\s*([a-z]+)\s+in\s+(\d{1,2})\s*-\s*(\d{1,2})\s*$")
_EQUALS = re.compile(r"^\s*([a-z]+)\s*==\s*(\d{1,2})\s*$")


class ReportError(ValueError):
    pass


def slice_mask(definition: str, calendar: np.ndarray) -> np.ndarray:
    """Rows of a contract slice on the target-hour calendar. Raises ReportError for anything else."""
    m = _RANGE.match(definition)
    if m is not None and m.group(1) in ft.CALENDAR:
        col = calendar[:, ft.CALENDAR.index(m.group(1))]
        lo, hi = int(m.group(2)), int(m.group(3))
        if lo > hi:
            raise ReportError(f"slice range {definition!r} is empty")
        return np.asarray((col >= lo) & (col <= hi))
    m = _EQUALS.match(definition)
    if m is not None and m.group(1) in ft.CALENDAR:
        return np.asarray(calendar[:, ft.CALENDAR.index(m.group(1))] == int(m.group(2)))
    raise ReportError(f"unsupported slice definition {definition!r}")


def slice_masks(contract: EvaluationContract, calendar: np.ndarray) -> dict[str, np.ndarray]:
    return {s.name: slice_mask(s.definition, calendar) for s in contract.slices}


def day_blocks(ts: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """Time-block id of each origin: its UTC day (`YYYY-MM-DD`, sorts in time order)."""
    return np.asarray(pd.DatetimeIndex(ts).strftime("%Y-%m-%d"), dtype=str)


def _interval(iv: Interval, block_length: int | None) -> dict[str, Any]:
    return {
        "value": iv.value,
        "ci_low": iv.low,
        "ci_high": iv.high,
        "level": iv.level,
        "method": iv.method,
        "block": "day",
        "block_length_days": block_length,
        "resamples": iv.resamples,
        "undefined": iv.undefined,
        "se": iv.se,
        "reason": iv.reason,
    }


def _errors(y: np.ndarray, p: np.ndarray) -> dict[str, Any]:
    return {"n": len(y), "mae": lib.mae(y, p), "rmse": lib.rmse(y, p)}


def _grouped(y: np.ndarray, p: np.ndarray, key: np.ndarray, values: range, name: str) -> list[dict[str, Any]]:
    return [{name: v, **_errors(y[key == v], p[key == v])} for v in values if (key == v).any()]


def _status(iv: Interval, n_blocks: int, min_blocks: int | None) -> tuple[str, list[str]]:
    reasons = [] if iv.ok else [str(iv.reason or "no interval")]
    if min_blocks is not None and n_blocks < min_blocks:
        reasons.append(f"{n_blocks} day blocks < min_samples.time_blocks {min_blocks}")
    return ("ok" if not reasons else "inconclusive"), reasons


def rolling_origin_report(
    *,
    model_id: str,
    model_dir: str,
    y_true: np.ndarray,
    prediction: np.ndarray,
    fallback: np.ndarray,
    source: np.ndarray,
    origin_ts: pd.Series,
    calendar: np.ndarray,
    coverage: Mapping[str, Any],
    contract: EvaluationContract,
    seed: int,
    baseline: tuple[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(prediction, dtype=np.float64)
    n = len(y)
    if not (len(p) == len(fallback) == len(source) == len(origin_ts) == calendar.shape[0] == n):
        raise ReportError("report inputs are not aligned by row")
    if n == 0:
        raise ReportError("no evaluable dev origins")
    blocks = day_blocks(origin_ts)
    n_blocks = len(np.unique(blocks))
    ci = contract.ci
    if ci.method != "block_bootstrap" or ci.block != "day":
        raise ReportError(
            f"the forecast report implements day-block bootstrap, the contract asks {ci.method}/{ci.block}"
        )
    sampler = make_sampler("block_bootstrap", n, blocks=blocks)
    block_length = getattr(sampler, "block_length", None)
    min_blocks = contract.min_samples.time_blocks
    kw: dict[str, Any] = {"sampler": sampler, "resamples": ci.resamples, "level": ci.level, "seed": seed}

    metrics: dict[str, Any] = {}
    for name in METRICS:
        iv = metric_interval(lib.get_metric(name).fn, y, p, label=f"{model_dir}:{name}", **kw)
        status, reasons = _status(iv, n_blocks, min_blocks)
        metrics[name] = {**_interval(iv, block_length), "status": status, "reasons": reasons}

    slices: dict[str, Any] = {}
    masks = slice_masks(contract, calendar)
    for spec in contract.slices:
        m = masks[spec.name]
        sub_blocks = blocks[m]
        k = len(np.unique(sub_blocks))
        entry: dict[str, Any] = {"definition": spec.definition, "n": int(m.sum()), "day_blocks": k}
        if m.sum() == 0:
            entry.update({"status": "inconclusive", "reasons": ["no rows"], "mae": None, "rmse": None})
        else:
            s_sampler = make_sampler("block_bootstrap", int(m.sum()), blocks=sub_blocks)
            iv = metric_interval(
                lib.mae,
                y[m],
                p[m],
                sampler=s_sampler,
                resamples=ci.resamples,
                level=ci.level,
                seed=seed,
                label=f"{model_dir}:slice:{spec.name}",
            )
            status, reasons = _status(iv, k, (spec.min_samples or contract.min_samples).time_blocks)
            entry.update(
                {
                    "mae": _interval(iv, getattr(s_sampler, "block_length", None)),
                    "rmse": lib.rmse(y[m], p[m]),
                    "status": status,
                    "reasons": reasons,
                }
            )
        slices[spec.name] = entry

    wd = calendar[:, ft.CALENDAR.index("weekday")].astype(np.int64)
    hr = calendar[:, ft.CALENDAR.index("hr")].astype(np.int64)
    fb = np.asarray(fallback, dtype=bool)
    src = np.asarray(source, dtype=np.int64)
    doc: dict[str, Any] = {
        "schema_version": SCHEMA,
        "model_id": model_id,
        "model_dir": model_dir,
        "split": "dev",
        "scheme": {
            "kind": "rolling_origin",
            "horizon_hours": ft.HORIZON_HOURS,
            "step_hours": 1,
            "history_hours": ft.HISTORY_HOURS,
            "min_lag_hours": ft.MIN_LAG_HOURS,
            "origins": "every dev hour with an observed target",
            "fit": "once on train; no refit per origin",
            "first_origin": pd.Timestamp(origin_ts.iloc[0]).isoformat(),
            "last_origin": pd.Timestamp(origin_ts.iloc[-1]).isoformat(),
        },
        "primary_metric": contract.primary_metric.name,
        "metrics": metrics,
        "day_blocks": n_blocks,
        "min_time_blocks": min_blocks,
        "coverage": dict(coverage),
        "by_weekday": _grouped(y, p, wd, range(7), "weekday"),
        "by_hour": _grouped(y, p, hr, range(24), "hr"),
        "slices": slices,
        "fallback": {
            "rows": int(fb.sum()),
            "share": float(fb.mean()),
            "sources": {name: int((src == i).sum()) for i, name in enumerate(SOURCES)},
            "mae_on_fallback_rows": lib.mae(y[fb], p[fb]) if fb.any() else None,
            "mae_on_other_rows": lib.mae(y[~fb], p[~fb]) if (~fb).any() else None,
        },
        "seed": seed,
        "contract_version": contract.version,
    }
    if baseline is not None:
        base_id, base_pred = baseline
        pi = paired_interval(
            lib.mae,
            y,
            p,
            np.asarray(base_pred, dtype=np.float64),
            direction="minimize",
            label=f"{model_dir}:delta",
            **kw,
        )
        status, reasons = _status(pi.delta, n_blocks, min_blocks)
        doc["comparison"] = {
            "baseline": base_id,
            "metric": "mae",
            "orientation": "delta = baseline MAE - candidate MAE (positive = candidate better)",
            "candidate": _interval(pi.candidate, block_length),
            "baseline_value": _interval(pi.baseline, block_length),
            "delta": _interval(pi.delta, block_length),
            "status": status,
            "reasons": reasons,
            "note": "dev exploration; not an acceptance verdict (G02)",
        }
    return doc
