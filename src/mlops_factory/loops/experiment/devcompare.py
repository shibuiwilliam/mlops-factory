"""Dev comparison recomputed from stored predictions (L01, with the G01 library, ADR-0022).

The decision on a trial never uses a number the trial (or the proposer) reported. It reads:
- the trial's dev predictions from the loop's content-addressed store (the digest recorded in the
  ledger is checked against the file first);
- the dev labels / targets from the project's own D02 split (`.factory/data/splits/<case>/dev.parquet`,
  the trusted side), never from the workspace the trial ran in;
and recomputes the evaluation contract's primary metric with the G01 metric library and the
contract's CI method (`evaluation.bootstrap`: rows for `paired_bootstrap`, days for forecast's
`block_bootstrap`), with the contract's `min_samples` (`gate.sample_problems`). The comparison with
the incumbent is paired on the same resampled rows; the delta is oriented (positive = better).

Adoption rule: the oriented delta's CI lower bound must exceed the contract's `min_improvement` when
the evaluation owner has decided it, else 0 (and the decision says which). Anything short of that
keeps the incumbent: evidence below `min_samples`, an undefined metric, or a CI that includes the
threshold. Only arrays are handled here; nothing is printed.

Supported cases: anomaly (average precision on the dev rows) and forecast (MAE on the evaluable dev
hours, day blocks). The other cases raise `CaseNotSupported` (their dev inputs need per-case
parameters such as frozen thresholds, day ids or class counts).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.canonical import digest_file
from mlops_factory.contracts.base import Unknown
from mlops_factory.contracts.contracts import EvaluationContract
from mlops_factory.evaluation.bootstrap import metric_interval, paired_interval
from mlops_factory.evaluation.gate import check_metric, sample_problems, sampler_for
from mlops_factory.interfaces.evaluation import CASE_KIND
from mlops_factory.loops.experiment.hypothesis import verdict
from mlops_factory.paths import FactoryPaths

SUPPORTED = ("anomaly_demo", "forecast_demo")
SCORE_COLUMN = {"anomaly_demo": "score", "forecast_demo": "prediction"}


class CaseNotSupported(LookupError):
    pass


class DevDataError(ValueError):
    pass


@dataclass(frozen=True)
class DevTruth:
    case: str
    row_ids: np.ndarray
    y_true: np.ndarray
    blocks: np.ndarray | None
    split_digest: str


def load_truth(project: Path, case: str) -> DevTruth:
    """Dev labels/targets of the project's split, in evaluation order (trusted side)."""
    split = FactoryPaths(project).data / "splits" / case / "dev.parquet"
    if case == "anomaly_demo":
        from mlops_factory.cases.anomaly_demo import features as aft

        df = pd.read_parquet(split, columns=["row_id", aft.TARGET])
        return DevTruth(
            case,
            df["row_id"].astype(str).to_numpy(),
            df[aft.TARGET].astype(np.int64).to_numpy(),
            None,
            digest_file(split),
        )
    if case == "forecast_demo":
        from mlops_factory.cases.forecast_demo import features as fft
        from mlops_factory.cases.forecast_demo.report import day_blocks

        df = pd.read_parquet(split, columns=["row_id", fft.TS, fft.TARGET, fft.TARGET_MISSING])
        ok = df.loc[~df[fft.TARGET_MISSING].astype(bool)].sort_values(fft.TS)
        return DevTruth(
            case,
            ok["row_id"].astype(str).to_numpy(),
            ok[fft.TARGET].to_numpy(dtype=np.float64),
            day_blocks(ok[fft.TS]),
            digest_file(split),
        )
    raise CaseNotSupported(
        f"the experiment loop has no dev comparison for {case} yet (supported: {list(SUPPORTED)})"
    )


def load_scores(paths: FactoryPaths, stored: dict[str, Any], truth: DevTruth) -> np.ndarray:
    """The stored predictions (digest checked) aligned with the truth rows; exact coverage required."""
    file = paths.factory / stored["ref"]
    if digest_file(file) != stored["digest"]:
        raise DevDataError("a stored dev prediction file does not have its recorded digest")
    col = SCORE_COLUMN[truth.case]
    pred = pd.read_parquet(file, columns=["row_id", col])
    ids = pred["row_id"].astype(str)
    if ids.duplicated().any() or set(ids) != set(truth.row_ids.tolist()):
        raise DevDataError("the stored dev predictions do not cover the dev rows exactly once")
    values = pd.Series(pred[col].to_numpy(dtype=np.float64), index=ids.to_numpy())
    out: np.ndarray = values.loc[truth.row_ids].to_numpy(dtype=np.float64)
    return out


def _num(x: float | None) -> float | None:
    return None if x is None or not math.isfinite(x) else float(x)


def _threshold(contract: EvaluationContract) -> tuple[float, str]:
    if isinstance(contract.min_improvement, Unknown):
        return 0.0, "0 (the contract's min_improvement is pending)"
    return float(contract.min_improvement), f"{float(contract.min_improvement):g} (contract min_improvement)"


def _problems(contract: EvaluationContract, truth: DevTruth) -> list[str]:
    kind = CASE_KIND[truth.case]
    found = sample_problems(kind, truth.y_true, contract.min_samples, blocks=truth.blocks)
    return [f"{code}: {detail}" for code, detail in found]


def measure(
    contract: EvaluationContract, truth: DevTruth, scores: np.ndarray, *, seed: int, label: str
) -> dict[str, Any]:
    metric = check_metric(contract.primary_metric, truth.case)
    problems = _problems(contract, truth)
    sampler, why = sampler_for(contract.ci, len(truth.y_true), None, truth.blocks, None)
    if sampler is None:
        return {
            "name": metric.name,
            "value": None,
            "low": None,
            "high": None,
            "problems": [*problems, f"evidence_missing: {why}"],
        }
    iv = metric_interval(
        metric.fn,
        truth.y_true,
        scores,
        sampler=sampler,
        resamples=contract.ci.resamples,
        level=contract.ci.level,
        seed=seed,
        label=label,
    )
    if iv.reason:
        problems.append(f"metric_undefined: {iv.reason}")
    return {
        "name": metric.name,
        "direction": metric.direction,
        "value": _num(iv.value),
        "low": _num(iv.low),
        "high": _num(iv.high),
        "level": iv.level,
        "method": iv.method,
        "resamples": iv.resamples,
        "rows": len(truth.y_true),
        "problems": problems,
    }


def compare(
    contract: EvaluationContract,
    truth: DevTruth,
    candidate: np.ndarray,
    incumbent: np.ndarray,
    *,
    min_effect: float,
    seed: int,
    label: str,
) -> dict[str, Any]:
    """Candidate vs incumbent on the same resampled dev rows; adoption and the hypothesis verdict."""
    metric = check_metric(contract.primary_metric, truth.case)
    problems = _problems(contract, truth)
    threshold, threshold_note = _threshold(contract)
    sampler, why = sampler_for(contract.ci, len(truth.y_true), None, truth.blocks, None)
    if sampler is None:
        problems.append(f"evidence_missing: {why}")
        return {
            "adopt": False,
            "verdict": "inconclusive",
            "threshold": threshold,
            "threshold_note": threshold_note,
            "problems": problems,
            "candidate": None,
            "incumbent": None,
            "delta": None,
        }
    p = paired_interval(
        metric.fn,
        truth.y_true,
        candidate,
        incumbent,
        direction=metric.direction,
        sampler=sampler,
        resamples=contract.ci.resamples,
        level=contract.ci.level,
        seed=seed,
        label=label,
    )
    for name, iv in (("candidate", p.candidate), ("incumbent", p.baseline), ("delta", p.delta)):
        if iv.reason:
            problems.append(f"metric_undefined: {name}: {iv.reason}")

    def iv_dict(iv: Any) -> dict[str, Any]:
        return {"value": _num(iv.value), "low": _num(iv.low), "high": _num(iv.high)}

    delta = iv_dict(p.delta)
    usable = not problems and delta["low"] is not None and delta["high"] is not None
    adopt = bool(usable and delta["low"] > threshold)
    v = verdict(min_effect, delta["low"], delta["high"], delta["value"]) if usable else "inconclusive"
    return {
        "metric": metric.name,
        "direction": metric.direction,
        "level": p.delta.level,
        "method": p.delta.method,
        "resamples": p.delta.resamples,
        "rows": len(truth.y_true),
        "candidate": iv_dict(p.candidate),
        "incumbent": iv_dict(p.baseline),
        "delta": delta,
        "threshold": threshold,
        "threshold_note": threshold_note,
        "adopt": adopt,
        "verdict": v,
        "problems": problems,
    }
