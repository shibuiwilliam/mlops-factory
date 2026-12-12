"""Trusted-side dev evaluation inputs for the fraud case (U02; `factory eval propose-thresholds`).

Joins the saved dev predictions (`.factory/work/fraud_demo/predictions/<model>/dev.parquet`, no labels)
with the dev labels, on the trusted side, from the D02 split (`.factory/data/splits/fraud_demo/`), never
from the work area:
- labels: the latest version of each dev transaction's label events (the matured view). A dev row
  without any label event (a label that never arrived) is unknown: it is left out of `y_true` and the
  aligned arrays, and counted in `unlabelled_rows`; it is never a negative;
- slices (evaluation contract): `high_amount` = amount >= the 90th percentile of the train amounts;
  `new_customers` = fewer than 5 earlier transactions of the customer (train and dev);
- `clusters` = customer id (the contract's `ci.cluster_key`), `days` = UTC day (for the per-day cap);
- `metric_params`: `recall_at_daily_review_cap.review_cap` = the daily review cap frozen with the model
  (a proposal pending the business owner, see `threshold.json`).
Only arrays leave this module; nothing is printed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.cases.fraud_demo import STAGE_MODELS
from mlops_factory.cases.fraud_demo import features as ft
from mlops_factory.contracts.contracts import EvaluationContract
from mlops_factory.paths import FactoryPaths

CASE = "fraud_demo"


class EvalDataError(ValueError):
    pass


@dataclass(frozen=True)
class DevEvalInputs:
    model: str
    source: Path  # the dev prediction file (checked again by G01's dev-source rules)
    row_ids: np.ndarray
    y_true: np.ndarray
    scores: np.ndarray
    slices: dict[str, np.ndarray]
    clusters: np.ndarray
    days: np.ndarray
    threshold: float  # the dev-chosen cut frozen into the candidate
    daily_review_cap: int
    unlabelled_rows: int
    metric_params: dict[str, dict[str, float]] = field(default_factory=dict)
    notes: tuple[str, ...] = ()


def slice_masks(contract: EvaluationContract, masks: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for spec in contract.slices:
        if spec.name not in masks:
            raise EvalDataError(f"slice {spec.name}: not computed by the fraud adapter ({spec.definition!r})")
        out[spec.name] = masks[spec.name]
    return out


def dev_inputs(root: Path, model: str, contract: EvaluationContract) -> DevEvalInputs:
    if model not in STAGE_MODELS:
        raise EvalDataError(f"unknown model {model!r}; choose from {sorted(STAGE_MODELS)}")
    paths = FactoryPaths(root)
    split_dir = paths.data / "splits" / CASE
    source = paths.work / CASE / "predictions" / model / "dev.parquet"
    pred = pd.read_parquet(source, columns=["row_id", "score"])
    train = pd.read_parquet(split_dir / "train.parquet", columns=["row_id", *ft.INPUT_COLUMNS])
    dev = pd.read_parquet(split_dir / "dev.parquet", columns=["row_id", *ft.INPUT_COLUMNS])
    events = pd.read_parquet(split_dir / "dev_label_events.parquet", columns=list(ft.EVENT_COLUMNS))
    pred["row_id"] = pred["row_id"].astype(str)
    dev["row_id"] = dev["row_id"].astype(str)
    if pred["row_id"].duplicated().any() or set(pred["row_id"]) != set(dev["row_id"]):
        raise EvalDataError(f"{model}: dev predictions do not cover the dev split exactly once")
    known = ft.prepare(ft.concat([train, dev]), pd.DataFrame(columns=list(ft.EVENT_COLUMNS)))
    n_train = len(train)
    dev_pos = np.arange(n_train, len(known))
    cut = ft.high_amount_cut(known.amount[:n_train])
    prior = ft.prior_counts(known, dev_pos)
    # matured labels: the latest recorded version per dev transaction
    latest = (
        events.sort_values(["transaction_id", "version"], kind="mergesort").groupby("transaction_id").last()
    )
    frame = dev.assign(
        high_amount=dev[ft.AMOUNT].to_numpy(dtype=np.float64) >= cut,
        new_customers=prior <= ft.NEW_CUSTOMER_MAX_PRIOR,
        day=ft.day_codes(ft.to_us(dev[ft.TIME])),
        label=dev["row_id"].map(latest["label"]),
    )
    joined = pred.merge(frame, on="row_id", how="inner", validate="one_to_one")
    labelled = joined["label"].notna().to_numpy()
    use = joined.loc[labelled]
    doc: dict[str, Any] = json.loads((paths.work / CASE / "model" / model / "threshold.json").read_text())
    cap = int(doc["daily_review_cap"])
    masks = {name: use[name].to_numpy(dtype=bool) for name in ("high_amount", "new_customers")}
    return DevEvalInputs(
        model=model,
        source=source,
        row_ids=use["row_id"].to_numpy(),
        y_true=use["label"].astype(np.int64).to_numpy(),
        scores=use["score"].astype(np.float64).to_numpy(),
        slices=slice_masks(contract, masks),
        clusters=use[ft.CUSTOMER].astype(str).to_numpy(),
        days=use["day"].to_numpy(dtype=np.int64),
        threshold=float(doc["threshold"]),
        daily_review_cap=cap,
        unlabelled_rows=int((~labelled).sum()),
        metric_params={"recall_at_daily_review_cap": {"review_cap": float(cap)}},
        notes=(
            f"{int((~labelled).sum())} dev rows without an observed label are excluded (unknown, not 0)",
            f"daily_review_cap {cap} is {doc.get('review_cap_status')}",
        ),
    )
