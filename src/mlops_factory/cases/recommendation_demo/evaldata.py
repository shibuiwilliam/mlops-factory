"""Dev evaluation inputs of the recommendation case (U04) for the G01 threshold drafts.

Joins a saved dev prediction file (`.factory/work/recommendation_demo/predictions/<model>/dev.parquet`:
subject id, ranked items; no truth) with the truth derived here from the D02 dev split: each
dev customer's first dev basket and its distinct stock codes (items outside the train catalog
included, so they count as misses). Subjects are not split row ids, so `dev_row_ids` is the set
of subject ids derived from the dev split, and every prediction row must be one of them.

- `y_true`: object array, one list of relevant items per subject;
- `scores`: object array, the ranked item lists (the metric library's `y_pred` for ranking);
- `slices`: `known_customers` / `cold_start` (cleaned train lines of the customer exist or not);
- `clusters`: the customer of each subject (the contract's `ci.cluster_key: CustomerID`);
- `metric_params`: `catalog_coverage.catalog_size` from the model's `train.json`.
Only arrays leave this module; nothing is printed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from mlops_factory.cases.recommendation_demo import CASE, MODEL_DIRS, MODELS
from mlops_factory.cases.recommendation_demo import data as dt
from mlops_factory.contracts.contracts import EvaluationContract
from mlops_factory.evaluation import metrics as lib
from mlops_factory.paths import FactoryPaths

SLICE_COLUMNS = {"known_customers": True, "cold_start": False}


class EvalDataError(ValueError):
    pass


@dataclass(frozen=True)
class DevEvalInputs:
    model: str
    source: Path
    row_ids: np.ndarray
    y_true: np.ndarray
    scores: np.ndarray
    slices: dict[str, np.ndarray]
    clusters: np.ndarray
    metric_params: dict[str, dict[str, float]]
    dev_row_ids: frozenset[str]
    catalog_size: int
    outside_catalog_items: int
    relevant_items: int = 0
    notes: tuple[str, ...] = field(default_factory=tuple)


def dev_inputs(root: Path, model: str, contract: EvaluationContract) -> DevEvalInputs:
    model_dir = MODEL_DIRS.get(model, model)
    if model_dir not in MODELS:
        raise EvalDataError(f"unknown model {model!r}; choose from {sorted(MODELS)}")
    unknown = sorted({s.name for s in contract.slices} - set(SLICE_COLUMNS))
    if unknown:
        raise EvalDataError(f"slices {unknown} are not defined by this adapter")
    paths = FactoryPaths(root)
    source = paths.work / CASE / "predictions" / model_dir / "dev.parquet"
    pred = pd.read_parquet(source, columns=["row_id", "items"])
    split_dir = paths.data / "splits" / CASE
    cols = list(dt.LINE_COLUMNS)  # the free-text Description is not read
    train = dt.check_lines(pd.read_parquet(split_dir / "train.parquet", columns=cols), "train split")
    dev = dt.check_lines(pd.read_parquet(split_dir / "dev.parquet", columns=cols), "dev split")
    kept, _ = dt.clean(train)
    subjects = dt.dev_subjects(dev, set(kept["CustomerID"].astype(str)))
    frame = subjects.frame.assign(relevant=subjects.relevant)
    pred["row_id"] = pred["row_id"].astype(str)
    ids = set(frame["subject_id"])
    if pred["row_id"].duplicated().any() or set(pred["row_id"]) != ids:
        raise EvalDataError(f"{model_dir}: dev predictions do not cover the dev subjects exactly once")
    joined = pred.merge(frame, left_on="row_id", right_on="subject_id", how="inner", validate="one_to_one")
    doc = json.loads((paths.work / CASE / "model" / model_dir / "train.json").read_text())
    size = int(doc["fit"]["catalog_size"])
    catalog = set(map(str, kept["StockCode"]))
    relevant = [list(r) for r in joined["relevant"]]
    return DevEvalInputs(
        model=model_dir,
        source=source,
        row_ids=joined["row_id"].to_numpy(dtype=object),
        y_true=lib.as_ranking_array(relevant),
        scores=lib.as_ranking_array([list(map(str, r)) for r in joined["items"]]),
        slices={name: (joined["known"] == want).to_numpy(dtype=bool) for name, want in SLICE_COLUMNS.items()},
        clusters=joined["customer"].astype(str).to_numpy(dtype=object),
        metric_params={"catalog_coverage": {"catalog_size": float(size)}},
        dev_row_ids=frozenset(ids),
        catalog_size=size,
        outside_catalog_items=sum(1 for r in relevant for item in r if item not in catalog),
        relevant_items=sum(len(r) for r in relevant),
    )
