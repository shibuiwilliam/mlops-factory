"""Trusted-side dev evaluation inputs for the NLP case (U06, for G01 threshold drafts and the dev gate).

Joins the saved dev predictions (`.factory/work/nlp_demo/predictions/<model>/dev.parquet`, no labels, no
text) with the dev labels (spam = 1), the length-slice masks and the duplicate groups (the contract's
CI cluster key) from the D02 split. Slice definitions come from the evaluation contract and are
parsed strictly (`<length> < b`, `a <= <length> < b`, `<length> >= a`, where `<length>` is the
contract's word for the number of characters, `_LEN`); they are never evaluated as code and must
still be the bounds the train stage reports (`text.LENGTH_SLICES`). `metric_params` passes the
frozen dev threshold to `ham_false_positive_rate`. Only arrays leave this module (lengths are used
for masks; texts are not returned); nothing is printed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from mlops_factory.cases.nlp_demo import BASELINE_DIR, CASE, MODEL_DIRS, MODELS
from mlops_factory.cases.nlp_demo import text as tx
from mlops_factory.contracts.contracts import EvaluationContract
from mlops_factory.paths import FactoryPaths

_LEN = "文字数"
_LT = re.compile(rf"^\s*{_LEN}\s*<\s*(\d+)\s*$")
_GE = re.compile(rf"^\s*{_LEN}\s*>=\s*(\d+)\s*$")
_RANGE = re.compile(rf"^\s*(\d+)\s*<=\s*{_LEN}\s*<\s*(\d+)\s*$")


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
    clusters: np.ndarray  # dup_group: the evaluation contract's cluster bootstrap key
    threshold: float  # the dev-chosen cut frozen into the candidate
    metric_params: dict[str, dict[str, float]] = field(default_factory=dict)


def parse_slice(definition: str) -> tuple[int, int | None]:
    """`(lower inclusive, upper exclusive or None)` in characters, or EvalDataError."""
    if m := _LT.match(definition):
        return 0, int(m.group(1))
    if m := _GE.match(definition):
        return int(m.group(1)), None
    if m := _RANGE.match(definition):
        lo, hi = int(m.group(1)), int(m.group(2))
        if lo < hi:
            return lo, hi
    raise EvalDataError(f"unsupported slice definition {definition!r}")


def slice_masks(contract: EvaluationContract, lengths: np.ndarray) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    declared = {name: (lo, hi) for name, lo, hi in tx.LENGTH_SLICES}
    for spec in contract.slices:
        lo, hi = parse_slice(spec.definition)
        if declared.get(spec.name) != (lo, hi):
            raise EvalDataError(f"slice {spec.name} is not the length slice the train stage reports")
        out[spec.name] = (lengths >= lo) & (lengths < hi if hi is not None else True)
    return out


def dev_inputs(root: Path, model: str, contract: EvaluationContract) -> DevEvalInputs:
    """`model`: a model directory (`tfidf`, `minilm`), its contract id, or `baseline` (the CLI default)."""
    model = BASELINE_DIR if model == "baseline" else MODEL_DIRS.get(model, model)
    if model not in MODELS:
        raise EvalDataError(f"unknown model {model!r}; choose from {sorted(MODELS)}")
    paths = FactoryPaths(root)
    source = paths.work / CASE / "predictions" / model / "dev.parquet"
    pred = pd.read_parquet(source, columns=["row_id", "score"])
    dev = pd.read_parquet(
        paths.data / "splits" / CASE / "dev.parquet", columns=[tx.ROW_ID, tx.TARGET, tx.TEXT, tx.GROUP]
    )
    pred["row_id"] = pred["row_id"].astype(str)
    dev[tx.ROW_ID] = dev[tx.ROW_ID].astype(str)
    if pred["row_id"].duplicated().any() or set(pred["row_id"]) != set(dev[tx.ROW_ID]):
        raise EvalDataError(f"{model}: dev predictions do not cover the dev split exactly once")
    dev["n_chars"] = tx.char_lengths(dev[tx.TEXT].tolist())
    joined = pred.merge(dev.drop(columns=[tx.TEXT]), on="row_id", how="inner", validate="one_to_one")
    doc = json.loads((paths.work / CASE / "model" / model / "threshold.json").read_text())
    threshold = float(doc["threshold"])
    return DevEvalInputs(
        model=model,
        source=source,
        row_ids=joined["row_id"].to_numpy(),
        y_true=tx.labels(joined[tx.TARGET]),
        scores=joined["score"].astype(np.float64).to_numpy(),
        slices=slice_masks(contract, joined["n_chars"].to_numpy(dtype=np.int64)),
        clusters=joined[tx.GROUP].astype(str).to_numpy(),
        threshold=threshold,
        metric_params={"ham_false_positive_rate": {"threshold": threshold}},
    )
