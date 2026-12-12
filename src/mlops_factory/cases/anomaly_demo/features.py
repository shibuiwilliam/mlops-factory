"""Input columns of the anomaly case and their fixed encoding (U01).

The allowed inputs come from the data contract (`role: feature`); the contract's forbidden,
target and id columns (UDI, Product ID, the failure-mode columns TWF/HDF/PWF/OSF/RNF and the
target `Machine failure`) are dropped *explicitly* before anything is selected, and the result
is checked again, so a leak needs two independent mistakes.

Encoding (`PREPROCESS_VERSION`): the five numeric readings as float64, then `Type` one-hot over
the fixed category list L/M/H. A category outside the list is rejected (never mapped to zeros),
and so is a missing or non-finite reading. Nothing is fitted here, so there is nothing to re-fit
at inference time.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.canonical import digest_json
from mlops_factory.contracts.contracts import DataContract
from mlops_factory.contracts.registry import load_document
from mlops_factory.data import validate as va

PREPROCESS_VERSION = "anomaly-features/1"
TYPE_COLUMN = "Type"
TYPE_CATEGORIES: tuple[str, ...] = ("L", "M", "H")
NUMERIC_COLUMNS: tuple[str, ...] = (
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
)
INPUT_COLUMNS: tuple[str, ...] = (TYPE_COLUMN, *NUMERIC_COLUMNS)
TARGET = "Machine failure"
# declared again here (and checked against the contract) so a contract edit cannot silently
# turn one of them into a feature
FORBIDDEN_COLUMNS: tuple[str, ...] = ("UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF", TARGET)
ENCODED_NAMES: tuple[str, ...] = (*NUMERIC_COLUMNS, *(f"Type={c}" for c in TYPE_CATEGORIES))
ROW_ID = "row_id"
# A made-up, typical reading (not a data row): warm-up input and the MLflow signature example.
EXAMPLE_RECORD: dict[str, Any] = {
    "Type": "L",
    "Air temperature [K]": 300.0,
    "Process temperature [K]": 310.0,
    "Rotational speed [rpm]": 1500.0,
    "Torque [Nm]": 40.0,
    "Tool wear [min]": 100.0,
}


class FeatureError(ValueError):
    """The frame cannot be turned into model inputs (missing columns, unknown Type, NaN...)."""


def load_contract(root: Path) -> DataContract:
    doc = load_document(root / "contracts" / "cases" / "anomaly_demo" / "data.yaml", expect=DataContract)
    assert isinstance(doc, DataContract)
    return doc


def check_contract(contract: DataContract, features: Sequence[str]) -> None:
    """The configured feature list must be exactly the contract's feature columns this encoding
    knows, and none of them forbidden. Raises `LeakageError` / `FeatureError`."""
    va.check_feature_columns(features, contract)  # forbidden/target/id -> LeakageError
    missing_forbidden = sorted(set(FORBIDDEN_COLUMNS) - set(contract.forbidden_features))
    if missing_forbidden:
        raise va.LeakageError(f"data contract no longer declares {missing_forbidden} as forbidden")
    declared = [c.name for c in contract.columns if c.role == "feature"]
    if sorted(features) != sorted(INPUT_COLUMNS) or sorted(declared) != sorted(INPUT_COLUMNS):
        raise FeatureError(
            f"features {list(features)} / contract features {declared} differ from the "
            f"{PREPROCESS_VERSION} inputs {list(INPUT_COLUMNS)}"
        )


def spec() -> dict[str, Any]:
    """The preprocessing description stored next to every model (`preprocess.json`)."""
    return {
        "version": PREPROCESS_VERSION,
        "inputs": [
            {"name": TYPE_COLUMN, "dtype": "category", "categories": list(TYPE_CATEGORIES)},
            *({"name": c, "dtype": "float"} for c in NUMERIC_COLUMNS),
        ],
        "encoded": list(ENCODED_NAMES),
        "dropped": list(FORBIDDEN_COLUMNS),
        "unknown_category": "reject",
        "non_finite": "reject",
    }


def spec_digest() -> str:
    return digest_json(spec())


def select(frame: pd.DataFrame) -> pd.DataFrame:
    """Model inputs of a frame: forbidden columns dropped first, then the allowed columns."""
    view = frame.drop(columns=[c for c in FORBIDDEN_COLUMNS if c in frame.columns])
    missing = [c for c in INPUT_COLUMNS if c not in view.columns]
    if missing:
        raise FeatureError(f"missing input columns {missing}")
    out = view.loc[:, list(INPUT_COLUMNS)]
    leaked = sorted(set(out.columns) & set(FORBIDDEN_COLUMNS))
    if leaked:  # pragma: no cover - guarded by construction; kept as a second, independent check
        raise va.LeakageError(f"forbidden columns reached the model inputs: {leaked}")
    return out


def encode(inputs: pd.DataFrame) -> np.ndarray:
    """(n, 8) float64 matrix in `ENCODED_NAMES` order. Rejects unknown Type and non-finite values."""
    unknown = sorted({str(v) for v in inputs[TYPE_COLUMN] if v not in TYPE_CATEGORIES})
    if unknown:
        raise FeatureError(f"unknown {TYPE_COLUMN} values {unknown}; known {list(TYPE_CATEGORIES)}")
    try:
        numeric = inputs.loc[:, list(NUMERIC_COLUMNS)].to_numpy(dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise FeatureError(f"numeric inputs are not numbers: {exc}") from exc
    if not np.isfinite(numeric).all():
        bad = [NUMERIC_COLUMNS[j] for j in range(numeric.shape[1]) if not np.isfinite(numeric[:, j]).all()]
        raise FeatureError(f"missing or non-finite values in {bad}")
    types = inputs[TYPE_COLUMN].to_numpy()
    onehot = np.stack([(types == c).astype(np.float64) for c in TYPE_CATEGORIES], axis=1)
    return np.concatenate([numeric, onehot], axis=1)


def encode_records(records: Sequence[Mapping[str, Any]]) -> np.ndarray:
    """Encode already validated records (see `predictor.AnomalyPredictor.validate`)."""
    if not records:
        return np.zeros((0, len(ENCODED_NAMES)), dtype=np.float64)
    numeric = np.array([[float(r[c]) for c in NUMERIC_COLUMNS] for r in records], dtype=np.float64)
    onehot = np.array(
        [[1.0 if r[TYPE_COLUMN] == c else 0.0 for c in TYPE_CATEGORIES] for r in records], dtype=np.float64
    )
    return np.concatenate([numeric, onehot], axis=1)


def is_finite_number(value: object) -> bool:
    """A JSON-style number: int/float (numpy scalars included), not bool, finite."""
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | float | np.integer | np.floating):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):  # a huge int that has no float value
        return False


def normal_rows(frame: pd.DataFrame) -> pd.Series:
    """Boolean mask of train rows that may be fitted: labelled normal (`Machine failure == 0`).

    A missing or unexpected label is a data violation, never treated as normal."""
    if TARGET not in frame.columns:
        raise FeatureError(f"{TARGET} is needed to select the normal train rows")
    y = frame[TARGET]
    bad = ~y.isin([0, 1])
    if bad.any():
        raise FeatureError(f"{int(bad.sum())} train rows have a label other than 0/1")
    return y == 0


def rows_digest(row_ids: pd.Series) -> str:
    """Digest of a set of row ids (order-free), as in `data.validate.FitRecord`."""
    return digest_json(sorted(map(str, row_ids)))
