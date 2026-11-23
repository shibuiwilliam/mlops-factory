"""Trusted-side inputs of an explanation: contracts and the dev split of a frozen candidate (E01).

Nothing here imports the agent-side case packages (`mlops_factory.cases`). The dev rows come from
the split manifest the candidate names (`CandidateManifest.split_manifest`, kept in the lineage store
by R02): the dev file's bytes are read once and their digest is compared with the manifest entry, so
a file changed after the freeze is refused. The data contract must be the one the candidate was
trained with (its digest is in `CandidateManifest.contracts["data"]`).
"""

from __future__ import annotations

import io
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.canonical import digest_bytes, digest_json
from mlops_factory.contracts.contracts import DataContract, EvaluationContract
from mlops_factory.contracts.manifests import CandidateManifest, DataManifest
from mlops_factory.contracts.registry import DocumentError, load_document
from mlops_factory.evaluation.bootstrap import rng_for
from mlops_factory.explain.scoring import ExplanationError
from mlops_factory.lineage.docs import DocStore, LineageError, data_base
from mlops_factory.paths import FactoryPaths

ROW_ID = "row_id"
SAMPLE_SIZES: dict[str, int] = {"lite": 200, "standard": 1000, "extended": 5000}


@dataclass(frozen=True)
class Contracts:
    data: DataContract
    data_digest: str
    evaluation: EvaluationContract
    evaluation_digest: str


def contract_path(paths: FactoryPaths, case: str, kind: str) -> Path:
    return paths.root / "contracts" / "cases" / case / f"{kind}.yaml"


def case_contracts(paths: FactoryPaths, manifest: CandidateManifest) -> Contracts:
    """The data contract the candidate was frozen with, and the case's current evaluation contract."""
    case = manifest.case
    try:
        data = load_document(contract_path(paths, case, "data"), expect=DataContract)
        evaluation = load_document(contract_path(paths, case, "evaluation"), expect=EvaluationContract)
    except (DocumentError, OSError) as exc:
        raise ExplanationError(f"contracts of case {case!r} cannot be read: {exc}") from exc
    assert isinstance(data, DataContract) and isinstance(evaluation, EvaluationContract)
    if data.case != case or evaluation.case != case:
        raise ExplanationError(f"contracts are not for case {case!r}")
    data_digest = data.content_digest()
    frozen = manifest.contracts.get("data")
    if frozen != data_digest:
        raise ExplanationError(
            f"the data contract of {case} ({data_digest}) is not the one the candidate was frozen with "
            f"({frozen}); explain under the contract version the candidate used"
        )
    return Contracts(data, data_digest, evaluation, evaluation.content_digest())


def split_manifest(paths: FactoryPaths, manifest: CandidateManifest) -> DataManifest:
    try:
        split = DocStore.for_paths(paths).get(manifest.split_manifest, DataManifest)
    except LineageError as exc:
        raise ExplanationError(f"split manifest of the candidate is unavailable: {exc}") from exc
    if split.kind not in ("split", "derived") or (split.case is not None and split.case != manifest.case):
        raise ExplanationError(f"{split.asset_id} is not a split of case {manifest.case}")
    return split


def split_file(paths: FactoryPaths, manifest: CandidateManifest, rel: str) -> tuple[bytes, str]:
    """Verified bytes of one file of the candidate's split (path relative to the manifest's base)."""
    split = split_manifest(paths, manifest)
    entry = next((f for f in split.files if f.path == rel), None)
    if entry is None:
        raise ExplanationError(f"the candidate's split manifest lists no {rel}")
    path = data_base(paths, split) / entry.path
    if path.is_symlink() or not path.is_file():
        raise ExplanationError(f"{rel} of the candidate's split is missing")
    data = path.read_bytes()
    if digest_bytes(data) != entry.digest:
        raise ExplanationError(f"{rel} changed after the split was recorded (digest mismatch); refused")
    return data, entry.digest


def dev_file(case: str) -> str:
    return f"data/splits/{case}/dev.parquet"


def feature_columns(data: DataContract) -> list[tuple[str, str]]:
    """(name, dtype) of the contract's request inputs: role `feature`, never forbidden/target/id."""
    cols = [(c.name, str(c.dtype)) for c in data.columns if c.role == "feature"]
    forbidden = set(data.forbidden_features) | {data.label.column, data.row_id, ROW_ID}
    leaked = sorted(n for n, _ in cols if n in forbidden)
    if leaked or not cols:
        raise ExplanationError(f"data contract feature list is unusable (forbidden: {leaked})")
    return cols


def convert(value: Any, dtype: str) -> Any:
    """A request value from a stored cell (None for a missing value; the predictor then rejects it)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if dtype in ("category", "str", "text"):
        return str(value)
    if dtype == "float":
        return float(value)
    if dtype == "int":
        return int(value)
    if dtype == "bool":
        return bool(value)
    raise ExplanationError(f"dtype {dtype!r} has no request conversion")


def strict_value(value: Any, dtype: str, name: str) -> Any:
    """A caller-supplied request value, checked on the trusted side (no coercion of a wrong type)."""
    if dtype in ("category", "str", "text"):
        if not isinstance(value, str):
            raise ExplanationError(f"{name}: must be a string")
        return value
    if dtype in ("float", "int"):
        ok = isinstance(value, int | float | np.integer | np.floating) and not isinstance(
            value, bool | np.bool_
        )
        if not ok or not math.isfinite(float(value)):
            raise ExplanationError(f"{name}: must be a finite number")
        return float(value) if dtype == "float" else int(value)
    if dtype == "bool":
        if not isinstance(value, bool):
            raise ExplanationError(f"{name}: must be a boolean")
        return value
    raise ExplanationError(f"dtype {dtype!r} has no request conversion")


def trusted_request(record: Any, columns: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """The request the explainer explains, built from a caller's record with the contract's feature
    columns only (exactly these fields, strictly typed); never the candidate's normalized output."""
    if not isinstance(record, Mapping):
        raise ExplanationError("a record must be an object")
    names = [n for n, _ in columns]
    extra = sorted(set(map(str, record)) - set(names))
    missing = [n for n in names if n not in record]
    if extra or missing:
        raise ExplanationError(
            f"record fields differ from the contract inputs (missing {missing}, {len(extra)} extra)"
        )
    return {n: strict_value(record[n], dtype, n) for n, dtype in columns}


def read_parquet(data: bytes, columns: Sequence[str], what: str) -> pd.DataFrame:
    try:
        frame = pd.read_parquet(io.BytesIO(data), columns=list(columns))
    except (OSError, ValueError, KeyError) as exc:
        raise ExplanationError(f"{what} is unreadable ({type(exc).__name__})") from exc
    frame[ROW_ID] = frame[ROW_ID].astype(str)
    if frame[ROW_ID].duplicated().any():
        raise ExplanationError(f"{what}: row ids are not unique")
    if frame.empty:
        raise ExplanationError(f"{what} has no rows")
    return frame


def sample_indices(n: int, size: int, seed: int) -> np.ndarray:
    """Positions of the sampled rows: all rows when `n <= size`, else `size` distinct positions drawn with
    the seed; ascending either way."""
    if n < 1 or size < 1:
        raise ExplanationError("nothing to sample")
    if n <= size:
        return np.arange(n)
    picked = rng_for(seed, "explain-sample").choice(n, size=size, replace=False)
    return np.sort(picked)


def rows_digest(row_ids: Sequence[str]) -> str:
    """Digest of a set of row ids (order-free), as in `data.validate.FitRecord`."""
    return digest_json(sorted(map(str, row_ids)))


def binary_labels(values: pd.Series, positive: object, what: str) -> np.ndarray:
    """0/1 labels (1 = the contract's positive value); a missing label is a data problem, never a
    negative, and an integer positive value requires 0/1 labels."""
    if values.isna().any():
        raise ExplanationError(f"{what}: {int(values.isna().sum())} rows have no label")
    if positive is None:
        raise ExplanationError(f"{what}: the data contract names no positive label value")
    if isinstance(positive, int) and not isinstance(positive, bool) and not bool(values.isin([0, 1]).all()):
        raise ExplanationError(f"{what}: labels other than 0/1")
    labels: np.ndarray = (values == positive).to_numpy(dtype=np.int64)
    return labels
