"""Saved acceptance predictions: the store the evaluator computes its metrics from (G02; V11).

    store_predictions(paths, case, row_ids, values, column)  -> digest   (written once, no labels)
    read_predictions(paths, case, digest)                    -> DataFrame (digest re-checked)
    saved_values(paths, case, digest, row_ids, column)       -> np.ndarray aligned with `row_ids`
    same_values(a, b)                                        -> True when two prediction arrays are equal
    baseline_note(digest) / baseline_predictions(reasons)    the report note that names the baseline's file

Since evaluator version 2 (`bundle.LAYOUT`), an acceptance run stores each model's predictions here
first and then computes the gate from the values read back from the stored file (a difference from
what the model returned is a `SavedPredictionsError`, never a report), so a report's metrics are, by
construction, the metrics of its stored predictions. `recheck` recomputes an existing report (of
either evaluator version) from the same files without running any candidate.

A file holds `row_id` and one prediction column, never a label. The values keep their type: floats
(scores, forecasts), integers (vision labels) or lists of item ids (recommendation, read back as one
list per row). Nothing here prints; errors name digests and counts only.
"""

from __future__ import annotations

import io
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from mlops_factory.canonical import digest_bytes, digest_file, is_digest
from mlops_factory.evaluation.metrics import as_ranking_array
from mlops_factory.lineage.docs import LineageError, write_once
from mlops_factory.paths import FactoryPaths

ROW_ID = "row_id"
_BASELINE_NOTE = re.compile(
    r"^note: baseline predictions (sha256:[0-9a-f]{64}) \(same rows, same evaluator run\)$"
)


class SavedPredictionsError(LineageError):
    """Stored predictions are missing, do not match their digest or do not cover the rows."""


def predictions_path(paths: FactoryPaths, case: str, digest: str) -> Path:
    if not is_digest(digest):
        raise ValueError(f"not a digest: {digest!r}")
    return paths.operator / "evaluations" / case / "predictions" / f"{digest.removeprefix('sha256:')}.parquet"


def store_predictions(
    paths: FactoryPaths, case: str, row_ids: Sequence[str], values: np.ndarray, column: str
) -> str:
    """Write `row_id` + prediction (no labels) once, content-addressed; returns the file digest."""
    frame = pd.DataFrame({ROW_ID: pd.Series(list(row_ids), dtype="string"), column: values})
    buf = io.BytesIO()
    frame.to_parquet(buf, index=False)
    data = buf.getvalue()
    digest = digest_bytes(data)
    write_once(predictions_path(paths, case, digest), data)
    return digest


def read_predictions(paths: FactoryPaths, case: str, digest: str) -> pd.DataFrame:
    """Stored acceptance predictions, after re-checking the file digest (operator/G03 use)."""
    path = predictions_path(paths, case, digest)
    if digest_file(path) != digest:
        raise LineageError(f"acceptance predictions {digest} do not match their content")
    return pd.read_parquet(path)


def saved_values(
    paths: FactoryPaths, case: str, digest: str, row_ids: Sequence[str], column: str
) -> np.ndarray:
    """The stored prediction column, in the order of `row_ids` (which must be exactly the stored rows)."""
    try:
        frame = read_predictions(paths, case, digest)
    except (LineageError, OSError, ValueError) as exc:
        raise SavedPredictionsError(
            f"stored predictions {digest} are unreadable: {type(exc).__name__}"
        ) from exc
    if list(frame.columns) != [ROW_ID, column]:
        raise SavedPredictionsError(f"stored predictions {digest} do not hold the column {column!r}")
    stored = [str(v) for v in frame[ROW_ID].tolist()]
    if stored != [str(r) for r in row_ids]:
        raise SavedPredictionsError(
            f"stored predictions {digest} cover {len(stored)} rows, not the {len(row_ids)} rows evaluated"
        )
    col = frame[column]
    if col.dtype == object:
        # lists of items come back as one array per row: as lists again (one list per subject)
        return as_ranking_array([] if v is None else list(v) for v in col.tolist())
    return np.asarray(col.to_numpy())


def same_values(a: np.ndarray, b: np.ndarray) -> bool:
    """Exactly equal prediction arrays (same length, equal values; lists compared item by item)."""
    if a.shape != b.shape:
        return False
    if a.dtype == object or b.dtype == object:
        return all(list(x) == list(y) for x, y in zip(a.tolist(), b.tolist(), strict=True))
    if a.dtype.kind != b.dtype.kind:
        return False
    return bool(np.array_equal(a, b))


def baseline_note(digest: str) -> str:
    """The report note naming the baseline's stored predictions (the text of evaluator version 1)."""
    return f"note: baseline predictions {digest} (same rows, same evaluator run)"


def baseline_predictions(reasons: Sequence[str]) -> str | None:
    """The baseline's stored predictions named by a report's notes (None: an initial evaluation)."""
    found = [str(m.group(1)) for r in reasons if (m := _BASELINE_NOTE.match(r)) is not None]
    if len(found) > 1:
        raise SavedPredictionsError("the report names more than one baseline prediction file")
    return found[0] if found else None
