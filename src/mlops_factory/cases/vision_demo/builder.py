"""Agent-side request builder of the vision case (rule V1, ADR-0034).

Builds `{"image_png": <standard base64 of a 28x28 8-bit grayscale PNG>}` records from uint8 image
arrays, for the dev parity check (Predictor on built requests == dev prediction file), batch inputs
and tests. The trusted acceptance side (G04, `mlops_factory.evaluation`) has its own builder and
does not import this one. A record never carries the row id or the label.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from mlops_factory.cases.vision_demo import SIZE
from mlops_factory.cases.vision_demo.png import encode_base64

FIELD = "image_png"
ROW_ID = "row_id"


def request_record(image: np.ndarray) -> dict[str, str]:
    return {FIELD: encode_base64(image)}


def request_records(images: np.ndarray) -> list[dict[str, str]]:
    arr = np.asarray(images)
    if arr.ndim != 3 or arr.shape[1:] != (SIZE, SIZE) or arr.dtype != np.uint8:
        raise ValueError(f"images must be an (n, {SIZE}, {SIZE}) uint8 array")
    return [request_record(arr[i]) for i in range(arr.shape[0])]


def blank_record() -> dict[str, str]:
    """A generated all-black image (warm-up, signature examples): not data."""
    return request_record(np.zeros((SIZE, SIZE), dtype=np.uint8))


def batch_table(images: np.ndarray, row_ids: Sequence[str]) -> object:
    """A batch input (S03): `row_id` (string) + `image_png` (string), one row per image."""
    import pyarrow as pa

    records = request_records(images)
    if len(records) != len(row_ids):
        raise ValueError("row ids are not aligned with the images")
    return pa.table(
        {
            ROW_ID: pa.array([str(r) for r in row_ids], type=pa.string()),
            FIELD: pa.array([r[FIELD] for r in records], type=pa.string()),
        }
    )
