"""Agent-side request builder of the NLP case (U06; ADR-0034 "two independent builders").

A request record is exactly `{"text": <the stored text>}` (`interfaces/cases.py`, N1): no row id, no
label, no `dup_group`, no `message_id`, and the text unchanged (no trimming, no normalisation; the
Predictor decides validity). Used for the dev parity check, batch inputs and tests. The trusted
acceptance side (G04, `mlops_factory.evaluation`) builds its requests with its own code.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd
import pyarrow as pa

from mlops_factory.cases.nlp_demo import text as tx


def build_request(text: str) -> dict[str, Any]:
    return {tx.TEXT: text}


def build_requests(rows: pd.DataFrame | Iterable[str]) -> list[dict[str, Any]]:
    """One record per row of a split / features frame (its `text` column), or per text."""
    texts = rows[tx.TEXT].tolist() if isinstance(rows, pd.DataFrame) else list(rows)
    return [build_request(t) for t in texts]


def batch_input(frame: pd.DataFrame) -> pa.Table:
    """A batch (S03) input table: `row_id` (string) and `text`, in the frame's order."""
    return pa.table(
        {
            tx.ROW_ID: pa.array(frame[tx.ROW_ID].astype(str).tolist(), type=pa.string()),
            tx.TEXT: pa.array(frame[tx.TEXT].tolist(), type=pa.string()),
        }
    )
