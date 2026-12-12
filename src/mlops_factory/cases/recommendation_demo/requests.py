"""Agent-side request builder of the recommendation case (rules R1–R3, `interfaces/cases.py`).

Used for the dev parity check (U04-S7), batch inputs and tests; the trusted acceptance side (G04)
implements the same rules with its own code. From a frame of invoice lines (any source, *not*
cleaned: rule R2) and subjects `(customer, as_of)`:

- R1: the customer's own lines with `InvoiceDate < as_of`, ascending by `(InvoiceDate, InvoiceNo)`
  (a stable sort, so lines of one invoice keep their file order), at most
  `RECO_MAX_HISTORY_LINES`, the most recent ones when longer;
- R2: cancellations, non-positive quantities or prices and non-product codes are passed as they
  are (the model's policy decides);
- R3: a subject without a customer id gets `customer_id = null` and an empty history.

`country` is the Country of the customer's latest line before `as_of` (null without one); the
predicted basket's own Country is not used. Times are written with `canonical_time`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd
import pyarrow as pa

from mlops_factory.interfaces.cases import RECO_DEFAULT_K, RECO_MAX_HISTORY_LINES, canonical_time

LINE_FIELDS = ("invoice_no", "invoice_date", "stock_code", "quantity", "unit_price")
HISTORY_TYPE = pa.list_(
    pa.struct(
        [
            pa.field("invoice_no", pa.string()),
            pa.field("invoice_date", pa.string()),
            pa.field("stock_code", pa.string()),
            pa.field("quantity", pa.int64()),
            pa.field("unit_price", pa.float64()),
        ]
    )
)
REQUEST_SCHEMA = pa.schema(
    [
        pa.field("row_id", pa.string(), nullable=False),
        pa.field("customer_id", pa.string()),
        pa.field("country", pa.string()),
        pa.field("as_of", pa.string()),
        pa.field("k", pa.int64()),
        pa.field("history", HISTORY_TYPE),
    ]
)


class RequestBuilder:
    """Groups the lines by customer once; `request()` builds one record."""

    def __init__(self, lines: pd.DataFrame, *, limit: int = RECO_MAX_HISTORY_LINES) -> None:
        frame = lines.loc[
            :, ["InvoiceNo", "StockCode", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"]
        ].copy()
        frame = frame[frame["CustomerID"].notna()]
        frame["CustomerID"] = frame["CustomerID"].astype(str)
        frame["InvoiceDate"] = pd.to_datetime(frame["InvoiceDate"], utc=True)
        frame["InvoiceNo"] = frame["InvoiceNo"].astype(str)
        self._by_customer = {
            str(c): g.sort_values(["InvoiceDate", "InvoiceNo"], kind="stable")
            for c, g in frame.groupby("CustomerID", sort=False)
        }
        self.limit = int(limit)

    def history(self, customer: str | None, as_of: pd.Timestamp) -> tuple[list[dict[str, Any]], str | None]:
        if customer is None:
            return [], None
        lines = self._by_customer.get(str(customer))
        if lines is None:
            return [], None
        before = lines[lines["InvoiceDate"] < as_of]
        if before.empty:
            return [], None
        country = before["Country"].iloc[-1]
        recent = before.tail(self.limit)
        out = [
            {
                "invoice_no": str(inv),
                "invoice_date": canonical_time(ts),
                "stock_code": str(code),
                "quantity": int(qty),
                "unit_price": float(price),
            }
            for inv, ts, code, qty, price in zip(
                recent["InvoiceNo"],
                recent["InvoiceDate"],
                recent["StockCode"],
                recent["Quantity"],
                recent["UnitPrice"],
                strict=True,
            )
        ]
        return out, (None if pd.isna(country) else str(country))

    def request(self, customer: str | None, as_of: pd.Timestamp, k: int = RECO_DEFAULT_K) -> dict[str, Any]:
        ts = pd.Timestamp(as_of)
        ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
        history, country = self.history(None if customer is None else str(customer), ts)
        return {
            "customer_id": None if customer is None else str(customer),
            "country": country,
            "as_of": canonical_time(ts),
            "k": int(k),
            "history": history,
        }


def build_requests(
    lines: pd.DataFrame,
    subjects: Sequence[tuple[str | None, pd.Timestamp]],
    *,
    k: int = RECO_DEFAULT_K,
    limit: int = RECO_MAX_HISTORY_LINES,
) -> list[dict[str, Any]]:
    builder = RequestBuilder(lines, limit=limit)
    return [builder.request(c, t, k) for c, t in subjects]


def requests_table(row_ids: Sequence[str], requests: Sequence[dict[str, Any]]) -> pa.Table:
    """A batch input (S03): `row_id` + the request fields with explicit Arrow types."""
    rows = [{"row_id": str(r), **req} for r, req in zip(row_ids, requests, strict=True)]
    return pa.Table.from_pylist(rows, schema=REQUEST_SCHEMA)
