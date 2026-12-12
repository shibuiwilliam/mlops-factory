"""The recommendation model's line policy (U04): which invoice lines count as purchases.

Requests carry the customer's lines *uncleaned* (rule R2 of `interfaces/cases.py`); cleaning is
this recorded policy, applied identically to the train lines and to every request history. Every
line gets at most one reason, the first that applies in `REASONS` order, so the counts partition
the excluded lines and their ratios add up:

1. `cancelled_invoice`: the invoice number starts with `C` (a cancellation, never a purchase);
2. `non_product_code`: a postage / fee / manual / test code (`NON_PRODUCT`, the same pattern the
   D02 split uses, checked in the tests);
3. `non_positive_quantity`: quantity <= 0 on a non-cancelled invoice;
4. `non_positive_price`: unit price <= 0;
5. `missing_customer_id`: train lines only (a request's lines are the customer's own).

Lines that pass are purchases. In a request, a purchase of an item outside the frozen train
catalog is not usable either (`outside_catalog`, counted separately): the model has nothing to
say about it, and it is never mapped onto another item. The free-text `Description` is not an
input of anything here.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

POLICY_VERSION = "recommendation-cleaning/1"
NON_PRODUCT = re.compile(r"^(POST|DOT|M|C2|D|S|B|PADS|BANK CHARGES|AMAZONFEE|CRUK|GIFT_.*|TEST.*)$", re.I)
CANCELLED = "cancelled_invoice"
NON_PRODUCT_CODE = "non_product_code"
NON_POSITIVE_QUANTITY = "non_positive_quantity"
NON_POSITIVE_PRICE = "non_positive_price"
MISSING_CUSTOMER = "missing_customer_id"
OUTSIDE_CATALOG = "outside_catalog"
LINE_REASONS: tuple[str, ...] = (CANCELLED, NON_PRODUCT_CODE, NON_POSITIVE_QUANTITY, NON_POSITIVE_PRICE)
REASONS: tuple[str, ...] = (*LINE_REASONS, MISSING_CUSTOMER)
KEPT = ""


def is_cancelled(invoice_no: str) -> bool:
    return invoice_no.strip().upper().startswith("C")


def is_non_product(stock_code: str) -> bool:
    return NON_PRODUCT.match(stock_code.strip()) is not None


def line_reason(invoice_no: str, stock_code: str, quantity: int, unit_price: float) -> str:
    """The exclusion reason of one request line, or `KEPT` ("")."""
    if is_cancelled(invoice_no):
        return CANCELLED
    if is_non_product(stock_code):
        return NON_PRODUCT_CODE
    if quantity <= 0:
        return NON_POSITIVE_QUANTITY
    if unit_price <= 0:
        return NON_POSITIVE_PRICE
    return KEPT


def frame_reasons(frame: pd.DataFrame, *, customer: bool = True) -> np.ndarray:
    """Vectorized `line_reason` over a line frame (columns InvoiceNo, StockCode, Quantity,
    UnitPrice and, with `customer`, CustomerID). Returns an object array of reasons ("" = kept)."""
    inv = frame["InvoiceNo"].astype(str).str.strip().str.upper()
    code = frame["StockCode"].astype(str).str.strip()
    qty = pd.to_numeric(frame["Quantity"])
    price = pd.to_numeric(frame["UnitPrice"])
    out = np.full(len(frame), KEPT, dtype=object)
    masks = [
        (CANCELLED, inv.str.startswith("C").to_numpy()),
        (NON_PRODUCT_CODE, code.map(lambda c: NON_PRODUCT.match(c) is not None).to_numpy(dtype=bool)),
        (NON_POSITIVE_QUANTITY, (qty <= 0).to_numpy()),
        (NON_POSITIVE_PRICE, (price <= 0).to_numpy()),
    ]
    if customer:
        masks.append((MISSING_CUSTOMER, frame["CustomerID"].isna().to_numpy()))
    open_ = np.ones(len(frame), dtype=bool)
    for reason, mask in masks:
        hit = open_ & mask
        out[hit] = reason
        open_ &= ~hit
    return out


@dataclass(frozen=True)
class CleaningReport:
    lines: int
    kept: int
    excluded: dict[str, int]

    def as_dict(self) -> dict[str, Any]:
        n = self.lines
        return {
            "lines": n,
            "kept": self.kept,
            "kept_ratio": (self.kept / n) if n else None,
            "excluded": {
                r: {"count": c, "ratio": (c / n) if n else None} for r, c in sorted(self.excluded.items())
            },
            "reasons_are_exclusive": True,
        }


def report(reasons: np.ndarray, reason_names: tuple[str, ...] = REASONS) -> CleaningReport:
    counts = {r: int((reasons == r).sum()) for r in reason_names}
    return CleaningReport(len(reasons), int((reasons == KEPT).sum()), counts)


def upstream_report(split_manifest: Mapping[str, Any]) -> dict[str, Any]:
    """The D02 split's own exclusions (applied before the split, so the split files are already
    clean). D02's masks overlap (a line may match several reasons) and the raw line total is not
    recorded, so each share of the raw lines is given as exact bounds:
    count / (kept + sum of counts) <= share <= count / (kept + count)."""
    kept = int(split_manifest.get("row_count") or 0)
    counts = {
        str(e["reason"]): int(e["count"])
        for e in split_manifest.get("exclusions", [])
        if isinstance(e, Mapping) and "reason" in e and "count" in e
    }
    total = sum(counts.values())
    return {
        "rows_kept": kept,
        "overlapping_reasons": True,
        "exclusions": {
            r: {
                "count": c,
                "share_of_raw_lines_bounds": [c / (kept + total), c / (kept + c)] if kept + c else None,
            }
            for r, c in sorted(counts.items())
        },
    }


def spec() -> dict[str, Any]:
    return {
        "version": POLICY_VERSION,
        "reasons_in_order": list(REASONS),
        "request_reasons": [*LINE_REASONS, OUTSIDE_CATALOG],
        "non_product_pattern": NON_PRODUCT.pattern,
        "non_product_flags": "IGNORECASE, stripped",
        "cancelled_rule": "invoice_no stripped, upper-cased, starts with C",
        "description_column": "never used",
    }
