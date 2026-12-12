"""Train catalog, popularity, customer subset, dev subjects and histories (U04).

Inputs are the line views of the `features` stage (`.factory/work/recommendation_demo/features/
{train,dev}.parquet`: row_id, CustomerID, InvoiceNo, Quantity, InvoiceDate, UnitPrice, Country,
StockCode). `Description` (free text) is not part of them and is never read.

- catalog: the distinct stock codes of the *cleaned* train lines, sorted (the full train
  assortment, also under the lite customer subset); its digest is the canonical-JSON digest of
  the sorted code list;
- popularity: per catalog item, the number of distinct train invoices (baskets) containing it;
- customer subset (lite): customers with cleaned train lines, ordered by SHA-256 of
  `"<seed>:<CustomerID>"`, the first `max_customers` (selected from train only);
- dev subjects: each dev customer's first dev basket, the invoice with the smallest
  `(InvoiceDate, InvoiceNo)`; its relevant items are the distinct stock codes of that invoice,
  *including* items outside the train catalog (future-only items stay in the truth as misses);
  `as_of` is that invoice's time;
- histories (vectorized, for dev predictions): the customer's own lines strictly before `as_of`
  from train and dev, ordered by `(InvoiceDate, InvoiceNo)` in file order, the most recent
  `RECO_MAX_HISTORY_LINES` *before* cleaning (rule R1), then the cleaning policy and the catalog;
  the same aggregation as the Predictor applies to a request (checked in the tests).
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from mlops_factory.canonical import digest_json
from mlops_factory.cases.recommendation_demo import cleaning
from mlops_factory.interfaces.cases import RECO_MAX_HISTORY_LINES, canonical_time

LINE_COLUMNS: tuple[str, ...] = (
    "row_id",
    "InvoiceNo",
    "StockCode",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
)
TEXT_COLUMNS: tuple[str, ...] = ("Description",)  # free text: never an input, never logged


class DataError(ValueError):
    pass


def load_lines(work: Path, split: str) -> pd.DataFrame:
    """A features view with exactly the line columns (free text refused)."""
    frame = pd.read_parquet(work / "features" / f"{split}.parquet")
    return check_lines(frame, split)


def check_lines(frame: pd.DataFrame, what: str = "lines") -> pd.DataFrame:
    leaked = sorted(set(frame.columns) & set(TEXT_COLUMNS))
    if leaked:
        raise DataError(f"{what}: free-text columns {leaked} must not reach the model")
    missing = [c for c in LINE_COLUMNS if c not in frame.columns]
    if missing:
        raise DataError(f"{what}: missing columns {missing}")
    out = frame.loc[:, list(LINE_COLUMNS)].copy()
    out["InvoiceDate"] = pd.to_datetime(out["InvoiceDate"], utc=True)
    out["InvoiceNo"] = out["InvoiceNo"].astype(str)
    out["StockCode"] = out["StockCode"].astype(str)
    return out.reset_index(drop=True)


@dataclass(frozen=True)
class Catalog:
    codes: np.ndarray  # sorted unicode array
    popularity: np.ndarray  # int64 distinct train invoices per item
    n_baskets: int

    def __post_init__(self) -> None:
        if len(self.codes) == 0:
            raise DataError("the train catalog is empty")
        if len(self.codes) != len(self.popularity):
            raise DataError("catalog and popularity are not aligned")

    @property
    def size(self) -> int:
        return len(self.codes)

    def digest(self) -> str:
        return catalog_digest([str(c) for c in self.codes])

    def index(self) -> dict[str, int]:
        return {str(c): i for i, c in enumerate(self.codes)}


def catalog_digest(codes: Sequence[str]) -> str:
    return digest_json(sorted(codes))


def clean(frame: pd.DataFrame) -> tuple[pd.DataFrame, cleaning.CleaningReport]:
    reasons = cleaning.frame_reasons(frame, customer=True)
    return frame.loc[reasons == cleaning.KEPT].reset_index(drop=True), cleaning.report(reasons)


def build_catalog(kept: pd.DataFrame) -> Catalog:
    per_item = kept.groupby("StockCode")["InvoiceNo"].nunique()
    codes = np.array(sorted(per_item.index.astype(str)), dtype=str)
    popularity = per_item.reindex(codes).to_numpy(dtype=np.int64)
    return Catalog(codes, popularity, int(kept["InvoiceNo"].nunique()))


def subset_rank(customer: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{customer}".encode()).hexdigest()


def customer_subset(customers: Iterable[str], *, seed: int, max_customers: int) -> list[str]:
    """The lite customer subset: the `max_customers` smallest SHA-256(seed:id), sorted by id."""
    unique = sorted({str(c) for c in customers})
    chosen = sorted(unique, key=lambda c: (subset_rank(c, seed), c))[: max(0, int(max_customers))]
    return sorted(chosen)


def weights(invoice_counts: np.ndarray) -> np.ndarray:
    """Repeat-purchase weight of an item in one history: log1p(distinct invoices with it)."""
    return np.log1p(np.asarray(invoice_counts, dtype=np.float64))


def interaction_matrix(kept: pd.DataFrame, catalog: Catalog, customers: Sequence[str]) -> sparse.csr_matrix:
    """customers x catalog items, weight log1p(distinct invoices); only observed purchases are
    entries (an item a customer did not buy is not a negative, it is absent)."""
    rows = {c: i for i, c in enumerate(customers)}
    view = kept[kept["CustomerID"].astype(str).isin(rows)]
    pairs = view.groupby([view["CustomerID"].astype(str), "StockCode"])["InvoiceNo"].nunique()
    index = catalog.index()
    r = np.array([rows[c] for c, _ in pairs.index], dtype=np.int64)
    c = np.array([index[s] for _, s in pairs.index], dtype=np.int64)
    w = weights(pairs.to_numpy())
    m = sparse.csr_matrix((w, (r, c)), shape=(len(customers), catalog.size), dtype=np.float64)
    m.sort_indices()
    return m


# ----------------------------------------------------------------------------- dev subjects


@dataclass(frozen=True)
class Subjects:
    frame: pd.DataFrame  # subject_id, customer, invoice_no, as_of, known (sorted by subject_id)
    relevant: list[list[str]]  # distinct stock codes of the subject basket (sorted), aligned

    @property
    def ids(self) -> list[str]:
        return [str(s) for s in self.frame["subject_id"]]


def subject_id(customer: str, invoice_no: str) -> str:
    return f"{customer}:{invoice_no}"


def dev_subjects(dev: pd.DataFrame, known_customers: Iterable[str]) -> Subjects:
    """Each dev customer's first dev basket (smallest (InvoiceDate, InvoiceNo))."""
    lines = dev[dev["CustomerID"].notna()].copy()
    lines["CustomerID"] = lines["CustomerID"].astype(str)
    firsts = (
        lines.sort_values(["CustomerID", "InvoiceDate", "InvoiceNo"], kind="stable")
        .drop_duplicates("CustomerID", keep="first")
        .loc[:, ["CustomerID", "InvoiceNo", "InvoiceDate"]]
    )
    known = {str(c) for c in known_customers}
    basket = lines.merge(firsts[["CustomerID", "InvoiceNo"]], on=["CustomerID", "InvoiceNo"], how="inner")
    relevant = basket.groupby(["CustomerID", "InvoiceNo"])["StockCode"].agg(
        lambda s: sorted(set(map(str, s)))
    )
    frame = pd.DataFrame(
        {
            "subject_id": [
                subject_id(c, i) for c, i in zip(firsts["CustomerID"], firsts["InvoiceNo"], strict=True)
            ],
            "customer": firsts["CustomerID"].to_numpy(),
            "invoice_no": firsts["InvoiceNo"].to_numpy(),
            "as_of": firsts["InvoiceDate"].to_numpy(),
            "known": [c in known for c in firsts["CustomerID"]],
        }
    )
    frame["as_of"] = pd.to_datetime(frame["as_of"], utc=True)
    frame = frame.sort_values("subject_id", kind="stable").reset_index(drop=True)
    rel = [list(relevant.loc[(c, i)]) for c, i in zip(frame["customer"], frame["invoice_no"], strict=True)]
    return Subjects(frame, rel)


def _history_lines(
    train: pd.DataFrame, dev: pd.DataFrame, subjects: pd.DataFrame, *, limit: int | None
) -> pd.DataFrame:
    """Every subject's own lines with InvoiceDate < as_of, ordered (InvoiceDate, InvoiceNo) in file
    order, the most recent `limit` per subject. Uncleaned."""
    both = pd.concat([train, dev], ignore_index=True)
    both["_pos"] = np.arange(len(both))
    both = both[both["CustomerID"].notna()].copy()
    both["CustomerID"] = both["CustomerID"].astype(str)
    sub = subjects.loc[:, ["subject_id", "customer", "as_of", "invoice_no"]].rename(
        columns={"customer": "CustomerID", "invoice_no": "_subject_invoice"}
    )
    joined = both.merge(sub, on="CustomerID", how="inner")
    joined = joined[joined["InvoiceDate"] < joined["as_of"]]
    joined = joined.sort_values(["subject_id", "InvoiceDate", "InvoiceNo", "_pos"], kind="stable")
    if limit is not None:
        from_end = joined.groupby("subject_id").cumcount(ascending=False)
        joined = joined[from_end < limit]
    return joined.reset_index(drop=True)


@dataclass(frozen=True)
class Histories:
    usable: dict[str, tuple[np.ndarray, np.ndarray]]  # subject -> (catalog idx ascending, weights)
    lines: int  # history lines over all subjects (after the R1 limit, before cleaning)
    excluded: dict[str, int]  # request reasons incl. outside_catalog
    truncated_subjects: int  # subjects whose history hit RECO_MAX_HISTORY_LINES
    subject_basket_in_history: int  # must be 0 (a subject's own basket is never history)


def subject_histories(
    train: pd.DataFrame,
    dev: pd.DataFrame,
    subjects: Subjects,
    catalog: Catalog,
    *,
    limit: int = RECO_MAX_HISTORY_LINES,
) -> Histories:
    full = _history_lines(train, dev, subjects.frame, limit=None)
    hist = _history_lines(train, dev, subjects.frame, limit=limit)
    truncated = int((full.groupby("subject_id").size() > limit).sum()) if len(full) else 0
    leaked = int((hist["InvoiceNo"] == hist["_subject_invoice"]).sum())
    reasons = cleaning.frame_reasons(hist, customer=False)
    index = catalog.index()
    idx = hist["StockCode"].map(index)
    in_catalog = idx.notna().to_numpy()
    kept = reasons == cleaning.KEPT
    excluded = {r: int((reasons == r).sum()) for r in cleaning.LINE_REASONS}
    excluded[cleaning.OUTSIDE_CATALOG] = int((kept & ~in_catalog).sum())
    use = hist.loc[kept & in_catalog, ["subject_id", "InvoiceNo"]].copy()
    use["idx"] = idx[kept & in_catalog].astype(np.int64).to_numpy()
    counts = use.groupby(["subject_id", "idx"])["InvoiceNo"].nunique()
    usable: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for sid, grp in counts.groupby(level=0):
        items = grp.index.get_level_values(1).to_numpy(dtype=np.int64)
        order = np.argsort(items, kind="stable")
        usable[str(sid)] = (items[order], weights(grp.to_numpy()[order]))
    return Histories(usable, len(hist), excluded, truncated, leaked)


def basket_overlap(train: pd.DataFrame, dev: pd.DataFrame) -> int:
    """Invoices present in both train and dev (must be 0: a basket is never split)."""
    return len(set(train["InvoiceNo"].astype(str)) & set(dev["InvoiceNo"].astype(str)))


def out_of_catalog(relevant: Sequence[Sequence[str]], catalog: Catalog) -> dict[str, int | float | None]:
    codes = set(map(str, catalog.codes))
    total = sum(len(r) for r in relevant)
    outside = sum(1 for r in relevant for item in r if item not in codes)
    subjects = sum(1 for r in relevant if any(item not in codes for item in r))
    return {
        "relevant_items": total,
        "outside_catalog_items": outside,
        "outside_catalog_rate": (outside / total) if total else None,
        "subjects_with_outside_items": subjects,
    }


def as_of_text(ts: pd.Timestamp) -> str:
    return canonical_time(ts)
