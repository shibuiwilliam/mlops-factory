"""Per-case loading, validation and fixed splits (D02).

Each builder returns a `CaseSplit`: the canonical table (with a row id), the
split assignment, exclusions with reasons, and case facts for the data card.
Rules come from the case's data contract (contracts/cases/<case>/data.yaml).
"""

from __future__ import annotations

import gzip
import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.contracts.contracts import DataContract, SplitSpec
from mlops_factory.data import split as sp
from mlops_factory.data import validate as va
from mlops_factory.paths import FactoryPaths


@dataclass
class CaseSplit:
    case: str
    table: pd.DataFrame  # one row per item, `row_id` column, label column present
    split: pd.Series  # aligned to table.index: train/dev/acceptance (or <NA> when excluded)
    exclusions: dict[str, int] = field(default_factory=dict)
    facts: dict[str, Any] = field(default_factory=dict)
    arrays: dict[str, np.ndarray] = field(default_factory=dict)  # vision images
    extra: dict[str, pd.DataFrame] = field(default_factory=dict)  # e.g. fraud label events


def _fractions(spec: SplitSpec) -> dict[str, float]:
    assert spec.fractions is not None
    return {k: float(v) for k, v in spec.fractions.items()}


def _cutoffs(spec: SplitSpec) -> list[tuple[str, pd.Timestamp]]:
    assert spec.cutoffs is not None
    c = spec.cutoffs
    return [
        ("train", pd.Timestamp(c["train_end"])),
        ("dev", pd.Timestamp(c["dev_end"])),
        ("acceptance", pd.Timestamp(c["acceptance_end"])),
    ]


# --------------------------------------------------------------------------- anomaly


def anomaly(paths: FactoryPaths, contract: DataContract, **_: Any) -> CaseSplit:
    df = pd.read_csv(paths.raw / "ai4i2020/extracted/ai4i2020.csv")
    va.validate_schema(df, contract)
    df.insert(0, "row_id", df["UDI"].astype(str))
    modes = df[["TWF", "HDF", "PWF", "OSF", "RNF"]].sum(axis=1)
    spec = contract.split
    assert isinstance(spec, SplitSpec) and spec.seed is not None
    split = sp.stratified(df["row_id"], df["Machine failure"], _fractions(spec), spec.seed)
    train_pos = int(((split == "train") & (df["Machine failure"] == 1)).sum())
    facts = {
        "rows": len(df),
        "failures": int(df["Machine failure"].sum()),
        "mode_without_failure": int(((modes > 0) & (df["Machine failure"] == 0)).sum()),
        "failure_without_mode": int(((modes == 0) & (df["Machine failure"] == 1)).sum()),
        "train_positives_not_used_for_fit": train_pos,
        "types": {k: int(v) for k, v in df["Type"].value_counts().items()},
    }
    return CaseSplit("anomaly_demo", df, split, {"train_positive_not_fitted": train_pos}, facts)


# --------------------------------------------------------------------------- fraud


def fraud(paths: FactoryPaths, contract: DataContract, profile: str = "lite", **_: Any) -> CaseSplit:
    base = paths.raw / f"fraud-transactions-v1-{profile}"
    tx = pd.read_csv(base / "transactions.csv", parse_dates=["tx_time", "label_available_at"])
    labels = pd.read_csv(base / "label_events.csv", parse_dates=["observed_at"])
    va.validate_schema(tx, contract)
    tx.insert(0, "row_id", tx["transaction_id"])
    spec = contract.split
    assert isinstance(spec, SplitSpec)
    split = sp.time_ordered_by_unit(tx["tx_time"], _fractions(spec), "D")
    # a train-period label that arrives after the train cutoff is not usable for train features
    train_end = tx.loc[split == "train", "tx_time"].max()
    late = int(
        (
            (split == "train") & (tx["label_available_at"].isna() | (tx["label_available_at"] > train_end))
        ).sum()
    )
    facts = {
        "profile": profile,
        "rows": len(tx),
        "fraud_rate": round(float(tx["is_fraud"].mean()), 5),
        "days_per_split": {s: int(tx.loc[split == s, "tx_time"].dt.floor("D").nunique()) for s in sp.SPLITS},
        "train_labels_unavailable_at_train_end": late,
        "never_arriving_labels": int(tx["label_never_arrives"].sum()),
        "label_corrections": int((labels["version"] > 1).sum()),
    }
    out = CaseSplit("fraud_demo", tx, split, {}, facts)
    out.extra["label_events"] = labels
    return out


# --------------------------------------------------------------------------- forecast


def forecast(paths: FactoryPaths, contract: DataContract, **_: Any) -> CaseSplit:
    raw = pd.read_csv(paths.raw / "bike-sharing/extracted/hour.csv")
    va.validate_schema(raw, contract)
    raw["ts"] = pd.to_datetime(raw["dteday"]) + pd.to_timedelta(raw["hr"], unit="h")
    raw["ts"] = raw["ts"].dt.tz_localize("UTC")  # nominal local clock labelled UTC (contract assumption)
    if raw["ts"].duplicated().any():
        raise va.SchemaError("duplicate hourly timestamps")
    grid = pd.date_range(raw["ts"].min(), raw["ts"].max(), freq="h", tz="UTC")
    df = pd.DataFrame({"ts": grid}).merge(raw, on="ts", how="left")
    missing = df["cnt"].isna()
    df["row_id"] = df["ts"].dt.strftime("%Y-%m-%dT%H")
    df["target_missing"] = missing
    spec = contract.split
    assert isinstance(spec, SplitSpec)
    cut = _cutoffs(spec)
    split = sp.by_cutoffs(df["ts"], cut)
    purge = sp.purge_mask(df["ts"], split, cut, pd.Timedelta(hours=1)) & split.notna()
    split = split.mask(purge)
    facts = {
        "rows_in_file": len(raw),
        "grid_hours": len(df),
        "missing_hours": int(missing.sum()),
        "purged_at_boundaries": int(purge.sum()),
        "missing_target_per_split": {s: int((missing & (split == s)).sum()) for s in sp.SPLITS},
        "timezone": "unprovided; nominal local clock labelled UTC",
    }
    return CaseSplit(
        "forecast_demo",
        df,
        split,
        {"missing_target_hours": int(missing.sum()), "purged_horizon_crossing": int(purge.sum())},
        facts,
    )


# --------------------------------------------------------------------------- recommendation

NON_PRODUCT = re.compile(r"^(POST|DOT|M|C2|D|S|B|PADS|BANK CHARGES|AMAZONFEE|CRUK|GIFT_.*|TEST.*)$", re.I)


def load_retail(paths: FactoryPaths) -> pd.DataFrame:
    """The xlsx is slow to parse: cache a derived Parquet keyed by the xlsx digest."""
    from mlops_factory.canonical import digest_file

    xlsx = paths.raw / "online-retail/extracted/Online Retail.xlsx"
    cache_dir = paths.data / "derived" / "online-retail"
    cache = cache_dir / f"rows-{digest_file(xlsx)[7:23]}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    df = pd.read_excel(
        xlsx,
        dtype={"InvoiceNo": str, "StockCode": str, "Description": str, "Country": str},
        engine="openpyxl",
    )
    df.insert(0, "row_id", (np.arange(len(df)) + 2).astype(str))  # spreadsheet row number
    df["CustomerID"] = df["CustomerID"].map(lambda v: None if pd.isna(v) else str(int(v)))
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".partial")
    df.to_parquet(tmp, index=False)
    tmp.replace(cache)
    return df


def recommendation(
    paths: FactoryPaths, contract: DataContract, frame: pd.DataFrame | None = None, **_: Any
) -> CaseSplit:
    df = load_retail(paths) if frame is None else frame.copy()
    va.validate_schema(df, contract, skip=("row_id",))
    excl: dict[str, int] = {}
    cancelled = df["InvoiceNo"].astype(str).str.upper().str.startswith("C")
    bad_qty = (~cancelled) & (df["Quantity"] <= 0)
    bad_price = df["UnitPrice"] <= 0
    non_product = df["StockCode"].astype(str).str.strip().str.match(NON_PRODUCT)
    no_customer = df["CustomerID"].isna()
    keep = ~(cancelled | bad_qty | bad_price | non_product | no_customer)
    excl = {
        "cancelled_invoice_lines": int(cancelled.sum()),
        "non_positive_quantity": int(bad_qty.sum()),
        "non_positive_price": int(bad_price.sum()),
        "non_product_codes": int(non_product.sum()),
        "missing_customer_id": int(no_customer.sum()),
    }
    df = df[keep].copy()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"]).dt.tz_localize(
        "UTC"
    )  # nominal, contract assumption
    inv_time = df.groupby("InvoiceNo")["InvoiceDate"].transform("min")  # whole invoice goes to one period
    spec = contract.split
    assert isinstance(spec, SplitSpec)
    split = sp.by_cutoffs(inv_time, _cutoffs(spec))
    va.check_group_crossing(df["InvoiceNo"], split, "invoice")
    train_customers = set(df.loc[split == "train", "CustomerID"])
    facts: dict[str, Any] = {
        "rows_kept": len(df),
        "invoices": int(df["InvoiceNo"].nunique()),
        "customers": int(df["CustomerID"].nunique()),
        "train_catalog_items": int(df.loc[split == "train", "StockCode"].nunique()),
    }
    for s in ("dev", "acceptance"):
        cust = set(df.loc[split == s, "CustomerID"])
        facts[f"{s}_customers"] = len(cust)
        facts[f"{s}_cold_start_customers"] = len(cust - train_customers)
        future_only = set(df.loc[split == s, "StockCode"]) - set(df.loc[split == "train", "StockCode"])
        facts[f"{s}_future_only_items"] = len(future_only)
    return CaseSplit(
        "recommendation_demo", df.reset_index(drop=True), split.reset_index(drop=True), excl, facts
    )


# --------------------------------------------------------------------------- vision


def _idx(path: Path) -> np.ndarray:
    with gzip.open(path) as fh:
        data = fh.read()
    magic = int.from_bytes(data[:4], "big")
    if magic == 2051:
        n, r, c = (int.from_bytes(data[i : i + 4], "big") for i in (4, 8, 12))
        return np.frombuffer(data, dtype=np.uint8, offset=16).reshape(n, r, c)
    if magic == 2049:
        n = int.from_bytes(data[4:8], "big")
        return np.frombuffer(data, dtype=np.uint8, offset=8)[:n]
    raise va.SchemaError(f"{path.name}: not an IDX file (magic {magic})")


def vision(paths: FactoryPaths, contract: DataContract, **_: Any) -> CaseSplit:
    base = paths.raw / "fashion-mnist"
    xtr, ytr = _idx(base / "train-images-idx3-ubyte.gz"), _idx(base / "train-labels-idx1-ubyte.gz")
    xte, yte = _idx(base / "t10k-images-idx3-ubyte.gz"), _idx(base / "t10k-labels-idx1-ubyte.gz")
    if xtr.shape[1:] != (28, 28) or len(xtr) != len(ytr) or len(xte) != len(yte):
        raise va.SchemaError("unexpected Fashion-MNIST shapes")
    table = pd.DataFrame(
        {
            "row_id": [f"train-{i}" for i in range(len(ytr))] + [f"test-{i}" for i in range(len(yte))],
            "label": np.concatenate([ytr, yte]).astype(int),
            "official": ["train"] * len(ytr) + ["test"] * len(yte),
        }
    )
    images = np.concatenate([xtr, xte])
    spec = contract.split
    assert isinstance(spec, SplitSpec) and spec.seed is not None
    split = pd.Series(pd.NA, index=table.index, dtype="string")
    tr = table["official"] == "train"
    split[tr] = sp.stratified(
        table.loc[tr, "row_id"], table.loc[tr, "label"], {"train": 0.9, "dev": 0.1}, spec.seed
    )
    split[~tr] = "acceptance"
    digests = pd.Series([hashlib.sha256(img.tobytes()).hexdigest() for img in images], index=table.index)
    dup = digests.duplicated(keep=False)
    cross = digests[dup].groupby(digests[dup]).apply(lambda g: split[g.index].nunique() > 1)
    facts = {
        "official_train": int(tr.sum()),
        "official_test": int((~tr).sum()),
        "exact_duplicate_images": int(dup.sum()),
        "duplicate_groups_across_splits": int(cross.sum()),
        "per_class_train": {
            int(k): int(v) for k, v in table.loc[split == "train", "label"].value_counts().items()
        },
    }
    out = CaseSplit(
        "vision_demo", table, split, {"cross_split_exact_duplicates_kept": int(cross.sum())}, facts
    )
    out.arrays["images"] = images
    return out


# --------------------------------------------------------------------------- nlp


def normalize_text(text: str) -> str:
    """Near-duplicate key: lower case, digits masked, punctuation/whitespace collapsed."""
    t = text.lower()
    t = re.sub(r"\d", "0", t)
    t = re.sub(r"[^\w]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def nlp(paths: FactoryPaths, contract: DataContract, **_: Any) -> CaseSplit:
    lines = (
        (paths.raw / "sms-spam/extracted/SMSSpamCollection")
        .read_text(encoding="utf-8", errors="replace")
        .splitlines()
    )
    rows = [ln.split("\t", 1) for ln in lines if ln]
    bad = [r for r in rows if len(r) != 2 or r[0] not in ("ham", "spam")]
    if bad:
        raise va.SchemaError(f"{len(bad)} malformed SMS rows")
    df = pd.DataFrame(rows, columns=["label", "text"])
    df.insert(0, "message_id", np.arange(1, len(df) + 1))
    df["row_id"] = df["message_id"].astype(str)
    df["dup_group"] = df["text"].map(lambda t: hashlib.sha256(normalize_text(t).encode()).hexdigest()[:16])
    va.validate_schema(df, contract)
    spec = contract.split
    assert isinstance(spec, SplitSpec) and spec.seed is not None
    split = sp.grouped(df["row_id"], df["dup_group"], df["label"], _fractions(spec), spec.seed)
    va.check_group_crossing(df["dup_group"], split, "near-duplicate text")
    mixed = df.groupby("dup_group")["label"].nunique()
    sizes = df.groupby("dup_group").size()
    facts = {
        "rows": len(df),
        "spam": int((df["label"] == "spam").sum()),
        "groups": len(sizes),
        "rows_in_duplicate_groups": int(sizes[sizes > 1].sum()),
        "groups_with_mixed_labels": int((mixed > 1).sum()),
        "length_quantiles": {str(q): float(df["text"].str.len().quantile(q)) for q in (0.5, 0.9, 0.99)},
    }
    return CaseSplit("nlp_demo", df, split, {"mixed_label_groups": int((mixed > 1).sum())}, facts)


BUILDERS: dict[str, Callable[..., CaseSplit]] = {
    "anomaly_demo": anomaly,
    "fraud_demo": fraud,
    "forecast_demo": forecast,
    "recommendation_demo": recommendation,
    "vision_demo": vision,
    "nlp_demo": nlp,
}
