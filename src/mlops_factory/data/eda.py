"""Exploratory data analysis on train/dev only (D03).

Outputs `.factory/reports/eda/<case>/{profile.json, report.html, *.png}` and an
"EDA" section in `docs/user/cards/data/<case>.md`. Reports contain aggregates only:
no SMS text, no per-customer baskets, no product descriptions, no images other
than class-mean thumbnails. Acceptance data is refused.
"""

from __future__ import annotations

import html
import json
import re
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.contracts.contracts import DataContract
from mlops_factory.contracts.registry import load_document
from mlops_factory.layout import DATA_CARDS_DIR
from mlops_factory.paths import FactoryPaths

ALLOWED_SPLITS = ("train", "dev")
PHONE_LIKE = re.compile(r"(?:\+?\d[\d\s\-]{8,}\d)")
CARD_BEGIN, CARD_END = "<!-- EDA:BEGIN -->", "<!-- EDA:END -->"


class EDAError(ValueError):
    pass


def _num_stats(s: pd.Series) -> dict[str, Any]:
    x = pd.to_numeric(s, errors="coerce").dropna()
    if x.empty:
        return {"count": 0}
    q1, q3 = float(x.quantile(0.25)), float(x.quantile(0.75))
    iqr = q3 - q1
    out = int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum())
    return {
        "count": len(x),
        "mean": round(float(x.mean()), 6),
        "std": round(float(x.std(ddof=0)), 6),
        "min": float(x.min()),
        "q1": q1,
        "median": float(x.median()),
        "q3": q3,
        "max": float(x.max()),
        "iqr_outliers": out,
    }


def profile_frame(
    df: pd.DataFrame,
    contract: DataContract,
    *,
    text_columns: Sequence[str] = (),
    hidden_columns: Sequence[str] = (),
) -> dict[str, Any]:
    """Generic column profile. Text and hidden columns are summarised by length/counts only."""
    cols: dict[str, Any] = {}
    declared = {c.name: c for c in contract.columns}
    for name in df.columns:
        s = df[name]
        info: dict[str, Any] = {"dtype": str(s.dtype), "missing": int(s.isna().sum())}
        spec = declared.get(name)
        if name in text_columns:
            lengths = s.fillna("").astype(str).str.len()
            info["length"] = _num_stats(lengths)
            info["empty"] = int((lengths == 0).sum())
        elif name in hidden_columns:
            info["distinct"] = int(s.nunique())
        elif pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            info["stats"] = _num_stats(s)
        elif pd.api.types.is_datetime64_any_dtype(s):
            info["range"] = [str(s.min()), str(s.max())]
        else:
            vc = s.astype("string").value_counts(dropna=True)
            info["distinct"] = len(vc)
            if len(vc) <= 20:
                info["values"] = {str(k): int(v) for k, v in vc.items()}
        if spec is not None:
            info["role"] = spec.role
        cols[name] = info
    visible = [c for c in df.columns if c not in text_columns and c not in hidden_columns]
    return {
        "rows": len(df),
        "duplicate_rows": int(df[visible].duplicated().sum()) if visible else 0,
        "columns": cols,
    }


def _class_ratio(s: pd.Series) -> dict[str, float]:
    vc = s.value_counts(normalize=True)
    return {str(k): round(float(v), 6) for k, v in vc.items()}


# ------------------------------------------------------------------ case specifics


def _anomaly(frames: Mapping[str, pd.DataFrame], contract: DataContract) -> dict[str, Any]:
    out: dict[str, Any] = {}
    allowed = {"L", "M", "H"}
    for split, df in frames.items():
        out[split] = {
            "profile": profile_frame(df, contract),
            "class_ratio": _class_ratio(df["Machine failure"]),
            "unknown_type_values": int((~df["Type"].isin(allowed)).sum()),
        }
    return out


def _fraud(frames: Mapping[str, pd.DataFrame], contract: DataContract) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split, df in frames.items():
        per_day = df.groupby(pd.to_datetime(df["tx_time"]).dt.floor("D")).size()
        delay = (
            pd.to_datetime(df["label_available_at"]) - pd.to_datetime(df["tx_time"])
        ).dt.total_seconds() / 86400
        out[split] = {
            "profile": profile_frame(
                df.drop(columns=["fraud_scenario"]),
                contract,
                hidden_columns=("customer_id", "terminal_id", "transaction_id", "row_id"),
            ),
            "fraud_rate": round(float(df["is_fraud"].mean()), 6),
            "transactions_per_day": _num_stats(per_day),
            "label_delay_days": _num_stats(delay),
            "labels_never_arrive": int(df["label_never_arrives"].sum()),
            "customers": int(df["customer_id"].nunique()),
            "terminals": int(df["terminal_id"].nunique()),
        }
    return out


def _forecast(frames: Mapping[str, pd.DataFrame], contract: DataContract) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split, df in frames.items():
        ts = pd.to_datetime(df["ts"])
        gaps = ts.sort_values().diff().dropna()
        observed = df[~df["target_missing"].astype(bool)] if "target_missing" in df else df
        out[split] = {
            "profile": profile_frame(df.drop(columns=["ts"]), contract),
            "time_range": [str(ts.min()), str(ts.max())],
            "missing_target_hours": int(df["target_missing"].sum())
            if "target_missing" in df
            else int((gaps > pd.Timedelta(hours=1)).sum()),
            "irregular_gaps": int((gaps != pd.Timedelta(hours=1)).sum()),
            "hourly_mean_cnt": {
                int(h): round(float(v), 2) for h, v in observed.groupby("hr")["cnt"].mean().items()
            },
        }
    return out


def _recommendation(frames: Mapping[str, pd.DataFrame], contract: DataContract) -> dict[str, Any]:
    out: dict[str, Any] = {}
    train_customers = set(frames["train"]["CustomerID"]) if "train" in frames else set()
    train_items = set(frames["train"]["StockCode"]) if "train" in frames else set()
    for split, df in frames.items():
        basket = df.groupby("InvoiceNo")["StockCode"].nunique()
        per_cust = df.groupby("CustomerID")["InvoiceNo"].nunique()
        cust = set(df["CustomerID"])
        out[split] = {
            "profile": profile_frame(
                df,
                contract,
                text_columns=("Description",),
                hidden_columns=("CustomerID", "InvoiceNo", "StockCode", "row_id"),
            ),
            "invoices": int(df["InvoiceNo"].nunique()),
            "customers": len(cust),
            "items": int(df["StockCode"].nunique()),
            "basket_size": _num_stats(basket),
            "invoices_per_customer": _num_stats(per_cust),
            "cold_start_customers": len(cust - train_customers) if split != "train" else 0,
            "future_only_items": len(set(df["StockCode"]) - train_items) if split != "train" else 0,
        }
    return out


def _vision(arrays: Mapping[str, dict[str, np.ndarray]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split, a in arrays.items():
        imgs, labels = a["images"], a["labels"]
        import hashlib

        digests = pd.Series([hashlib.sha256(i.tobytes()).hexdigest() for i in imgs])
        out[split] = {
            "images": len(imgs),
            "shape": list(imgs.shape[1:]),
            "dtype": str(imgs.dtype),
            "per_class": {
                int(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True), strict=True)
            },
            "pixel_mean": round(float(imgs.mean()), 4),
            "pixel_std": round(float(imgs.std()), 4),
            "blank_images": int((imgs.reshape(len(imgs), -1).max(axis=1) == 0).sum()),
            "exact_duplicates": int(digests.duplicated().sum()),
        }
    return out


def _nlp(frames: Mapping[str, pd.DataFrame], contract: DataContract) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split, df in frames.items():
        lengths = df["text"].fillna("").str.len()
        sizes = df.groupby("dup_group").size()
        out[split] = {
            "profile": profile_frame(
                df, contract, text_columns=("text",), hidden_columns=("dup_group", "row_id")
            ),
            "class_ratio": _class_ratio(df["label"]),
            "length_by_label": {str(k): _num_stats(v) for k, v in lengths.groupby(df["label"])},
            "empty_texts": int((lengths == 0).sum()),
            "long_texts_ge_1000": int((lengths >= 1000).sum()),
            "phone_like_texts": int(df["text"].fillna("").str.contains(PHONE_LIKE).sum()),
            "non_ascii_texts": int(df["text"].fillna("").map(lambda t: any(ord(c) > 127 for c in t)).sum()),
            "duplicate_groups": int((sizes > 1).sum()),
            "rows_in_duplicate_groups": int(sizes[sizes > 1].sum()),
        }
    return out


def check_png(data: bytes, max_pixels: int = 4096 * 4096) -> str:
    """'ok' | 'not_png' | 'too_large' | 'corrupt' without decoding untrusted pixels first."""
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "not_png"
    w, h = int.from_bytes(data[16:20], "big"), int.from_bytes(data[20:24], "big")
    if w * h > max_pixels:
        return "too_large"
    try:
        idat = b""
        pos = 8
        while pos < len(data):
            length = int.from_bytes(data[pos : pos + 4], "big")
            tag = data[pos + 4 : pos + 8]
            if pos + 12 + length > len(data):
                return "corrupt"
            if tag == b"IDAT":
                idat += data[pos + 8 : pos + 8 + length]
            pos += 12 + length
        raw = zlib.decompress(idat)
        return "ok" if len(raw) == h * (w + 1) else "corrupt"
    except zlib.error:
        return "corrupt"


# ------------------------------------------------------------------ orchestration


def _load(paths: FactoryPaths, case: str, splits: Sequence[str]) -> Any:
    base = paths.data / "splits" / case
    if case == "vision_demo":
        return {s: dict(np.load(base / f"{s}.npz", allow_pickle=False)) for s in splits}
    return {s: pd.read_parquet(base / f"{s}.parquet") for s in splits}


def run_eda(
    root: Path, case: str, *, splits: Sequence[str] = ALLOWED_SPLITS, frames: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    bad = [s for s in splits if s not in ALLOWED_SPLITS]
    if bad:
        raise EDAError(f"EDA may read only {ALLOWED_SPLITS}; refused {bad} (acceptance data stays closed)")
    paths = FactoryPaths(root).ensure()
    contract = load_document(root / "contracts/cases" / case / "data.yaml", expect=DataContract)
    assert isinstance(contract, DataContract)
    data = frames if frames is not None else _load(paths, case, splits)
    fn = {
        "anomaly_demo": _anomaly,
        "fraud_demo": _fraud,
        "forecast_demo": _forecast,
        "recommendation_demo": _recommendation,
        "nlp_demo": _nlp,
    }.get(case)
    body = _vision(data) if case == "vision_demo" else fn(data, contract)  # type: ignore[misc]  # ty: ignore[not-callable]
    report = {"schema_version": "factory.eda/v1", "case": case, "splits": list(splits), "sections": body}
    out_dir = paths.reports / "eda" / case
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "profile.json").write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
    pngs = _plots(case, data, out_dir)
    (out_dir / "report.html").write_text(_html(report, pngs))
    update_card(root, case, report)
    return report


def _plots(case: str, data: Mapping[str, Any], out_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names: list[str] = []

    def save(fig: Any, name: str) -> None:
        fig.tight_layout()
        fig.savefig(out_dir / name, dpi=80)
        plt.close(fig)
        names.append(name)

    if case == "vision_demo":
        a = data["train"] if "train" in data else next(iter(data.values()))
        fig, axes = plt.subplots(1, 10, figsize=(10, 1.4))
        for k, ax in enumerate(axes):
            sel = a["images"][a["labels"] == k]
            if len(sel):
                ax.imshow(sel.mean(axis=0), cmap="gray")  # class-mean thumbnail, not a real image
            ax.set_title(str(k), fontsize=8)
            ax.axis("off")
        save(fig, "class_means.png")
        return names
    frame = data["train"] if "train" in data else next(iter(data.values()))
    numeric = {
        "anomaly_demo": ["Air temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"],
        "fraud_demo": ["amount"],
        "forecast_demo": ["cnt", "temp", "hum"],
        "recommendation_demo": ["Quantity", "UnitPrice"],
        "nlp_demo": [],
    }[case]
    for col in numeric:
        fig, ax = plt.subplots(figsize=(4, 2.5))
        x = pd.to_numeric(frame[col], errors="coerce").dropna()
        ax.hist(x.clip(upper=x.quantile(0.99)), bins=40, color="#4c72b0")
        ax.set_title(f"{col} (train, clipped at p99)", fontsize=8)
        save(fig, f"hist_{re.sub(r'[^a-z0-9]+', '_', col.lower()).strip('_')}.png")
    if case == "nlp_demo":
        fig, ax = plt.subplots(figsize=(4, 2.5))
        for label, grp in frame.groupby("label"):
            ax.hist(grp["text"].str.len(), bins=40, alpha=0.6, label=str(label))
        ax.legend(fontsize=7)
        ax.set_title("text length by label (train)", fontsize=8)
        save(fig, "text_length.png")
    if case == "forecast_demo":
        fig, ax = plt.subplots(figsize=(4, 2.5))
        frame.groupby("hr")["cnt"].mean().plot(ax=ax)
        ax.set_title("mean cnt by hour (train)", fontsize=8)
        save(fig, "hourly_profile.png")
    return names


def _row(col: str, info: Mapping[str, Any]) -> str:
    summary = info.get("stats") or info.get("length") or info.get("values") or info.get("distinct", "")
    return (
        f"<tr><td>{html.escape(col)}</td><td>{html.escape(str(info.get('dtype')))}</td>"
        f"<td>{info.get('missing')}</td><td>{html.escape(json.dumps(summary, default=str))}</td></tr>"
    )


def _html(report: dict[str, Any], pngs: Sequence[str]) -> str:
    rows = []
    for split, sec in report["sections"].items():
        flat = {k: v for k, v in sec.items() if k != "profile"}
        rows.append(
            f"<h2>{html.escape(split)}</h2><pre>{html.escape(json.dumps(flat, indent=1, default=str))}</pre>"
        )
        prof = sec.get("profile")
        if prof:
            cells = "".join(_row(c, i) for c, i in prof["columns"].items())
            head = "<tr><th>column</th><th>dtype</th><th>missing</th><th>summary</th></tr>"
            rows.append(
                f"<p>rows={prof['rows']} duplicate_rows={prof['duplicate_rows']}</p>"
                f"<table border=1>{head}{cells}</table>"
            )
    imgs = "".join(f'<img src="{html.escape(p)}" alt="{html.escape(p)}">' for p in pngs)
    return (
        f"<!doctype html><meta charset=utf-8><title>EDA {html.escape(report['case'])}</title>"
        f"<h1>EDA: {html.escape(report['case'])} ({', '.join(report['splits'])})</h1>"
        "<p>Aggregates of train/dev only. No raw text, baskets or images.</p>" + "".join(rows) + imgs
    )


def update_card(root: Path, case: str, report: dict[str, Any]) -> None:
    card = root / DATA_CARDS_DIR / f"{case}.md"
    if not card.exists():
        return
    lines = [CARD_BEGIN, "## EDA (train/dev, aggregates)", ""]
    for split, sec in report["sections"].items():
        keys = {k: v for k, v in sec.items() if k != "profile" and not isinstance(v, dict)}
        prof = sec.get("profile") or {}
        if prof:
            keys["rows"] = prof["rows"]
            keys["duplicate_rows"] = prof["duplicate_rows"]
            keys["missing_cells"] = sum(int(c["missing"]) for c in prof["columns"].values())
        lines.append(f"- **{split}**: " + ", ".join(f"{k}={v}" for k, v in sorted(keys.items())))
    lines += ["", f"Report: `.factory/reports/eda/{case}/report.html` (local, not committed).", CARD_END]
    text = card.read_text()
    block = "\n".join(lines)
    if CARD_BEGIN in text:
        text = text[: text.index(CARD_BEGIN)] + block + text[text.index(CARD_END) + len(CARD_END) :]
    else:
        text = text.rstrip("\n") + "\n\n" + block + "\n"
    card.write_text(text)
