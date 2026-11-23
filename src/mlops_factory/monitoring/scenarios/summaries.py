"""Derived monitoring fields of each case (O03): what a drift check may look at instead of raw content.

O02 compares numeric and categorical fields. Requests of the time-series, recommendation, image and
text cases hold histories, item codes, PNG images and SMS texts, which never enter a window or report.
The functions below reduce each request (and output, and label) to a few numbers or closed-set
categories, row by row:

- anomaly: inputs: the contract columns; outputs: `anomaly_score`, `review_recommended`; label: `Machine
  failure`
- fraud: inputs: `amount`, customer tx in 7 days, terminal tx in 1 and 7 days (history counts); outputs:
  `fraud_score`, `review_recommended`; label: `is_fraud`
- forecast: inputs: target weekday/working day, latest weather, demand 1h and 24h before; season: hour of
  week; outputs: `prediction`, `fallback`; label: `cnt`
- recommendation: inputs: history lines, cold start; outputs: `fallback`, mean train-popularity percentile
  of the items; label: mean popularity percentile of the basket (new items count as least popular)
- vision: inputs: pixel mean, standard deviation, log row/column profile variance ratio; outputs: `label`;
  label: `label`
- nlp: inputs: characters, tokens, share of tokens outside the train vocabulary, script scope; outputs:
  `spam_score`, `label`; label: `is_spam`

A vocabulary or a popularity table is built from train rows and held in memory only.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.interfaces.cases import canonical_time, parse_time

# ----------------------------------------------------------------------------- anomaly


def anomaly_frame(records: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame({c: [r.get(c) for r in records] for c in columns})


# ----------------------------------------------------------------------------- fraud


def _count_since(entries: Sequence[Mapping[str, Any]], since: str) -> int:
    """Entries at or after `since` (canonical UTC texts order like their times, rule H1)."""
    return sum(1 for e in entries if e["tx_time"] >= since)


def fraud_frame(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in records:
        t = parse_time(r["tx_time"])
        day, week = canonical_time(t - timedelta(days=1)), canonical_time(t - timedelta(days=7))
        rows.append(
            {
                "amount": float(r["amount"]),
                "cust_tx_7d": _count_since(r["customer_history"], week),
                "term_tx_1d": _count_since(r["terminal_history"], day),
                "term_tx_7d": _count_since(r["terminal_history"], week),
            }
        )
    return pd.DataFrame(rows, columns=["amount", "cust_tx_7d", "term_tx_1d", "term_tx_7d"])


# ----------------------------------------------------------------------------- forecast

WEATHER = ("weathersit", "temp", "atemp", "hum", "windspeed")


def forecast_frame(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in records:
        cal, hist = r["calendar"], r["history"]
        last = hist[-1] if hist else {}
        day_before = hist[-24] if len(hist) >= 24 else {}
        row: dict[str, Any] = {
            "hour_of_week": int(cal["weekday"]) * 24 + int(cal["hr"]),
            "weekday": cal["weekday"],
            "workingday": cal["workingday"],
            "lag1_cnt": last.get("cnt"),
            "lag24_cnt": day_before.get("cnt"),
        }
        row.update({w: last.get(w) for w in WEATHER})
        rows.append(row)
    out = pd.DataFrame(rows)
    for c in ("temp", "atemp", "hum", "windspeed", "lag1_cnt", "lag24_cnt"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


# ----------------------------------------------------------------------------- recommendation


@dataclass(frozen=True)
class Popularity:
    """Train-popularity percentile per item (0 = best seller, 1 = least sold); unseen items -> 1."""

    percentile: Mapping[str, float]

    @classmethod
    def of(cls, codes: Iterable[str]) -> Popularity:
        """From the item codes of sold lines (one count per line)."""
        counts = Counter(str(c) for c in codes)
        ranked = sorted(counts, key=lambda c: (-counts[c], c))
        top = max(len(ranked) - 1, 1)
        return cls({c: i / top for i, c in enumerate(ranked)})

    def of_items(self, items: Sequence[str]) -> float:
        if not items:
            return math.nan
        return float(np.mean([self.percentile.get(str(i), 1.0) for i in items]))

    def unseen_share(self, items: Sequence[str]) -> float:
        if not items:
            return math.nan
        return float(np.mean([str(i) not in self.percentile for i in items]))

    def __contains__(self, item: object) -> bool:
        return str(item) in self.percentile

    def __len__(self) -> int:
        return len(self.percentile)


def recommendation_inputs(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "history_lines": [len(r["history"]) for r in records],
            "cold_start": [
                "true" if r.get("customer_id") is None or not r["history"] else "false" for r in records
            ],
        }
    )


def recommendation_outputs(outputs: Sequence[Mapping[str, Any]], pop: Popularity) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "fallback": [str(o["fallback"]) for o in outputs],
            "rec_popularity": [pop.of_items(o["items"]) for o in outputs],
        }
    )


# ----------------------------------------------------------------------------- vision


def vision_frame(images: np.ndarray) -> pd.DataFrame:
    x = np.asarray(images, dtype=np.float64)
    rows = x.mean(axis=2).var(axis=1)
    cols = x.mean(axis=1).var(axis=1)
    return pd.DataFrame(
        {
            "brightness": x.mean(axis=(1, 2)),
            "contrast": x.std(axis=(1, 2)),
            "orientation": np.log((rows + 1.0) / (cols + 1.0)),
        }
    )


# ----------------------------------------------------------------------------- nlp

_TOKEN = re.compile(r"[^\W_]+", re.UNICODE)
_LATIN = ("LATIN",)


def tokens(text: str) -> list[str]:
    return [t.casefold() for t in _TOKEN.findall(unicodedata.normalize("NFKC", text))]


def vocabulary(texts: Iterable[str]) -> frozenset[str]:
    return frozenset(t for text in texts for t in tokens(text))


def _non_latin_share(text: str) -> float:
    letters = [c for c in unicodedata.normalize("NFKC", text) if unicodedata.category(c).startswith("L")]
    if not letters:
        return 0.0
    other = sum(1 for c in letters if not unicodedata.name(c, "").startswith(_LATIN))
    return other / len(letters)


def nlp_frame(texts: Sequence[str], vocab: frozenset[str]) -> pd.DataFrame:
    rows = []
    for text in texts:
        toks = tokens(text)
        rows.append(
            {
                "char_length": len(text),
                "token_count": len(toks),
                "unknown_token_rate": (sum(t not in vocab for t in toks) / len(toks)) if toks else 0.0,
                "scope": "in_scope" if _non_latin_share(text) <= 0.5 else "out_of_scope",
            }
        )
    return pd.DataFrame(rows, columns=["char_length", "token_count", "unknown_token_rate", "scope"])
