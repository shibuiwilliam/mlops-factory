"""Texts, labels, groups and slices of the NLP case (U06).

- **N1** (`interfaces/cases.py`): `text` is a string of 1..`NLP_MAX_CHARS` characters (Python code
  points) that is not whitespace only and holds no NUL character. Lone surrogates are not Unicode
  scalar values and are refused too (they cannot be encoded as UTF-8). Any other character is data.
  `text_error` returns the reason without quoting the value: error messages never carry text.
- **Labels**: `spam` = 1, `ham` = 0; any other value stops training (counts only, never the rows).
- **Groups** (ADR-0011, D02): `dup_group` is the first 16 hex digits of the SHA-256 of
  `data.cases.normalize_text(text)`. `check_groups` recomputes it for every train and dev row and
  stops when a row disagrees with its column or when a group appears in both splits, before
  anything is fitted.
- **Lite subset** (design-decisions §2.4): at most `max_train_rows` train rows, whole groups only,
  chosen in the order of a seeded hash of the group key (no label is used to choose).
- **Length slices**: the evaluation contract's `short` (< 50 characters), `medium` (50..149) and
  `long` (>= 150); `evaldata` parses the contract text and checks that it still says this.
- **Digit mask** (TF-IDF only): every decimal digit becomes `0` before tokenisation, so phone-like
  numbers keep their shape (a spam signal) but no individual number reaches a hash bucket.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from mlops_factory.canonical import digest_json
from mlops_factory.contracts.contracts import DataContract
from mlops_factory.contracts.registry import load_document
from mlops_factory.data import validate as va
from mlops_factory.data.cases import normalize_text
from mlops_factory.interfaces.cases import NLP_LABELS, NLP_MAX_CHARS

ROW_ID = "row_id"
TEXT = "text"
GROUP = "dup_group"
TARGET = "label"
POSITIVE, NEGATIVE = "spam", "ham"
INPUT_FIELDS: tuple[str, ...] = (TEXT,)
FEATURES: tuple[str, ...] = (TEXT, GROUP)  # pipelines/nlp_demo/params.yaml `features`
MAX_CHARS = NLP_MAX_CHARS
GROUP_HEX = 16
TEXT_VERSION = "nlp-text/1"
# (name, lower bound inclusive, upper bound exclusive or None) in characters
LENGTH_SLICES: tuple[tuple[str, int, int | None], ...] = (
    ("short", 0, 50),
    ("medium", 50, 150),
    ("long", 150, None),
)
EXAMPLE_TEXT = "example message for the warm-up and the signature"
_DIGIT = re.compile(r"\d")
_SURROGATE = re.compile("[\ud800-\udfff]")


class TextDataError(ValueError):
    """The case data violates the contract (reported with counts, never with rows)."""


def text_error(value: object) -> str | None:
    """Why `value` is not a valid N1 text, or None. Never quotes the value."""
    if type(value) is not str:  # a str subclass could redefine str()/strip(): refused
        return "must be a string"
    if not value:
        return "must not be empty (1..2000 characters)"
    if len(value) > MAX_CHARS:
        return f"is longer than {MAX_CHARS} characters"  # (wording: batch maps "must be a" to wrong_type)
    if "\x00" in value:
        return "must not contain a NUL character"
    if not value.strip():
        return "must not be whitespace only"
    if _SURROGATE.search(value):
        return "holds a lone surrogate (not valid Unicode)"
    return None


def mask_digits(text: str) -> str:
    return _DIGIT.sub("0", text)


def group_key(text: str) -> str:
    """D02's near-duplicate key (`data.cases.nlp_demo`)."""
    return hashlib.sha256(normalize_text(text).encode()).hexdigest()[:GROUP_HEX]


def length_slice(n_chars: int) -> str:
    for name, lo, hi in LENGTH_SLICES:
        if n_chars >= lo and (hi is None or n_chars < hi):
            return name
    raise ValueError("negative length")  # pragma: no cover - lengths are >= 0


def slice_masks(lengths: Iterable[int]) -> dict[str, np.ndarray]:
    n = np.asarray(list(lengths), dtype=np.int64)
    return {name: (n >= lo) & (n < hi if hi is not None else True) for name, lo, hi in LENGTH_SLICES}


def labels(values: pd.Series) -> np.ndarray:
    """spam = 1, ham = 0. Anything else (incl. missing) is a data violation."""
    s = values.astype("string")
    bad = ~s.isin(list(NLP_LABELS)).fillna(False)
    if bool(bad.any()):
        raise TextDataError(f"{int(bad.sum())} rows have a label outside {list(NLP_LABELS)}")
    out: np.ndarray = (s == POSITIVE).to_numpy(dtype=np.int64)
    return out


def rows_digest(row_ids: Iterable[object]) -> str:
    """Same rule as `data.validate.FitRecord`: digest of the sorted row ids."""
    return digest_json(sorted(map(str, row_ids)))


def check_texts(frame: pd.DataFrame, split: str) -> None:
    """Every stored text satisfies N1 (counts only)."""
    bad = int(sum(text_error(t) is not None for t in frame[TEXT].tolist()))
    if bad:
        raise TextDataError(f"{bad} {split} rows hold a text outside the input contract N1")


def check_groups(train: pd.DataFrame, dev: pd.DataFrame) -> dict[str, int]:
    """Recompute the duplicate groups and refuse any group that crosses train/dev."""
    for split, frame in (("train", train), ("dev", dev)):
        recomputed = frame[TEXT].map(group_key)
        wrong = int((recomputed != frame[GROUP].astype(str)).sum())
        if wrong:
            raise va.LeakageError(
                f"{wrong} {split} rows have a dup_group that is not the D02 normalisation of their text"
            )
    train_groups = set(train[GROUP].astype(str))
    dev_groups = set(dev[GROUP].astype(str))
    crossing = len(train_groups & dev_groups)
    if crossing:
        raise va.LeakageError(f"{crossing} near-duplicate groups appear in both train and dev")
    return {"train_groups": len(train_groups), "dev_groups": len(dev_groups), "crossing_groups": 0}


def _group_order(groups: Sequence[str], seed: int) -> list[str]:
    def key(g: str) -> tuple[str, str]:
        return (hashlib.sha256(f"{seed}:{g}".encode()).hexdigest(), g)

    return sorted(groups, key=key)


def lite_subset(frame: pd.DataFrame, max_rows: int, seed: int) -> np.ndarray:
    """Boolean mask of whole groups with at most `max_rows` rows (all rows when they fit).

    Groups are visited in seeded-hash order; a group that would exceed the budget is skipped and
    smaller ones later in the order may still fit. Labels are not used."""
    if max_rows < 1:
        raise ValueError("max_train_rows must be >= 1")
    groups = frame[GROUP].astype(str)
    if len(frame) <= max_rows:
        return np.ones(len(frame), dtype=bool)
    sizes = groups.value_counts()
    chosen: set[str] = set()
    total = 0
    for g in _group_order(list(sizes.index), seed):
        size = int(sizes[g])
        if total + size <= max_rows:
            chosen.add(g)
            total += size
        if total == max_rows:
            break
    mask: np.ndarray = groups.isin(chosen).to_numpy(dtype=bool)
    return mask


def load_contract(root: Path) -> DataContract:
    doc = load_document(root / "contracts" / "cases" / "nlp_demo" / "data.yaml", expect=DataContract)
    assert isinstance(doc, DataContract)
    return doc


def check_contract(contract: DataContract, features: Sequence[str]) -> None:
    """The configured features against the data contract (before anything is read or fitted)."""
    va.check_feature_columns(list(features), contract)
    if sorted(features) != sorted(FEATURES):
        raise va.LeakageError(f"nlp features must be exactly {list(FEATURES)}, got {list(features)}")
    split = contract.split
    if getattr(split, "group_key", None) != GROUP:
        raise va.LeakageError(f"the data contract must split by {GROUP!r} groups")
    if contract.label.column != TARGET or str(contract.label.positive_value) != POSITIVE:
        raise TextDataError("the data contract's label is not label/spam")
    forbidden = set(contract.forbidden_features)
    if TARGET not in forbidden or "message_id" not in forbidden:
        raise va.LeakageError("the data contract no longer forbids the label / message id as inputs")


def spec(model_id: str) -> dict[str, Any]:
    """What a model does to a request text before scoring (bundled as transform/preprocess.json)."""
    base: dict[str, Any] = {
        "version": TEXT_VERSION,
        "input": {"field": TEXT, "min_chars": 1, "max_chars": MAX_CHARS, "rule": "N1"},
        "refused": ["empty", "whitespace_only", "nul", "too_long", "lone_surrogate", "not_a_string"],
        "length_slices": [
            {"name": n, "min_chars": lo, "max_chars_exclusive": hi} for n, lo, hi in LENGTH_SLICES
        ],
    }
    if model_id == "tfidf-logreg":
        base["normalise"] = {"digits": "0", "lowercase": True}
    elif model_id == "minilm-logreg":
        base["normalise"] = {"digits": "kept", "lowercase": "by_the_encoder_tokenizer"}
    else:
        raise ValueError(f"unknown nlp model {model_id!r}")
    return base


def spec_digest(model_id: str) -> str:
    return digest_json(spec(model_id))


def char_lengths(texts: Iterable[str]) -> np.ndarray:
    return np.asarray([len(t) for t in texts], dtype=np.int64)


def summary(frame: pd.DataFrame) -> dict[str, Any]:
    """Aggregates of one split (counts and length quantiles only)."""
    n = char_lengths(frame[TEXT].tolist())
    y = labels(frame[TARGET])
    masks = slice_masks(n)
    return {
        "rows": len(frame),
        "spam": int(y.sum()),
        "ham": int(len(y) - y.sum()),
        "groups": int(frame[GROUP].nunique()),
        "slices": {k: int(v.sum()) for k, v in masks.items()},
    }
