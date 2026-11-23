"""Deterministic, order-independent split assignment (D02).

Every row/group gets u = SHA-256(seed:key) / 2**64. Within each stratum keys are
ordered by u and cut at the exact cumulative fractions, so the same data and
seed always give the same split regardless of file order, and adding or
removing unrelated rows does not move existing keys between strata cut points
more than the proportions require.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

SPLITS = ("train", "dev", "acceptance")


def unit_hash(keys: pd.Series, seed: int) -> pd.Series:
    vals = [
        int(hashlib.sha256(f"{seed}:{k}".encode()).hexdigest()[:16], 16) / 2**64 for k in keys.astype(str)
    ]
    return pd.Series(vals, index=keys.index, dtype="float64")


def _cut(n: int, fractions: Mapping[str, float]) -> list[str]:
    names = [s for s in SPLITS if s in fractions]
    bounds = np.cumsum([fractions[s] for s in names])
    counts = np.round(bounds * n).astype(int)
    counts[-1] = n
    out: list[str] = []
    prev = 0
    for name, c in zip(names, counts, strict=True):
        out += [name] * (int(c) - prev)
        prev = int(c)
    return out


def stratified(keys: pd.Series, strata: pd.Series, fractions: Mapping[str, float], seed: int) -> pd.Series:
    """Assign each key to a split, preserving the strata proportions."""
    u = unit_hash(keys, seed)
    out = pd.Series(index=keys.index, dtype="object")
    for idx in strata.groupby(strata, sort=True).groups.values():
        order = u.loc[idx].sort_values(kind="mergesort").index
        out.loc[order] = _cut(len(order), fractions)
    return out.astype("string")


def grouped(
    keys: pd.Series, groups: pd.Series, strata: pd.Series, fractions: Mapping[str, float], seed: int
) -> pd.Series:
    """Assign whole groups (e.g. near-duplicate texts, invoices) to one split.

    A group's stratum is the smallest stratum value among its members (independent of row
    order; review fix — "first member" made the split depend on file order). Mixed groups
    are reported by the caller."""
    frame = pd.DataFrame({"key": keys, "group": groups, "stratum": strata.astype(str)})
    g = frame.groupby("group", sort=True).agg(stratum=("stratum", "min")).reset_index()
    g_split = stratified(g["group"], g["stratum"], fractions, seed)
    mapping = dict(zip(g["group"], g_split, strict=True))
    return frame["group"].map(mapping).astype("string")


def time_ordered_by_unit(times: pd.Series, fractions: Mapping[str, float], unit: str = "D") -> pd.Series:
    """Cut consecutive time units (e.g. days) in order: first 60% train, next 20% dev, ..."""
    units = times.dt.floor(unit)
    distinct = np.sort(units.unique())
    labels = _cut(len(distinct), fractions)
    mapping = dict(zip(distinct, labels, strict=True))
    return units.map(mapping).astype("string")


def by_cutoffs(times: pd.Series, cutoffs: Sequence[tuple[str, pd.Timestamp]]) -> pd.Series:
    """`cutoffs` = [("train", end), ("dev", end), ("acceptance", end)]; ends are exclusive."""
    out = pd.Series(pd.NA, index=times.index, dtype="string")
    start = None
    for name, end in cutoffs:
        mask = times < end if start is None else (times >= start) & (times < end)
        out[mask] = name
        start = end
    return out


def purge_mask(
    times: pd.Series, split: pd.Series, cutoffs: Sequence[tuple[str, pd.Timestamp]], horizon: pd.Timedelta
) -> pd.Series:
    """True for origins whose target window [t, t+horizon) ends in a different split."""
    end_split = by_cutoffs(times + horizon - pd.Timedelta(microseconds=1), cutoffs)
    return (end_split != split).fillna(True).astype(bool)


def counts(split: pd.Series) -> dict[str, int]:
    vc = split.value_counts(dropna=False)
    return {str(k): int(v) for k, v in vc.items()}
