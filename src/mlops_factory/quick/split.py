"""Quick modeling's own split (design 18 section 5.5, decision B2).

`data.split` is not used: its `SPLITS` names are `train`/`dev`/`acceptance`, it cuts by day and it rounds per
stratum in a way the specification does not allow. This module does the following.

**The key.** Every row gets `u` in [0, 1): a hash of the row's *feature content* (the kept feature columns,
not the split keys, not the target) and the seed. Rows with the same feature content get the same `u`, so
they are never separated, and `u` does not depend on the order of the rows. The encoding (`row_hashes`):

- each column becomes a 64-bit code per cell: floats by their IEEE bits (`-0.0` is `0.0`), integers and
  booleans by their value, datetimes by their nanoseconds since the epoch (UTC), anything else by pandas'
  `hash_array` (siphash with a fixed key, so it is the same in every process and run); a missing cell
  gets one constant code whatever its type;
- the code is scrambled with splitmix64 together with the position of the column, and chained over the
  columns in frame order; the chain starts from a value derived from the seed.

**The strategy** is chosen by priority: time, group, stratified (classification), random (regression).

- time: stable sort by (time, original row number), cut by *row ratio* (the newest 15% is test and the
  15% before that is valid). Only rows with the same time depend on the row order. A missing time sorts
  last (the rows whose time is unknown are never used to train a model that is tested on the past); the
  profile refuses a time column with more than 20% missing cells and warns above 5%.
- group: groups ordered by the hash of the group value and the seed; a whole group goes to train until the
  train target is reached, then to valid until the valid target is reached, then to test.
- stratified: per class, rows ordered by `u`; the counts per class are exact (largest remainder).
- random: rows ordered by `u`, 70/15/15 of all rows (largest remainder).

The largest remainder breaks a tie between equal fractional parts by a hash of the seed and the index of the
stratum (the class, or 0), never by the order train, valid, test: with a fixed order every stratum's spare
row would go to valid and test would be systematically smaller than valid.

In the last two, rows with the same `u` (the same feature content) form one block that is never cut: a cut
moves to the nearest block boundary. Without duplicated rows the counts are exact. A duplicated block
that makes a ratio drift beyond the tolerance is refused, not split; when few distinct feature rows are
what breaks the size or ratio check the refusal says so (`why=duplicate_blocks`, `n_blocks`).

The prepared frame is the one `profile.profile_frame` returned for the stored data; the positions in the
roles are positions in it (see the contract in `profile.py`).

The result holds counts, ratios and the digest of the assignment only. No value, no category and no raw
column name is put in it or in an error.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Any, cast

import numpy as np

from mlops_factory.canonical import DIGEST_PREFIX
from mlops_factory.quick.errors import QuickError, Reason
from mlops_factory.quick.request import QuickRequest
from mlops_factory.quick.results import ColumnRoles, ProfileResult, SplitCounts, SplitResult

SPLIT_NAMES: tuple[str, str, str] = ("train", "valid", "test")
RATIO_WEIGHTS: tuple[int, int, int] = (70, 15, 15)  # percent; integers keep the largest remainder exact
TARGET_RATIOS: tuple[float, float, float] = (0.70, 0.15, 0.15)

MIN_TRAIN_ROWS = 20
MIN_EVAL_ROWS = 10  # valid and test each
MIN_CLASS_COUNT = 3  # of every class, in train, valid and test
RATIO_TOLERANCE = 0.03  # percentage points / 100, plus the rounding allowance (one row per stratum)
GROUP_RATIO_TOLERANCE = 0.10

_U64 = np.uint64
_GOLDEN = _U64(0x9E3779B97F4A7C15)
_MISSING_CODE = _U64(0xD6E8FEB86659FD93)
_M1 = _U64(0xBF58476D1CE4E5B9)
_M2 = _U64(0x94D049BB133111EB)
_TWO53 = float(1 << 53)


# ----------------------------------------------------------------------------- hashing


def _splitmix(x: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """The splitmix64 finaliser on an array of uint64 (wraps modulo 2**64)."""
    with np.errstate(over="ignore"):
        x = x ^ (x >> _U64(30))
        x = x * _M1
        x = x ^ (x >> _U64(27))
        x = x * _M2
        x = x ^ (x >> _U64(31))
    return x


def _seed_state(seed: int) -> np.uint64:
    with np.errstate(over="ignore"):
        return cast("np.uint64", _splitmix(np.array([(_U64(seed) + _GOLDEN)], dtype=np.uint64))[0])


def column_codes(series: Any) -> np.ndarray[Any, Any]:
    """One uint64 per cell of a column; the same cell content gives the same code in every process."""
    import pandas as pd

    missing = np.asarray(series.isna().to_numpy(), dtype=bool)
    dtype = series.dtype
    codes: np.ndarray[Any, Any]
    if pd.api.types.is_bool_dtype(dtype):
        codes = np.asarray(series.fillna(False).to_numpy(dtype="uint8"), dtype=np.uint64)
    elif pd.api.types.is_datetime64_any_dtype(dtype):
        values = series
        if getattr(dtype, "tz", None) is not None:
            values = series.dt.tz_convert("UTC").dt.tz_localize(None)
        ns = values.astype("datetime64[ns]").to_numpy().view("int64")
        codes = ns.astype(np.int64).view(np.uint64)
    elif pd.api.types.is_unsigned_integer_dtype(dtype):
        codes = np.asarray(series.fillna(0).to_numpy(dtype="uint64"), dtype=np.uint64)
    elif pd.api.types.is_integer_dtype(dtype):
        signed = np.asarray(series.fillna(0).to_numpy(dtype="int64"), dtype=np.int64)
        codes = signed.view(np.uint64)
    elif pd.api.types.is_float_dtype(dtype):
        floats = np.asarray(series.to_numpy(dtype="float64", na_value=np.nan), dtype=np.float64)
        floats = np.where(np.isnan(floats), 0.0, floats) + 0.0  # `+ 0.0` turns -0.0 into 0.0
        codes = floats.view(np.uint64)
    else:
        objects = series.astype(object).to_numpy()
        codes = np.asarray(pd.util.hash_array(objects, categorize=True), dtype=np.uint64)
    codes = codes.copy()
    codes[missing] = _MISSING_CODE
    return codes


def row_hashes(frame: Any, positions: Sequence[int], seed: int) -> np.ndarray[Any, Any]:
    """The 64-bit hash of each row's content over the columns at `positions` (frame order), with the seed.

    Rows with the same content in those columns have the same hash; the order of the rows is not used.
    With no column every row has the same hash (one block).
    """
    n = len(frame)
    state = np.full(n, _seed_state(seed), dtype=np.uint64)
    for k, position in enumerate(positions):
        codes = column_codes(frame.iloc[:, position])
        with np.errstate(over="ignore"):
            salt = _U64(k + 1) * _GOLDEN
            state = _splitmix(state ^ _splitmix(codes ^ salt))
    return state


def to_unit(hashes: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Map 64-bit hashes to floats in [0, 1) (the top 53 bits; the order of the hashes is kept)."""
    return np.asarray((hashes >> _U64(11)).astype(np.float64) / _TWO53, dtype=np.float64)


def feature_u(frame: Any, roles: ColumnRoles, seed: int) -> np.ndarray[Any, Any]:
    """`u` of every row from the content of the kept feature columns (not the target, not the keys)."""
    return to_unit(row_hashes(frame, [c.position for c in roles.features], seed))


# ----------------------------------------------------------------------------- counts and cuts


def tiebreak_key(seed: int, stratum: int) -> int:
    """A 64-bit key from the seed and the index of the stratum (the class, or 0): it orders the parts when
    the fractional parts of the largest remainder tie, so the spare row does not always go to one part."""
    with np.errstate(over="ignore"):
        mixed = _seed_state(seed) ^ (_U64(stratum + 1) * _GOLDEN)
        return int(_splitmix(np.array([mixed], dtype=np.uint64))[0])


def _part_ranks(key: int, parts: int) -> list[int]:
    with np.errstate(over="ignore"):
        salted = np.array([_U64(key) ^ (_U64(i + 1) * _GOLDEN) for i in range(parts)], dtype=np.uint64)
        return [int(v) for v in _splitmix(salted)]


def largest_remainder(
    n: int, weights: Sequence[int] = RATIO_WEIGHTS, tiebreak: int | None = None
) -> tuple[int, int, int]:
    """Integer counts for `n` rows in the ratio `weights` (percent): floors, then the rows left go to the
    largest fractional parts. Exact integer maths. A tie between equal fractional parts goes to the earlier
    part (train, valid, test) without `tiebreak`, and by the hash order of the parts (`tiebreak_key`) with
    it."""
    total = sum(weights)
    quotas = [n * w for w in weights]
    counts = [q // total for q in quotas]
    remainders = [q % total for q in quotas]
    left = n - sum(counts)
    ranks = list(range(len(weights))) if tiebreak is None else _part_ranks(tiebreak, len(weights))
    for index in sorted(range(len(weights)), key=lambda i: (-remainders[i], ranks[i], i))[:left]:
        counts[index] += 1
    return counts[0], counts[1], counts[2]


def _block_cuts(sorted_u: np.ndarray[Any, Any], n_train: int, n_valid: int) -> tuple[int, int]:
    """Cut positions (end of train, end of valid) in a `u`-sorted run that never separate equal `u`.

    The cut is the block boundary nearest to the target position (the smaller one on a tie). With distinct
    `u` every position is a boundary, so the counts are exactly the targets.
    """
    n = len(sorted_u)
    interior = np.flatnonzero(sorted_u[1:] != sorted_u[:-1]) + 1
    boundaries = np.concatenate(([0], interior, [n])).astype(np.int64)

    def nearest(target: int, floor: int) -> int:
        usable = boundaries[boundaries >= floor]
        distance = np.abs(usable - target)
        return int(usable[int(np.argmin(distance))])  # argmin: the first (smaller) one on a tie

    first = nearest(n_train, 0)
    second = nearest(n_train + n_valid, first)
    return first, second


def _assign_blocks(
    index: np.ndarray[Any, Any], u: np.ndarray[Any, Any], codes: np.ndarray[Any, Any], tiebreak: int
) -> None:
    """Assign the rows in `index` (one stratum) in place: order by `u`, cut with `largest_remainder`."""
    if len(index) == 0:
        return
    order = np.argsort(u[index], kind="stable")
    sorted_index = index[order]
    n_train, n_valid, _ = largest_remainder(len(index), tiebreak=tiebreak)
    first, second = _block_cuts(u[sorted_index], n_train, n_valid)
    codes[sorted_index[:first]] = 0
    codes[sorted_index[first:second]] = 1
    codes[sorted_index[second:]] = 2


def _time_keys(frame: Any, position: int) -> np.ndarray[Any, Any]:
    """The time column as floats for sorting (a missing time is NaN and sorts last); datetimes in ns."""
    import pandas as pd

    series = frame.iloc[:, position]
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        if getattr(series.dtype, "tz", None) is not None:
            series = series.dt.tz_convert("UTC").dt.tz_localize(None)
        ns = series.astype("datetime64[ns]").to_numpy().view("int64").astype(np.float64)
        return np.where(np.asarray(series.isna().to_numpy(), dtype=bool), np.nan, ns)
    if pd.api.types.is_bool_dtype(series.dtype) or not pd.api.types.is_numeric_dtype(series.dtype):
        raise QuickError(Reason.datetime_unparsed, 1, why="unparsed")
    return np.asarray(series.to_numpy(dtype="float64", na_value=np.nan), dtype=np.float64)


def _assign_time(keys: np.ndarray[Any, Any], tiebreak: int) -> np.ndarray[Any, Any]:
    n = len(keys)
    order = np.argsort(keys, kind="stable")  # ties by the original row number; NaN last
    n_train, n_valid, _ = largest_remainder(n, tiebreak=tiebreak)
    codes = np.empty(n, dtype=np.int8)
    codes[order[:n_train]] = 0
    codes[order[n_train : n_train + n_valid]] = 1
    codes[order[n_train + n_valid :]] = 2
    return codes


def _assign_groups(group_hash: np.ndarray[Any, Any], tiebreak: int) -> tuple[np.ndarray[Any, Any], int]:
    unique, inverse = np.unique(group_hash, return_inverse=True)  # sorted by hash: the group order
    sizes = np.bincount(inverse, minlength=len(unique))
    n_train, n_valid, _ = largest_remainder(len(group_hash), tiebreak=tiebreak)
    before = np.cumsum(sizes) - sizes
    per_group = np.where(before < n_train, 0, np.where(before < n_train + n_valid, 1, 2)).astype(np.int8)
    return per_group[inverse], len(unique)


# ----------------------------------------------------------------------------- checks


def _class_codes(frame: Any, roles: ColumnRoles) -> np.ndarray[Any, Any]:
    import pandas as pd

    codes, _ = pd.factorize(frame.iloc[:, roles.target.position], sort=True)
    return np.asarray(codes, dtype=np.int64)


def _per_split_counts(
    classes: np.ndarray[Any, Any], codes: np.ndarray[Any, Any], n_classes: int
) -> list[Any]:
    return [np.bincount(classes[codes == s], minlength=n_classes) for s in range(3)]


def _sizes_ok(counts: Sequence[int]) -> bool:
    return counts[0] >= MIN_TRAIN_ROWS and counts[1] >= MIN_EVAL_ROWS and counts[2] >= MIN_EVAL_ROWS


def _blocks_detail(n_blocks: int | None) -> dict[str, Any]:
    return {} if n_blocks is None else {"why": "duplicate_blocks", "n_blocks": n_blocks}


def _check_sizes(counts: Sequence[int], *, n_blocks: int | None = None) -> None:
    """`n_blocks` is given when few distinct feature rows are what makes the sizes too small."""
    if not _sizes_ok(counts):
        raise QuickError(
            Reason.split_too_small,
            n_train=counts[0],
            n_valid=counts[1],
            n_test=counts[2],
            min_train=MIN_TRAIN_ROWS,
            min_valid_test=MIN_EVAL_ROWS,
            **_blocks_detail(n_blocks),
        )


def _check_classes(per_split: Sequence[Any]) -> None:
    for name, counts in zip(SPLIT_NAMES, per_split, strict=True):
        smallest = int(counts.min())
        if smallest < MIN_CLASS_COUNT:
            raise QuickError(
                Reason.class_too_small, split=name, min_class_count=smallest, required=MIN_CLASS_COUNT
            )


def _check_ratios(
    counts: Sequence[int], n: int, strategy: str, n_strata: int, *, n_blocks: int | None = None
) -> tuple[float, float, float]:
    """`n_blocks` is given when duplicated feature rows (blocks that are never cut) can explain a drift."""
    realised = (counts[0] / n, counts[1] / n, counts[2] / n)
    if strategy == "group":
        worst = max(abs(r - t) for r, t in zip(realised, TARGET_RATIOS, strict=True))
        if worst >= GROUP_RATIO_TOLERANCE - 1e-12:
            raise QuickError(
                Reason.group_split_unbalanced,
                train_ratio=round(realised[0], 4),
                valid_ratio=round(realised[1], 4),
                test_ratio=round(realised[2], 4),
            )
    elif strategy != "time":
        tolerance = RATIO_TOLERANCE + n_strata / n  # one row of rounding per stratum
        worst = max(abs(r - t) for r, t in zip(realised, TARGET_RATIOS, strict=True))
        if worst > tolerance + 1e-12:
            detail: dict[str, Any] = _blocks_detail(n_blocks) or {"why": "ratio"}
            raise QuickError(
                Reason.split_invariant_violated,
                check="ratio",
                train_ratio=round(realised[0], 4),
                valid_ratio=round(realised[1], 4),
                test_ratio=round(realised[2], 4),
                **detail,
            )
    return realised


def _check_time_order(keys: np.ndarray[Any, Any], codes: np.ndarray[Any, Any]) -> None:
    """train max <= valid min <= test min, over the rows whose time is known."""
    known = ~np.isnan(keys)
    bounds: list[tuple[float, float] | None] = []
    for s in range(3):
        values = keys[(codes == s) & known]
        bounds.append((float(values.min()), float(values.max())) if len(values) else None)
    train, valid, test = bounds
    if train is not None and valid is not None and train[1] > valid[0]:
        raise QuickError(Reason.split_invariant_violated, why="time_order", boundary="train_valid")
    if valid is not None and test is not None and valid[1] > test[0]:
        raise QuickError(Reason.split_invariant_violated, why="time_order", boundary="valid_test")
    if train is not None and test is not None and train[1] > test[0]:
        raise QuickError(Reason.split_invariant_violated, why="time_order", boundary="train_test")


def _check_groups_not_crossing(group_hash: np.ndarray[Any, Any], codes: np.ndarray[Any, Any]) -> None:
    order = np.argsort(group_hash, kind="stable")
    sorted_hash = group_hash[order]
    sorted_codes = codes[order]
    same_group = sorted_hash[1:] == sorted_hash[:-1]
    if bool(np.any(same_group & (sorted_codes[1:] != sorted_codes[:-1]))):
        raise QuickError(Reason.split_invariant_violated, why="group_crossing")


def _check_duplicates_not_crossing(
    u: np.ndarray[Any, Any], classes: np.ndarray[Any, Any] | None, codes: np.ndarray[Any, Any]
) -> None:
    """Rows with the same feature content (and, when stratified, the same class) share one split."""
    keys = [u] if classes is None else [u, classes.astype(np.float64)]
    order = np.lexsort(tuple(reversed(keys)))
    same = np.ones(len(order) - 1, dtype=bool)
    for key in keys:
        sorted_key = key[order]
        same &= sorted_key[1:] == sorted_key[:-1]
    sorted_codes = codes[order]
    if bool(np.any(same & (sorted_codes[1:] != sorted_codes[:-1]))):
        raise QuickError(Reason.split_invariant_violated, why="duplicate_rows_crossing")


# ----------------------------------------------------------------------------- the split


def choose_strategy(roles: ColumnRoles, request: QuickRequest, task: str) -> str:
    """time > group > stratified (classification) > random (regression). Both keys is refused (exit 64)."""
    if roles.time_column is not None and roles.group_column is not None:
        raise QuickError(Reason.time_group_conflict)
    if request.time_column is not None and request.group_column is not None:
        raise QuickError(Reason.time_group_conflict)
    if roles.time_column is not None:
        return "time"
    if roles.group_column is not None:
        return "group"
    return "random" if task == "regression" else "stratified"


def _duplicate_blocks(
    strategy: str,
    u: np.ndarray[Any, Any],
    classes: np.ndarray[Any, Any] | None,
    n: int,
    n_classes: int,
    seed: int,
) -> tuple[int | None, int | None]:
    """(for the size check, for the ratio check): the number of blocks of equal feature rows when they are
    what breaks the check, else None.

    Blocks are never cut, so they drift the counts. The ratio check can only fail because of them (without
    duplicates the counts are exact); the size check is blamed on them only when the exact counts would pass.
    """
    if strategy not in ("stratified", "random") or n == 0:
        return None, None
    if classes is None:
        n_blocks = int(np.unique(u).size)
    else:
        order = np.lexsort((classes, u))
        su, sc = u[order], classes[order]
        n_blocks = 1 + int(np.sum((su[1:] != su[:-1]) | (sc[1:] != sc[:-1])))
    if n_blocks >= n:
        return None, None
    if classes is None:
        exact = largest_remainder(n, tiebreak=tiebreak_key(seed, 0))
    else:
        per_class = np.bincount(classes, minlength=n_classes)
        parts = [largest_remainder(int(c), tiebreak=tiebreak_key(seed, k)) for k, c in enumerate(per_class)]
        exact = (sum(p[0] for p in parts), sum(p[1] for p in parts), sum(p[2] for p in parts))
    return (n_blocks if _sizes_ok(exact) else None), n_blocks


def make_split(
    frame: Any, roles: ColumnRoles, request: QuickRequest, profile_result: ProfileResult
) -> tuple[SplitResult, np.ndarray[Any, Any]]:
    """Split the prepared frame (the output of `profile.profile_frame`) into train, valid and test.

    Returns the `SplitResult` (counts, ratios, minority counts, strategy, the digest of the assignment)
    and the assignment: a numpy array of `'train'`, `'valid'` and `'test'`, one per row of `frame` in the
    frame's row order. Errors (all `QuickError`): `time_group_conflict` (64); `split_too_small`,
    `class_too_small`, `group_split_unbalanced`, `split_invariant_violated` (1).
    """
    n = len(frame)
    task = profile_result.task
    strategy = choose_strategy(roles, request, task)
    classification = task != "regression"
    classes = _class_codes(frame, roles) if classification else None
    n_classes = int(classes.max()) + 1 if classes is not None and n else 0
    seed = request.seed

    u = feature_u(frame, roles, seed)
    codes = np.zeros(n, dtype=np.int8)
    keys: np.ndarray[Any, Any] | None = None
    group_hash: np.ndarray[Any, Any] | None = None
    n_groups: int | None = None
    n_strata = 1
    if strategy == "time":
        assert roles.time_column is not None
        keys = _time_keys(frame, roles.time_column.position)
        codes = _assign_time(keys, tiebreak_key(seed, 0))
    elif strategy == "group":
        assert roles.group_column is not None
        group_hash = row_hashes(frame, [roles.group_column.position], seed)
        codes, n_groups = _assign_groups(group_hash, tiebreak_key(seed, 0))
    elif classification:
        assert classes is not None
        n_strata = max(n_classes, 1)
        for label in range(n_classes):
            _assign_blocks(np.flatnonzero(classes == label), u, codes, tiebreak_key(seed, label))
    else:
        _assign_blocks(np.arange(n), u, codes, tiebreak_key(seed, 0))

    counts = [int(np.sum(codes == s)) for s in range(3)]
    sizes_blocks, ratio_blocks = _duplicate_blocks(strategy, u, classes, n, n_classes, seed)
    per_split: list[Any] = []
    minority: tuple[int | None, int | None, int | None] = (None, None, None)
    # a badly unbalanced group split has too few rows in a part too: say what is wrong first
    ratio_first = strategy == "group" and n > 0
    realised = _check_ratios(counts, n, strategy, n_strata) if ratio_first else (0.0, 0.0, 0.0)
    _check_sizes(counts, n_blocks=sizes_blocks)
    if classes is not None:
        per_split = _per_split_counts(classes, codes, n_classes)
        _check_classes(per_split)
        minority = (
            int(per_split[0].min()),
            int(per_split[1].min()),
            int(per_split[2].min()),
        )
    if not ratio_first:
        realised = _check_ratios(counts, n, strategy, n_strata, n_blocks=ratio_blocks)
    if keys is not None:
        _check_time_order(keys, codes)
    if group_hash is not None:
        _check_groups_not_crossing(group_hash, codes)
    if strategy in ("stratified", "random"):
        _check_duplicates_not_crossing(u, classes if strategy == "stratified" else None, codes)

    names = np.array(SPLIT_NAMES)
    assignment = names[codes]
    digest = DIGEST_PREFIX + hashlib.sha256(codes.astype(np.uint8).tobytes()).hexdigest()
    result = SplitResult(
        strategy=cast("Any", strategy),
        seed=seed,
        counts=SplitCounts(n_train=counts[0], n_valid=counts[1], n_test=counts[2]),
        target_ratios=TARGET_RATIOS,
        realised_ratios=realised,
        minority_counts=minority,
        n_groups=n_groups,
        assignment_digest=digest,
    )
    return result, assignment
