"""Understanding the data (design 18 sections 5.4 and 5.6): `profile_frame` before the split, `screen` after.

`profile_frame` is label independent apart from two things it does with the target: it drops the rows whose
target is missing (and turns an integer-valued float target into an integer) and it decides the task from
the target's distribution. It decides, per column, a role and (in the priority order of design 18 section
5.4) why a column is not a feature, counts duplicate rows, and issues the warnings. It never opens a model.

`screen` runs on the TRAIN rows only, after the split. It finds the columns that reproduce the target
(`target_reproduction`: equal, monotone, or a low-cardinality column that determines it; they leave the
features) and warns about the columns that predict the target alone suspiciously well (`leak_suspect`:
a one-feature shallow tree, trained on the first three quarters of train in hash order and scored on the
last quarter; the column stays). It stops at 20% of `--minutes` and calls `before_check` (the kill switch)
before each column.

**The prepared-frame contract** (what the pipeline, A04 and A06 rely on):

- `profile_frame(df, ...)` is deterministic given the stored `frame.parquet` copy of the data: a resume
  re-reads that copy and rebuilds the same prepared frame (same rows, same order, same parsed datetimes).
  Nothing in it depends on the clock (a date-like cell must contain a full written date; a time of day is
  never stamped with today's date) or on the process.
- Every position in a result (`ColumnRef.position`, `ExcludedColumn.position`) is a column position in the
  PREPARED frame, which has the same columns as `df` in the same order. `make_split` and `screen` take that
  same prepared frame (not a copy with other columns or another row order); `screen` takes the assignment
  that `make_split` returned for it, and slices the train rows itself, so valid and test are never read.
- `--exclude` columns that were dropped at intake are not in `df` at all; the pipeline lists them from the
  request, not from `ProfileResult`.
- `ProfileResult.columns` and `ProfileResult.roles` are PRE-screen: a `target_reproduction` column is still
  a feature there. Later steps must use `final_roles(profile_result, screen_result)`.
- `ProfileResult.positive_label` is decided from all the rows that have a target (one bit about the
  labels, no feature): the rule {0, 1} -> 1, {False, True} -> True, otherwise the minority class, a tie
  goes to the class that sorts later. `screen` uses the minority class of TRAIN to orient its average-
  precision probe, whichever class is the positive label (a probe, not a metric: with a majority positive
  class a perfect leak could not be told from the prior); the two coincide for a minority positive class.

Nothing here puts a value, a category, a row or a raw column name in a result or an error: results hold
positions, safe names (`errors.safe_column_name`), counts, rates and reason codes; the only data-derived
text is a class label that passes `errors.safe_class_labels`. A library exception (whose text can quote a
cell) is never forwarded; it becomes `internal_error` with the class name only.
"""

from __future__ import annotations

import re
import time
import warnings
from collections.abc import Callable
from typing import Any, cast

import numpy as np

from mlops_factory.quick.errors import (
    ExclusionReason,
    QuickError,
    Reason,
    WarningCode,
    safe_class_labels,
    safe_column_name,
)
from mlops_factory.quick.limits import Limits
from mlops_factory.quick.request import QuickRequest, check_metric_allowed
from mlops_factory.quick.results import (
    ClassCount,
    ColumnDecision,
    ColumnRef,
    ColumnRoles,
    DtypeKind,
    ExcludedColumn,
    ProfileResult,
    ScreenResult,
    StepWarning,
    TaskKind,
    Treatment,
)
from mlops_factory.quick.split import feature_u, row_hashes

# --- profile thresholds (design 18 section 5.4)
MAX_CLASSES = 50
NUMERIC_AS_CLASS_MAX_DISTINCT = 20
ONEHOT_MAX_DISTINCT = 20
HIGH_MISSING_RATE = 0.60  # more than this: high_missing
MANY_MISSING_RATE = 0.30  # more than this in a kept column: many_missing
ID_UNIQUE_RATIO = 0.98
ID_MIN_DISTINCT = 50  # more than this
TEXT_MEAN_LENGTH = 50  # more than this
TEXT_UNIQUE_RATIO = 0.5  # more than this
DATETIME_PARSE_FRACTION = 0.95
DATELIKE_LOOKS_FRACTION = 0.5  # of the values look like dates: a column that is "date-like but unparsed"
TIME_MISSING_WARN = 0.05  # a time column with more missing (or unparsed) cells than this: a warning
TIME_MISSING_REFUSE = 0.20  # ... more than this: refused (`datetime_unparsed`, `why=time_missing_rate`)
CLASS_IMBALANCE_RATIO = 0.05  # the minority class below this
DUPLICATE_ROW_RATE = 0.01  # at or above this

# --- screen thresholds (design 18 section 5.6)
SPEARMAN_MIN = 0.999999
LOW_CARDINALITY_RATIO = 0.5  # below this: a determiner candidate
LEAK_AP = 0.99
LEAK_AP_OVER_PRIOR = 0.2
LEAK_ACCURACY = 0.99
LEAK_ACCURACY_OVER_DUMMY = 0.05
LEAK_R2 = 0.99
SCREEN_TIME_FRACTION = 0.2  # of --minutes
PROBE_MAX_ROWS = 100_000  # the probe uses the first rows of train in hash order
PROBE_FIT_PARTS, PROBE_SCORE_PARTS = 3, 1
PROBE_MIN_SCORE_ROWS = 10
PROBE_MIN_CLASS_IN_SCORE = 2  # binary: AP needs both classes in the scored part
PROBE_TREE_DEPTH = 6
PROBE_MIN_LEAF = 3
PROBE_CLIP = 1e30  # the probe tree reads float32: a larger magnitude (or an infinity) would overflow it

# A date-like cell holds only digits and date punctuation and starts with a full written DATE: a 4-digit year
# and two separators (`2020-1-2`, `2020/01/02 10:00`, `31/12/2020`). A time of day ("10:30"), a score
# ("2:1"), a fraction ("1/2") and an age bracket ("18-25") are not dates.
_DATELIKE = re.compile(r"[0-9][0-9\-/:. TtZz+]*")
_YMD_START = re.compile(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?!\d)")
_DMY_START = re.compile(r"^(\d{1,2})[-/](\d{1,2})[-/](\d{4})(?!\d)")


def _internal(exc: Exception) -> QuickError:
    return QuickError(Reason.internal_error, exception=type(exc).__name__)


# ----------------------------------------------------------------------------- dtype helpers


def _is_bool(series: Any) -> bool:
    import pandas as pd

    return bool(pd.api.types.is_bool_dtype(series.dtype))


def _is_datetime(series: Any) -> bool:
    import pandas as pd

    return bool(pd.api.types.is_datetime64_any_dtype(series.dtype))


def _is_integer(series: Any) -> bool:
    import pandas as pd

    return bool(pd.api.types.is_integer_dtype(series.dtype)) and not _is_bool(series)


def _is_float(series: Any) -> bool:
    import pandas as pd

    return bool(pd.api.types.is_float_dtype(series.dtype))


def _is_number(series: Any) -> bool:
    """A non-boolean number (integer or float)."""
    return _is_integer(series) or _is_float(series)


def _dtype_kind(series: Any) -> DtypeKind:
    if _is_bool(series):
        return "bool"
    if _is_datetime(series):
        return "datetime"
    if _is_number(series):
        return "numeric"
    return "object"


def _naive_utc(series: Any) -> Any:
    """A datetime column as naive datetime64[ns] in UTC."""
    if getattr(series.dtype, "tz", None) is not None:
        series = series.dt.tz_convert("UTC").dt.tz_localize(None)
    return series.astype("datetime64[ns]")


def _numeric_view(series: Any) -> np.ndarray[Any, Any] | None:
    """The column as float64 when it is a number, a boolean or a datetime (nanoseconds); else None."""
    if _is_bool(series) or _is_number(series):
        return np.asarray(series.to_numpy(dtype="float64", na_value=np.nan), dtype=np.float64)
    if _is_datetime(series):
        ns = _naive_utc(series).to_numpy().view("int64").astype(np.float64)
        return np.where(np.asarray(series.isna().to_numpy(), dtype=bool), np.nan, ns)
    return None


# ----------------------------------------------------------------------------- the target


def _label_text(label: object) -> str:
    return label if isinstance(label, str) else str(label)


def _classes_in_count_order(target: Any) -> tuple[list[Any], list[int]]:
    """Class values and counts, most frequent first; equal counts keep the sorted order of the values."""
    counts = target.value_counts().sort_index(kind="stable").sort_values(ascending=False, kind="stable")
    return list(counts.index), [int(c) for c in counts.to_numpy()]


def positive_value(target: Any) -> Any | None:
    """The positive class of a binary target (design 18 section 5.4.3), or None when it is not binary.

    The labels {0, 1} (or {False, True}): the one that equals 1; so are exactly the two strings "0" and
    "1" (a 0/1 column read as text). Otherwise the minority class; on equal counts the class that sorts
    later. Pass the prepared target (all rows whose target is present) to get the value that
    `ProfileResult.positive_label` names: that is decided on all the rows with a target, which tells the
    split nothing about any feature (one bit about the labels). `screen` orients its own probe by the
    minority class of train instead (see the module docstring).
    """
    classes, _counts = _classes_in_count_order(target)
    if len(classes) != 2:
        return None
    if set(classes) == {0, 1}:
        return next(c for c in classes if c == 1)
    if set(classes) == {"0", "1"}:
        return "1"
    return classes[-1]  # least frequent; on a tie the later of the sorted values comes last


def _drop_missing_target(df: Any, name: str) -> tuple[Any, int]:
    """Rows whose target is missing (NaN, None, or +-inf) are dropped. Returns the copy and the count."""
    series = df[name]
    bad = np.asarray(series.isna().to_numpy(), dtype=bool)
    if _is_float(series):
        values = np.asarray(series.to_numpy(dtype="float64", na_value=np.nan), dtype=np.float64)
        bad = bad | np.isinf(values)
    return df.loc[~bad].reset_index(drop=True), int(bad.sum())


def _normalise_target(frame: Any, position: int) -> None:
    """Integer-valued floats become integers; categories become plain objects; mixed objects become text."""
    import pandas as pd

    series = frame.iloc[:, position]
    if _is_datetime(series):
        raise QuickError(Reason.invalid_argument, 1, field="target", why="datetime_target")
    if isinstance(series.dtype, pd.CategoricalDtype):
        series = series.astype(object)
        frame.isetitem(position, series)
    if _is_float(series):
        values = np.asarray(series.to_numpy(dtype="float64"), dtype=np.float64)
        if len(values) and bool(np.all(values == np.floor(values))) and float(np.abs(values).max()) < 2.0**53:
            frame.isetitem(position, series.astype("int64"))
    elif _is_integer(series) and not pd.api.types.is_unsigned_integer_dtype(series.dtype):
        frame.isetitem(position, series.astype("int64"))
    elif series.dtype == object and len(series):
        kinds = {type(v) for v in series.unique()}
        if len(kinds) > 1:
            frame.isetitem(position, series.map(_label_text).astype(object))


def _decide_task(target: Any, request: QuickRequest) -> tuple[TaskKind, bool]:
    """(task, numeric_as_class) from the target's distribution; `--task` decides when it is not `auto`."""
    kind_text = not (_is_bool(target) or _is_number(target))
    n_distinct = int(target.nunique(dropna=True))
    integer_few = _is_integer(target) and n_distinct <= NUMERIC_AS_CLASS_MAX_DISTINCT
    if request.task == "regression":
        if kind_text or _is_bool(target):
            raise QuickError(Reason.invalid_argument, 1, field="task", why="target_not_numeric")
        return "regression", False
    classification = request.task == "classification" or kind_text or _is_bool(target) or integer_few
    if not classification:
        return "regression", False
    if n_distinct > MAX_CLASSES:
        raise QuickError(Reason.too_many_classes, n_classes=n_distinct, limit=MAX_CLASSES)
    if n_distinct <= 1:
        raise QuickError(Reason.single_class, n_classes=n_distinct)
    return ("binary" if n_distinct == 2 else "multiclass"), bool(integer_few)


# ----------------------------------------------------------------------------- datetimes


def _written_date_parts(text: Any) -> tuple[Any, Any, Any]:
    """The written (year, first, second) numbers of the leading full date of each cell (NaN: none).

    `2020-03-04` is (2020, 3, 4) and `04/03/2020` is (2020, 4, 3): the year is the 4-digit part and the other
    two are the month and the day in an order that is not decided here.
    """
    import pandas as pd

    ymd = text.str.extract(_YMD_START).apply(pd.to_numeric, errors="coerce")
    dmy = text.str.extract(_DMY_START).apply(pd.to_numeric, errors="coerce")
    return ymd[0].fillna(dmy[2]), ymd[1].fillna(dmy[0]), ymd[2].fillna(dmy[1])


def _datelike_mask(series: Any) -> np.ndarray[Any, Any]:
    """Cells that look like dates: they start with a digit, hold only digits and date punctuation, and start
    with a full written date (a 4-digit year and two separators). A time of day, a score, a fraction and an
    age bracket are not date-like."""
    text = series.astype(str)
    year, _, _ = _written_date_parts(text)
    like = text.str.fullmatch(_DATELIKE) & year.notna()
    return np.asarray((like & series.notna()).to_numpy(), dtype=bool)


def _matches_written_date(parsed: Any, text: Any) -> np.ndarray[Any, Any]:
    """True where the parsed day is the day the cell writes (within one day: a UTC offset moves it).

    This is what makes the parse independent of the run date: a library fills the parts a cell does not
    write from today's date; a cell whose parsed date is not the date it writes is not accepted.
    """
    import pandas as pd

    year, first, second = _written_date_parts(text)
    day = parsed.dt.tz_localize(None).dt.normalize()
    one_day = pd.Timedelta(days=1)
    ok = np.zeros(len(text), dtype=bool)
    for month, dom in ((first, second), (second, first)):
        written = pd.to_datetime(pd.DataFrame({"year": year, "month": month, "day": dom}), errors="coerce")
        ok |= np.asarray(((day - written).abs() <= one_day).to_numpy(), dtype=bool)
    return ok


def _datetime_strings(series: Any) -> tuple[str, Any]:
    """('datetime', parsed), ('unparsed', None) or ('plain', None) for a text column (design 18 5.4.1).

    Only cells with a full written date are parsed (`format="mixed"`, so `2020-01-02` and `2020-01-02
    10:00:00` in one column both parse), and a parse is kept only if it gives the written date.
    """
    import pandas as pd

    present = np.asarray(series.notna().to_numpy(), dtype=bool)
    n_present = int(present.sum())
    if n_present == 0:
        return "plain", None
    like = _datelike_mask(series)
    if like.sum() / n_present < DATELIKE_LOOKS_FRACTION:
        return "plain", None
    text = series.astype(str)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(text.where(like, None), errors="coerce", utc=True, format="mixed")
    ok = np.asarray(parsed.notna().to_numpy(), dtype=bool) & like
    ok &= _matches_written_date(parsed, text)
    if ok.sum() / n_present < DATETIME_PARSE_FRACTION:
        return "unparsed", None
    converted = parsed.where(ok).dt.tz_localize(None).astype("datetime64[ns]")
    return "datetime", converted


# ----------------------------------------------------------------------------- columns


class _Column:
    __slots__ = (
        "excluded_reason",
        "kind",
        "missing_rate",
        "n_unique",
        "position",
        "role",
        "time_missing_rate",
        "treatment",
    )

    def __init__(self, position: int) -> None:
        self.position = position
        self.role: str = "feature"
        self.treatment: Treatment = "none"
        self.excluded_reason: ExclusionReason | None = None
        self.kind: DtypeKind = "object"
        self.missing_rate = 0.0
        self.n_unique = 0
        self.time_missing_rate = 0.0  # a time column: missing or unparsed cells, after parsing


def _text_stats(series: Any, n_present: int, n_unique: int) -> tuple[bool, bool]:
    """(id_like, text_like) for a text column; for an integer column only id_like applies."""
    ratio = n_unique / n_present if n_present else 0.0
    id_like = ratio >= ID_UNIQUE_RATIO and n_unique > ID_MIN_DISTINCT
    text_like = False
    if ratio > TEXT_UNIQUE_RATIO:
        lengths = series.dropna().astype(str).str.len()
        text_like = bool(lengths.mean() > TEXT_MEAN_LENGTH) if len(lengths) else False
    return bool(id_like), text_like


def _decide_column(
    frame: Any,
    position: int,
    request: QuickRequest,
    name: str,
    is_time: bool,
    is_group: bool,
) -> _Column:
    """The role and, for a column that is not a feature, the first reason in the priority order."""
    column = _Column(position)
    series = frame.iloc[:, position]
    n = len(series)
    n_missing = int(series.isna().sum())
    n_present = n - n_missing
    column.missing_rate = n_missing / n if n else 0.0
    column.n_unique = int(series.nunique(dropna=True)) if n_present else 0
    column.kind = _dtype_kind(series)

    if is_time or is_group:
        column.role = "time" if is_time else "group"
        if is_time:
            _prepare_time_column(frame, position, column)
        column.excluded_reason = (
            ExclusionReason.user_excluded if name in request.exclude else ExclusionReason.split_key
        )
        return column

    if name in request.exclude:
        column.excluded_reason = ExclusionReason.user_excluded
        return column
    if column.missing_rate > HIGH_MISSING_RATE:
        column.excluded_reason = ExclusionReason.high_missing
        return column
    if column.n_unique <= 1:
        column.excluded_reason = ExclusionReason.constant
        return column

    stringy = column.kind == "object"
    status = "plain"
    if stringy:
        status, converted = _datetime_strings(series)
        if status == "datetime":
            frame.isetitem(position, converted)
            series = converted
            column.kind = "datetime"
            stringy = False
    elif column.kind == "datetime":
        frame.isetitem(position, _naive_utc(series))

    if stringy or _is_integer(series):
        id_like, text_like = _text_stats(series, n_present, column.n_unique)
        if id_like:
            column.excluded_reason = ExclusionReason.id_like
            return column
        if stringy and text_like:
            column.excluded_reason = ExclusionReason.text_like
            return column
    if stringy and status == "unparsed":
        column.excluded_reason = ExclusionReason.datetime_unparsed
        return column

    if column.kind == "bool":
        column.treatment = "boolean"
    elif column.kind == "datetime":
        column.treatment = "datetime"
    elif column.kind == "numeric":
        column.treatment = "numeric"
    else:
        column.treatment = (
            "categorical_onehot" if column.n_unique <= ONEHOT_MAX_DISTINCT else "categorical_ordinal"
        )
    return column


def _prepare_time_column(frame: Any, position: int, column: _Column) -> None:
    """The time column must be a datetime or a number: a text column must parse (design 18 section 5.4.1).

    More than 20% of the cells missing or unparsed after parsing is refused (`datetime_unparsed`,
    `why=time_missing_rate`): the rows without a time sort last and would fill the test set.
    """
    series = frame.iloc[:, position]
    shown = safe_column_name(frame.columns[position], position)
    unreadable = QuickError(Reason.datetime_unparsed, 1, why="unparsed", column=shown)
    if _is_datetime(series):
        frame.isetitem(position, _naive_utc(series))
    elif _is_number(series):
        pass
    elif column.kind == "object":
        status, converted = _datetime_strings(series)
        if status != "datetime":
            raise unreadable
        frame.isetitem(position, converted)
        column.kind = "datetime"
    else:
        raise unreadable
    after = frame.iloc[:, position]
    if int(after.notna().sum()) == 0:
        raise unreadable
    column.time_missing_rate = int(after.isna().sum()) / len(after)
    if column.time_missing_rate > TIME_MISSING_REFUSE:
        raise QuickError(
            Reason.datetime_unparsed,
            1,
            why="time_missing_rate",
            column=shown,
            missing_rate=round(column.time_missing_rate, 4),
            limit=TIME_MISSING_REFUSE,
        )


# ----------------------------------------------------------------------------- profile


def profile_frame(df: Any, request: QuickRequest, limits: Limits) -> tuple[ProfileResult, Any]:
    """The label-independent understanding of the loaded table (design 18 section 5.4), before the split.

    `df` is the stored frame (the used columns in file order; it is not modified). Returns the
    `ProfileResult` and the prepared frame: a copy with the rows whose target is missing dropped, the
    index reset, the target normalised (integer-valued floats are integers), parsed datetime columns as
    naive UTC `datetime64[ns]`, the other columns as read. Column positions in the result are positions in
    that frame, which has the same columns as `df`.

    Errors (`QuickError`): `column_not_found` (64), `too_few_rows`, `too_many_classes`, `single_class`,
    `metric_not_allowed` (1, the metric does not fit the task decided here), `datetime_unparsed` (1: the
    time column cannot be read as time, `why=unparsed`, or more than 20% of its cells are missing or
    unparsed, `why=time_missing_rate`), `invalid_argument` (1: a non-numeric target with `--task
    regression`, a datetime target), `no_model` (1, `why=no_features`: no column is left as a feature),
    `internal_error`. A time column with more than 5% of its cells missing is a warning (`many_missing`
    with `detail=time_column`). The roles and columns of the result are before `screen`: see
    `final_roles`.
    """
    try:
        return _profile(df, request, limits)
    except QuickError:
        raise
    except Exception as exc:  # noqa: BLE001 - library text can quote a cell; only the class name is shown
        raise _internal(exc) from None


def _profile(df: Any, request: QuickRequest, limits: Limits) -> tuple[ProfileResult, Any]:
    names = list(df.columns)
    for option, column in request.used_option_columns():
        # `text_column` (D07) was replaced by the embedding columns at intake: it is not in the stored frame
        if option not in ("exclude", "text_column") and column not in names:
            raise QuickError(Reason.column_not_found, option=option)
    n_in = len(df)
    frame, n_dropped = _drop_missing_target(df, request.target)
    n = len(frame)
    if n < limits.min_rows:
        raise QuickError(Reason.too_few_rows, n_rows=n, min_rows=limits.min_rows)
    target_position = names.index(request.target)
    _normalise_target(frame, target_position)
    target = frame.iloc[:, target_position]
    task, numeric_as_class = _decide_task(target, request)
    if request.task in ("auto", "classification"):
        check_metric_allowed(task, request.metric, decided=True)

    class_counts: tuple[ClassCount, ...] = ()
    positive_label: str | None = None
    min_class_share: float | None = None
    if task != "regression":
        classes, counts = _classes_in_count_order(target)
        labels = safe_class_labels([_label_text(c) for c in classes])
        class_counts = tuple(ClassCount(label=lab, count=c) for lab, c in zip(labels, counts, strict=True))
        min_class_share = min(counts) / n
        if task == "binary":
            positive = positive_value(target)
            positive_label = labels[classes.index(positive)]

    columns: list[_Column] = []
    for position, name in enumerate(names):
        if position == target_position:
            continue
        is_time = request.time_column is not None and name == request.time_column
        is_group = request.group_column is not None and name == request.group_column
        columns.append(_decide_column(frame, position, request, str(name), is_time, is_group))
    by_position = {c.position: c for c in columns}

    def ref(position: int) -> ColumnRef:
        return ColumnRef(position=position, name=safe_column_name(names[position], position))

    kept = [c for c in columns if c.excluded_reason is None]
    if not kept:
        raise QuickError(Reason.no_model, 1, why="no_features")
    excluded = tuple(
        ExcludedColumn(position=c.position, name=ref(c.position).name, reason=c.excluded_reason)
        for c in columns
        if c.excluded_reason is not None
    )
    time_ref = group_ref = None
    for c in columns:
        if c.role == "time":
            time_ref = ref(c.position)
        elif c.role == "group":
            group_ref = ref(c.position)
    roles = ColumnRoles(
        target=ref(target_position),
        time_column=time_ref,
        group_column=group_ref,
        features=tuple(ref(c.position) for c in kept),
        excluded=excluded,
    )

    decisions: list[ColumnDecision] = []
    target_col = ColumnDecision(
        position=target_position,
        name=ref(target_position).name,
        role="target",
        dtype_kind=_dtype_kind(target),
        missing_rate=0.0,
        n_unique=int(target.nunique(dropna=True)),
    )
    for position in range(len(names)):
        if position == target_position:
            decisions.append(target_col)
            continue
        c = by_position[position]
        decisions.append(
            ColumnDecision(
                position=position,
                name=ref(position).name,
                role="excluded" if c.excluded_reason and c.role == "feature" else cast("Any", c.role),
                treatment=c.treatment,
                excluded_reason=c.excluded_reason,
                dtype_kind=c.kind,
                missing_rate=c.missing_rate,
                n_unique=c.n_unique,
            )
        )

    duplicate_rate = 0.0
    n_duplicates = 0
    if kept:
        hashes = row_hashes(frame, [c.position for c in kept] + [target_position], request.seed)
        n_duplicates = n - int(np.unique(hashes).size)
        duplicate_rate = n_duplicates / n

    warns: list[StepWarning] = []
    if n < limits.warn_rows:
        warns.append(StepWarning(code=WarningCode.small_data))
    if numeric_as_class:
        warns.append(StepWarning(code=WarningCode.numeric_as_class))
    if min_class_share is not None and min_class_share < CLASS_IMBALANCE_RATIO:
        warns.append(StepWarning(code=WarningCode.class_imbalance))
    if duplicate_rate >= DUPLICATE_ROW_RATE:
        warns.append(StepWarning(code=WarningCode.duplicate_rows, count=n_duplicates))
    many_missing = sum(1 for c in kept if c.missing_rate > MANY_MISSING_RATE)
    if many_missing:
        warns.append(StepWarning(code=WarningCode.many_missing, count=many_missing))
    for c in columns:
        if c.role == "time" and c.time_missing_rate > TIME_MISSING_WARN:
            # the time column is not a feature: its own warning (the feature count stays about features)
            warns.append(StepWarning(code=WarningCode.many_missing, detail="time_column"))

    result = ProfileResult(
        n_rows_in=n_in,
        n_rows=n,
        target_missing_dropped=n_dropped,
        task=task,
        positive_label=positive_label,
        class_counts=class_counts,
        roles=roles,
        columns=tuple(decisions),
        duplicate_row_rate=duplicate_rate,
        warnings=tuple(warns),
    )
    return result, frame


# ----------------------------------------------------------------------------- screen


def apply_screen(roles: ColumnRoles, screened: ScreenResult) -> ColumnRoles:
    """The roles after `screen`: the `target_reproduction` columns leave `features` and join `excluded`."""
    gone = {c.position for c in screened.target_reproduction}
    return roles.model_copy(
        update={
            "features": tuple(f for f in roles.features if f.position not in gone),
            "excluded": tuple(
                sorted((*roles.excluded, *screened.target_reproduction), key=lambda e: e.position)
            ),
        }
    )


def final_roles(profile_result: ProfileResult, screen_result: ScreenResult) -> ColumnRoles:
    """The roles every later step uses: the profile's roles after `screen` took the target-reproducing columns
    out of the features. `ProfileResult.roles` and `ProfileResult.columns` are before the screen."""
    return apply_screen(profile_result.roles, screen_result)


class _ScreenContext:
    """What every column's check shares: the train target in several forms and the probe split."""

    def __init__(self, frame: Any, roles: ColumnRoles, task: TaskKind, seed: int) -> None:
        import pandas as pd

        self.task = task
        self.target = frame.iloc[:, roles.target.position]
        self.target_numeric = _numeric_view(self.target)
        codes, uniques = pd.factorize(self.target)
        self.target_codes = np.asarray(codes, dtype=np.int64)
        self.n_target_values = max(len(uniques), 1)
        n = len(self.target)
        order = np.argsort(feature_u(frame, roles, seed), kind="stable")[:PROBE_MAX_ROWS]
        n_fit = (len(order) * PROBE_FIT_PARTS) // (PROBE_FIT_PARTS + PROBE_SCORE_PARTS)
        self.fit_index = order[:n_fit]
        self.score_index = order[n_fit:]
        self.seed = seed
        self.n = n
        self.positive_mask: np.ndarray[Any, Any] | None = None
        if task == "binary":
            # AP is measured for the minority class of TRAIN, whichever class `ProfileResult.positive_label`
            # names (that one is decided on all rows): with a majority positive class the prior AP is high and
            # a perfect leak could never be told from it. This is a probe, not a metric.
            minority = _classes_in_count_order(self.target)[0][-1]
            self.positive_mask = np.asarray((self.target == minority).to_numpy(), dtype=bool)


def _equals_target(x: Any, y: Any) -> bool:
    x_num, y_num = _numeric_view(x), _numeric_view(y)
    if x_num is not None and y_num is not None and not _is_datetime(x):
        return bool(np.array_equal(x_num, y_num))
    if _is_datetime(x) or _is_datetime(y):
        return False
    return bool(np.array_equal(x.astype(str).to_numpy(), y.astype(str).to_numpy()))


def _monotone_with_target(x_num: np.ndarray[Any, Any] | None, y_num: np.ndarray[Any, Any] | None) -> bool:
    import pandas as pd

    if x_num is None or y_num is None or len(x_num) < 3:
        return False
    corr = pd.Series(x_num).rank().corr(pd.Series(y_num).rank())
    return bool(np.isfinite(corr) and abs(float(corr)) >= SPEARMAN_MIN)


def _determines_target(x: Any, y_codes: np.ndarray[Any, Any], n_y: int) -> bool:
    """A low-cardinality column whose every value has one target value (rows with a missing cell skipped)."""
    import pandas as pd

    n_present = len(x)
    xc, uniques = pd.factorize(x)
    n_x = len(uniques)
    if n_present == 0 or n_x / n_present >= LOW_CARDINALITY_RATIO:
        return False
    pairs = np.unique(np.asarray(xc, dtype=np.int64) * n_y + y_codes)
    return bool(pairs.size == n_x)


def _reproduces_target(series: Any, ctx: _ScreenContext) -> bool:
    present = np.asarray(series.notna().to_numpy(), dtype=bool)
    if not bool(present.any()):
        return False
    x = series[present]
    y = ctx.target[present]
    if _equals_target(x, y):
        return True
    x_num = _numeric_view(x)
    y_num = None if ctx.target_numeric is None else ctx.target_numeric[present]
    if _monotone_with_target(x_num, y_num):
        return True
    return _determines_target(x, ctx.target_codes[present], ctx.n_target_values)


def _probe_values(series: Any, ctx: _ScreenContext) -> np.ndarray[Any, Any]:
    """The column as one float feature for the probe tree (no fit statistic comes from the scored part)."""
    import pandas as pd

    numeric = _numeric_view(series)
    if numeric is not None:
        # a missing cell and an infinity are both "no usable number": they get the fill value (below every
        # finite value of the fit part); the result is clipped because the tree reads float32 and a larger
        # magnitude would overflow it
        finite = np.isfinite(numeric)
        fit_values = numeric[ctx.fit_index]
        fit_values = fit_values[np.isfinite(fit_values)]
        fill = (float(fit_values.min()) - 1.0) if len(fit_values) else 0.0
        out = np.clip(np.where(finite, numeric, fill), -PROBE_CLIP, PROBE_CLIP)
        return np.asarray(
            np.nan_to_num(out, nan=0.0, posinf=PROBE_CLIP, neginf=-PROBE_CLIP), dtype=np.float64
        )
    codes, uniques = pd.factorize(series)
    codes = np.asarray(codes, dtype=np.int64)
    in_fit = codes[ctx.fit_index]
    in_fit = in_fit[in_fit >= 0]
    counts = np.bincount(in_fit, minlength=len(uniques))
    rank_order = np.argsort(-counts, kind="stable")
    rank = np.full(len(uniques), -1.0)
    kept = rank_order[counts[rank_order] > 0]
    rank[kept] = np.arange(len(kept), dtype=np.float64)
    out = np.where(codes >= 0, rank[np.maximum(codes, 0)], -1.0)
    return np.asarray(out, dtype=np.float64)


def _leak_suspect(series: Any, ctx: _ScreenContext) -> bool:
    """One shallow tree on this column alone: fit on the first part of train (hash order), score the last."""
    from sklearn.metrics import average_precision_score, r2_score
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    fit, score = ctx.fit_index, ctx.score_index
    if len(score) < PROBE_MIN_SCORE_ROWS or len(fit) == 0:
        return False
    values = _probe_values(series, ctx)
    x_fit, x_score = values[fit].reshape(-1, 1), values[score].reshape(-1, 1)
    depth, leaf, seed = PROBE_TREE_DEPTH, PROBE_MIN_LEAF, ctx.seed
    if ctx.task == "regression":
        if ctx.target_numeric is None:
            return False
        y_fit, y_score = ctx.target_numeric[fit], ctx.target_numeric[score]
        if float(np.var(y_score)) == 0.0:
            return False
        reg = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf, random_state=seed)
        reg.fit(x_fit, y_fit)
        return bool(r2_score(y_score, reg.predict(x_score)) >= LEAK_R2)
    if ctx.task == "binary":
        assert ctx.positive_mask is not None
        y_fit, y_score = ctx.positive_mask[fit].astype(int), ctx.positive_mask[score].astype(int)
        positives = int(y_score.sum())
        if min(positives, len(y_score) - positives) < PROBE_MIN_CLASS_IN_SCORE:
            return False
        clf = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=seed)
        clf.fit(x_fit, y_fit)
        proba = clf.predict_proba(x_score)
        scores = proba[:, list(clf.classes_).index(1)] if 1 in clf.classes_ else np.zeros(len(y_score))
        ap = float(average_precision_score(y_score, scores))
        prior = positives / len(y_score)
        return ap >= LEAK_AP and ap >= prior + LEAK_AP_OVER_PRIOR - 1e-12
    y_fit, y_score = ctx.target_codes[fit], ctx.target_codes[score]
    multi = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=seed)
    multi.fit(x_fit, y_fit)
    accuracy = float(np.mean(multi.predict(x_score) == y_score))
    majority = int(np.bincount(y_fit).argmax())
    dummy = float(np.mean(y_score == majority))
    return accuracy >= LEAK_ACCURACY and accuracy >= dummy + LEAK_ACCURACY_OVER_DUMMY - 1e-12


def screen(
    frame: Any,
    assignment: Any,
    roles: ColumnRoles,
    request: QuickRequest,
    profile_result: ProfileResult,
    before_check: Callable[[], None] | None = None,
    *,
    budget_seconds: float | None = None,
    clock: Callable[[], float] = time.monotonic,
) -> ScreenResult:
    """The label-dependent checks on the TRAIN rows (design 18 section 5.6).

    `frame` is the FULL prepared frame (the second value of `profile_frame`) and `assignment` is the array
    `make_split` returned for it (one of 'train', 'valid', 'test' per row, in the frame's row order).
    `screen` slices the train rows itself: the target and the values of valid and test are never read.
    Each column in `roles.features` is checked for `target_reproduction` (it leaves the features;
    `final_roles` / `apply_screen` apply that to the roles) and, if it stays, for `leak_suspect` (a warning;
    it stays). The AP probe of a binary target is oriented by the minority class of train, which is not
    always `ProfileResult.positive_label` (decided on all rows): the probe is not a metric.

    `before_check` is called before each column (the kill switch): an exception from it stops the screen
    and propagates. The time budget is `budget_seconds`, by default 20% of `--minutes`; when it is reached
    the remaining columns are not checked, `time_cut` is true and `screen_time_cut` is warned. A frame and an
    assignment of different lengths is an internal error (a caller bug), never a silent mis-slice.
    """
    rows = np.asarray(assignment)
    if rows.ndim != 1 or len(rows) != len(frame):
        raise QuickError(Reason.internal_error, why="assignment_length")
    train_df = frame.iloc[np.flatnonzero(rows == "train")].reset_index(drop=True)
    budget = SCREEN_TIME_FRACTION * request.minutes * 60.0 if budget_seconds is None else budget_seconds
    started = clock()
    try:
        ctx = _ScreenContext(train_df, roles, profile_result.task, request.seed)
    except QuickError:
        raise
    except Exception as exc:  # noqa: BLE001 - library text can quote a cell; only the class name is shown
        raise _internal(exc) from None
    reproduced: list[ExcludedColumn] = []
    suspects: list[ColumnRef] = []
    checked = 0
    time_cut = False
    for feature in roles.features:
        if before_check is not None:
            before_check()
        if clock() - started >= budget:
            time_cut = True
            break
        try:
            series = train_df.iloc[:, feature.position]
            if not bool(series.notna().any()):
                continue  # an all-missing column is not checked (and not counted)
            checked += 1
            if _reproduces_target(series, ctx):
                reproduced.append(
                    ExcludedColumn(
                        position=feature.position,
                        name=feature.name,
                        reason=ExclusionReason.target_reproduction,
                    )
                )
            elif _leak_suspect(series, ctx):
                suspects.append(feature)
        except QuickError:
            raise
        except Exception as exc:  # noqa: BLE001 - library text can quote a cell; only the class name is shown
            raise _internal(exc) from None
    warns: list[StepWarning] = []
    if suspects:
        warns.append(StepWarning(code=WarningCode.leak_suspect, count=len(suspects)))
    if time_cut:
        warns.append(StepWarning(code=WarningCode.screen_time_cut))
    return ScreenResult(
        columns_checked=checked,
        target_reproduction=tuple(reproduced),
        leak_suspects=tuple(suspects),
        time_cut=time_cut,
        warnings=tuple(warns),
    )
