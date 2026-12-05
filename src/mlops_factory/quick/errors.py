"""Reason codes, exit codes and the redaction rules of Quick modeling (design 18 sections 3.5, 5.12, 9.4).

Nothing that can carry a data value leaves through an error: a `QuickError` has a reason code, an exit
code and a *safe* detail (counts, limits, option names, column names that pass the safe-name rule). A
detail string that does not pass the rule is replaced, never echoed. Exceptions raised by pandas,
pyarrow, pydantic or sqlite are never forwarded: callers catch them and raise a `QuickError` with
`from None`, so that neither the message nor a chained traceback can show a cell.
"""

from __future__ import annotations

import math
import numbers
import re
from collections.abc import Mapping, Sequence
from enum import StrEnum

EXIT_OK = 0
EXIT_FAIL = 1
EXIT_ROOT = 3
EXIT_USAGE = 64
EXIT_BUSY = 73
EXIT_STOPPED = 75
EXIT_CODES: frozenset[int] = frozenset({EXIT_OK, EXIT_FAIL, EXIT_ROOT, EXIT_USAGE, EXIT_BUSY, EXIT_STOPPED})
_ERROR_EXIT_CODES: frozenset[int] = EXIT_CODES - {EXIT_OK}


class Reason(StrEnum):
    """Reasons that end or refuse a run (design 18 section 5.12 plus the codes the CLI needs)."""

    # input refusals (exit 1)
    path_refused = "path_refused"
    header_missing = "header_missing"
    too_few_rows = "too_few_rows"
    too_large_for_profile = "too_large_for_profile"
    storage_cap_reached = "storage_cap_reached"
    encoding_unreadable = "encoding_unreadable"
    unreadable_file = "unreadable_file"  # any other read failure; the library's text is never shown
    datetime_unparsed = "datetime_unparsed"  # --time-column cannot be read as dates (design 18 section 5.4.1)
    too_many_classes = "too_many_classes"
    single_class = "single_class"
    split_too_small = "split_too_small"
    class_too_small = "class_too_small"
    group_split_unbalanced = "group_split_unbalanced"
    split_invariant_violated = "split_invariant_violated"
    no_model = "no_model"
    test_already_used = "test_already_used"
    run_corrupt = "run_corrupt"
    code_changed = "code_changed"
    not_resumable = "not_resumable"
    kill_switch_unknown = "kill_switch_unknown"
    internal_error = "internal_error"
    # usage errors (exit 64; metric_not_allowed is 1 when found after the task is decided)
    column_not_found = "column_not_found"
    metric_not_allowed = "metric_not_allowed"
    time_group_conflict = "time_group_conflict"
    resume_with_args = "resume_with_args"
    run_not_found = "run_not_found"
    invalid_argument = "invalid_argument"  # a type, a range or a combination the request model refuses
    # resource contention and stop
    lease_busy = "lease_busy"  # another training holds the lease (exit 73)
    kill_switch_set = "kill_switch_set"  # exit 75, state `stopped`


class ExclusionReason(StrEnum):
    """Why a column is not a feature, in priority order (design 18 section 5.4; first match wins)."""

    user_excluded = "user_excluded"
    split_key = "split_key"
    high_missing = "high_missing"
    constant = "constant"
    id_like = "id_like"
    text_like = "text_like"
    datetime_unparsed = "datetime_unparsed"
    target_reproduction = "target_reproduction"  # decided by screen (section 5.6)


EXCLUSION_PRIORITY: tuple[ExclusionReason, ...] = (
    ExclusionReason.user_excluded,
    ExclusionReason.split_key,
    ExclusionReason.high_missing,
    ExclusionReason.constant,
    ExclusionReason.id_like,
    ExclusionReason.text_like,
    ExclusionReason.datetime_unparsed,
)


class WarningCode(StrEnum):
    """Warnings that never stop a run (design 18 section 5.12). The columns stay unless stated."""

    leak_suspect = "leak_suspect"
    class_imbalance = "class_imbalance"
    small_data = "small_data"
    duplicate_rows = "duplicate_rows"
    numeric_as_class = "numeric_as_class"
    many_missing = "many_missing"
    screen_time_cut = "screen_time_cut"
    booster_unavailable = "booster_unavailable"
    # V05: a family behind another gate (a plugin's allow-list entry, ...) that this process cannot use; the
    # detail is "<family> <reason code>" (`families.UNAVAILABLE_REASONS`). The boosters keep their own code.
    family_unavailable = "family_unavailable"
    family_skipped_budget = "family_skipped_budget"
    trial_failed = "trial_failed"
    family_failed = "family_failed"
    no_trials_completed = "no_trials_completed"


DEFAULT_EXIT: dict[Reason, int] = {
    Reason.path_refused: EXIT_FAIL,
    Reason.header_missing: EXIT_FAIL,
    Reason.too_few_rows: EXIT_FAIL,
    Reason.too_large_for_profile: EXIT_FAIL,
    Reason.storage_cap_reached: EXIT_FAIL,
    Reason.encoding_unreadable: EXIT_FAIL,
    Reason.unreadable_file: EXIT_FAIL,
    Reason.datetime_unparsed: EXIT_FAIL,
    Reason.too_many_classes: EXIT_FAIL,
    Reason.single_class: EXIT_FAIL,
    Reason.split_too_small: EXIT_FAIL,
    Reason.class_too_small: EXIT_FAIL,
    Reason.group_split_unbalanced: EXIT_FAIL,
    Reason.split_invariant_violated: EXIT_FAIL,
    Reason.no_model: EXIT_FAIL,
    Reason.test_already_used: EXIT_FAIL,
    Reason.run_corrupt: EXIT_FAIL,
    Reason.code_changed: EXIT_FAIL,
    Reason.not_resumable: EXIT_FAIL,
    Reason.kill_switch_unknown: EXIT_FAIL,
    Reason.internal_error: EXIT_FAIL,
    Reason.column_not_found: EXIT_USAGE,
    Reason.metric_not_allowed: EXIT_USAGE,
    Reason.time_group_conflict: EXIT_USAGE,
    Reason.resume_with_args: EXIT_USAGE,
    Reason.run_not_found: EXIT_USAGE,
    Reason.invalid_argument: EXIT_USAGE,
    Reason.lease_busy: EXIT_BUSY,
    Reason.kill_switch_set: EXIT_STOPPED,
}

SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_.\- ]{1,80}$")
SAFE_LABEL_RE = re.compile(r"^[A-Za-z0-9_.\- ]+$")
MAX_PUBLISHED_CLASSES = 20
MAX_LABEL_CHARS = 40
_REDACTED = "<redacted>"


def safe_column_name(name: object, index: int) -> str:
    """The column name as it may be shown, or `col_<index>`.

    A name is shown only when it matches `^[A-Za-z0-9_.\\- ]{1,80}$` (design 18 section 9.4); anything
    else (control characters, quotes, markup, a long text, a non-string) is replaced. `index` is the
    zero-based position of the column in the list of columns the caller is naming (the header at intake,
    the stored frame afterwards), so the replacement is deterministic and carries no part of the name.
    A column that is literally called `col_3` can collide with the replacement of another column; the
    position is what identifies a column in every stored result.
    """
    if isinstance(name, str) and SAFE_NAME_RE.fullmatch(name):
        return name
    return f"col_{index}"


def safe_column_names(names: Sequence[object]) -> list[str]:
    return [safe_column_name(n, i) for i, n in enumerate(names)]


def _label_text(label: object) -> str | None:
    """The text a label would be shown as: a string, or a plain number / bool (0 -> '0', 1.5 -> '1.5').

    Any other object (its `str()` is not under this module's control) has no text and is replaced.
    """
    if isinstance(label, str):
        return label
    if isinstance(label, bool | numbers.Integral):
        return str(label)
    if isinstance(label, numbers.Real):
        return str(float(label)) if math.isfinite(float(label)) else None
    return None


def safe_class_labels(labels_in_count_order: Sequence[object]) -> list[str]:
    """Class labels as they may be shown with their counts (design 18 section 5.4.2).

    With more than 20 classes every label is replaced by `class_<k>` (k = rank by count). Otherwise a
    label is shown only if its text is at most 40 characters and matches `^[A-Za-z0-9_.\\- ]+$`; a label
    that fails is replaced alone (reading of the rule: the label condition applies per label). A number
    or a bool is shown through its `str()` (so the integer labels 0 and 1 are `0` and `1`); any other
    non-string is replaced.
    """
    if len(labels_in_count_order) > MAX_PUBLISHED_CLASSES:
        return [f"class_{k}" for k in range(len(labels_in_count_order))]
    out: list[str] = []
    for k, label in enumerate(labels_in_count_order):
        text = _label_text(label)
        ok = text is not None and len(text) <= MAX_LABEL_CHARS and SAFE_LABEL_RE.fullmatch(text)
        out.append(text if ok and text is not None else f"class_{k}")
    return out


def _safe_scalar(value: object) -> object:
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str):
        return value if SAFE_NAME_RE.fullmatch(value) else _REDACTED
    return _REDACTED


def _safe_detail(detail: Mapping[str, object]) -> dict[str, object]:
    out: dict[str, object] = {}
    for key, value in detail.items():
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,40}", key):
            continue
        if isinstance(value, list | tuple):
            out[key] = [_safe_scalar(v) for v in value[:50]]
        else:
            out[key] = _safe_scalar(value)
    return out


class QuickError(Exception):
    """A refusal or stop with a reason code, an exit code and a safe detail.

    `exit_code` (positional or keyword) defaults to the reason's exit code (`DEFAULT_EXIT`); an explicit
    value must be one of 1, 3, 64, 73, 75 (`metric_not_allowed` is 64 before the task is decided and 1
    after). The detail
    keeps only counts, flags and strings that pass the safe-name rule; any other string becomes
    `<redacted>`. `run_id` and `run_created` are set by the start helper (guard.py) when it knows them.
    """

    def __init__(self, reason: Reason | str, /, exit_code: int | None = None, **detail: object) -> None:
        self.reason: Reason = Reason(reason)
        code = DEFAULT_EXIT[self.reason] if exit_code is None else exit_code
        if code not in _ERROR_EXIT_CODES:
            raise ValueError(f"exit code {code!r} is not a failure exit code of factory quick")
        self.exit_code: int = code
        self.detail: dict[str, object] = _safe_detail(detail)
        self.run_id: str | None = None
        self.run_created: bool = False
        super().__init__(self.reason.value)

    def __str__(self) -> str:
        parts = " ".join(f"{k}={v}" for k, v in sorted(self.detail.items()))
        return f"{self.reason.value} {parts}".strip()

    def __repr__(self) -> str:
        return f"QuickError({self.reason.value!r}, {self.exit_code}, detail={self.detail!r})"

    def as_dict(self) -> dict[str, object]:
        return {"reason": self.reason.value, "exit_code": self.exit_code, "detail": dict(self.detail)}
