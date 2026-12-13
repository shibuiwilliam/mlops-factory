"""The validated request of `factory quick run` (design 18 section 3.2) and the metric table (section 6.1).

`QuickRequest` checks shapes: types, ranges, and the combinations that can be decided without the data
(`--time-column` with `--group-column`, the target among the excluded or split columns). It does not
check that a column exists (that needs the header, `intake.validate_columns`) or that a metric fits the
task decided from the data (`check_metric_allowed`): the order of the checks decides the exit code
(section 3.7), so the caller runs them in that order.

A refusal is a `QuickError` whose detail names an option, never a value: pydantic's own error text
(which echoes the input) is not forwarded.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    StrictStr,
    ValidationError,
    field_validator,
    model_validator,
)

from mlops_factory.canonical import digest_json
from mlops_factory.quick.errors import QuickError, Reason
from mlops_factory.quick.ids import RUN_ID_RE
from mlops_factory.quick.limits import (
    MAX_MINUTES_ANY_PROFILE,
    MINUTES_DEFAULT,
    MINUTES_MIN,
    TRIALS_DEFAULT,
    TRIALS_MAX,
    TRIALS_MIN,
    Limits,
    limits_for,
)
from mlops_factory.quick.results import TaskKind

TaskArg = Literal["auto", "classification", "regression"]
ProfileName = Literal["lite", "standard", "extended"]
SEED_DEFAULT = 42
# D06: `--asset hf:<id>`; the same shape as `data.hf.parse_asset_ref` (checked again when it is resolved)
ASSET_REF_RE = re.compile(r"hf:[a-z0-9][a-z0-9_-]{0,63}")
# D07: `--encoder hf:<id>` (a fetched model of the same allow-list) with `--text-column`
ENCODER_REF_RE = ASSET_REF_RE

# design 18 section 6.1: the first metric of each task is its default primary metric
METRICS_BY_TASK: dict[str, tuple[str, ...]] = {
    "binary": ("average_precision", "roc_auc", "f1", "log_loss", "accuracy"),
    "multiclass": ("macro_f1", "accuracy", "log_loss"),
    "regression": ("mae", "rmse", "r2"),
}
LOWER_IS_BETTER: frozenset[str] = frozenset({"log_loss", "mae", "rmse"})


def default_metric(task: TaskKind) -> str:
    return METRICS_BY_TASK[task][0]


def metric_direction(metric: str) -> Literal["minimize", "maximize"]:
    return "minimize" if metric in LOWER_IS_BETTER else "maximize"


def allowed_metrics(task: str) -> frozenset[str]:
    """The metrics `--metric` may name for a task argument or a decided task.

    `classification` (binary or multiclass not yet known) allows the metrics of either; `auto` allows the
    metrics of any task (the exact task is checked once it is decided).
    """
    if task in METRICS_BY_TASK:
        return frozenset(METRICS_BY_TASK[task])
    if task == "classification":
        return frozenset(METRICS_BY_TASK["binary"]) | frozenset(METRICS_BY_TASK["multiclass"])
    if task == "auto":
        every: frozenset[str] = frozenset().union(*METRICS_BY_TASK.values())
        return every
    raise ValueError("unknown task")


def check_metric_allowed(task: str, metric: str | None, *, decided: bool = False) -> None:
    """`--metric` against a task argument (exit 64, before the run is created) or against the task decided
    from the data (`decided=True`: exit 1, the run is kept as `failed`)."""
    if metric is None or metric in allowed_metrics(task):
        return
    raise QuickError(
        Reason.metric_not_allowed,
        1 if decided else 64,
        task=task,
        allowed=sorted(allowed_metrics(task)),
    )


class QuickRequest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    # exactly one of `data` (a file path) and `asset` (`hf:<id>`, a fetched allow-listed dataset; D06)
    data: StrictStr | None = Field(default=None, min_length=1, max_length=4096)
    asset: StrictStr | None = Field(default=None, min_length=1, max_length=80)
    target: StrictStr = Field(min_length=1, max_length=1000)
    task: TaskArg = "auto"
    time_column: StrictStr | None = Field(default=None, min_length=1, max_length=1000)
    group_column: StrictStr | None = Field(default=None, min_length=1, max_length=1000)
    # D07: a text column embedded by a fixed, fetched encoder (both or neither)
    text_column: StrictStr | None = Field(default=None, min_length=1, max_length=1000)
    encoder: StrictStr | None = Field(default=None, min_length=1, max_length=80)
    exclude: tuple[StrictStr, ...] = ()
    metric: StrictStr | None = Field(default=None, min_length=1, max_length=64)
    trials: StrictInt = Field(default=TRIALS_DEFAULT, ge=TRIALS_MIN, le=TRIALS_MAX)
    minutes: StrictInt = Field(default=MINUTES_DEFAULT, ge=MINUTES_MIN, le=MAX_MINUTES_ANY_PROFILE)
    seed: StrictInt = Field(default=SEED_DEFAULT, ge=0, le=2**32 - 1)
    profile: ProfileName = "lite"

    def __init__(self, **data: Any) -> None:
        try:
            super().__init__(**data)
        except ValidationError as exc:
            fields = sorted({str(e["loc"][0]) if e["loc"] else "request" for e in exc.errors()})
            raise QuickError(Reason.invalid_argument, fields=fields) from None

    @field_validator("data")
    @classmethod
    def _no_nul(cls, value: str | None) -> str | None:
        if value is not None and "\0" in value:
            raise ValueError("a path cannot contain a NUL byte")
        return value

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> QuickRequest:
        return cls(**dict(data))

    @model_validator(mode="after")
    def _combination(self) -> QuickRequest:
        if (self.data is None) == (self.asset is None):
            raise QuickError(
                Reason.invalid_argument,
                fields=["asset", "data"],
                why="exclusive" if self.data is not None else "required",
            )
        if self.asset is not None and not ASSET_REF_RE.fullmatch(self.asset):
            raise QuickError(Reason.invalid_argument, field="asset", why="bad_ref")
        if self.time_column is not None and self.group_column is not None:
            raise QuickError(Reason.time_group_conflict)
        for option, column in (
            ("time_column", self.time_column),
            ("group_column", self.group_column),
            ("text_column", self.text_column),
        ):
            if column is not None and column == self.target:
                raise QuickError(Reason.invalid_argument, field=option, why="same_as_target")
        if self.target in self.exclude:
            raise QuickError(Reason.invalid_argument, field="exclude", why="contains_target")
        self._check_text_options()
        return self

    def _check_text_options(self) -> None:
        """`--text-column` and `--encoder` come together; the text column is not a column that splits or is
        dropped (it is embedded), and the encoder is an `hf:<id>` reference."""
        if (self.text_column is None) != (self.encoder is None):
            raise QuickError(
                Reason.invalid_argument,
                fields=["encoder", "text_column"],
                why="together",
            )
        if self.text_column is None or self.encoder is None:
            return
        if not ENCODER_REF_RE.fullmatch(self.encoder):
            raise QuickError(Reason.invalid_argument, field="encoder", why="bad_ref")
        if self.text_column in (self.time_column, self.group_column):
            raise QuickError(Reason.invalid_argument, field="text_column", why="split_column")
        if self.text_column in self.exclude:
            raise QuickError(Reason.invalid_argument, field="text_column", why="excluded")

    def stored(self) -> dict[str, Any]:
        """The JSON form written to `request.json` and digested. `asset`, `text_column` and `encoder` are left
        out when they are not given, so that the digest of a request made without them is the one it had
        before they existed."""
        doc = self.model_dump(mode="json")
        for key in ("asset", "text_column", "encoder"):
            if doc.get(key) is None:
                doc.pop(key, None)
        return doc

    def digest(self) -> str:
        return digest_json(self.stored())

    def used_option_columns(self) -> tuple[tuple[str, str], ...]:
        """(option, column) for every column the request names, in the order the checks report them."""
        out: list[tuple[str, str]] = [("target", self.target)]
        if self.time_column is not None:
            out.append(("time_column", self.time_column))
        if self.group_column is not None:
            out.append(("group_column", self.group_column))
        if self.text_column is not None:
            out.append(("text_column", self.text_column))
        out.extend(("exclude", c) for c in self.exclude)
        return tuple(out)


class ResumeRequest(BaseModel):
    """`--resume <run_id>`: only the run id (it cannot be combined with other options)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str

    def __init__(self, **data: Any) -> None:
        try:
            super().__init__(**data)
        except ValidationError:
            raise QuickError(Reason.run_not_found) from None

    @model_validator(mode="after")
    def _shape(self) -> ResumeRequest:
        if not RUN_ID_RE.fullmatch(self.run_id):
            raise QuickError(Reason.run_not_found, why="bad_run_id")
        return self


def validate_for_profile(request: QuickRequest, profile: str | None = None) -> Limits:
    """The limits of the request's profile (or of `profile`); `--minutes` must fit `max_request_minutes`."""
    limits = limits_for(profile if profile is not None else request.profile)
    if request.minutes > limits.max_request_minutes:
        raise QuickError(
            Reason.invalid_argument,
            field="minutes",
            why="over_profile_limit",
            limit=limits.max_request_minutes,
            profile=limits.profile,
        )
    return limits
