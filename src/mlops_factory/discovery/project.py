"""The project of a decided option as `project.json` (ADR-0088 decision 5, stage 5: `discover scaffold`).

`scaffold` turns the option a PERSON chose (`decision.json`, A09) into a project for ONE template. The
templates are `tabular` (the quick pipeline of design 18, dev evaluation only; option kind `ml_tabular`) and
`ranking` (A11: next-item recommendation from a user-item-time table, see `ranking`; option kind
`ml_recommendation`). `TEMPLATE_KINDS` maps a template to the option kinds it can carry, so a further template
is one more entry and a module, not a change of this document. A search idea (`ml_search`) is carried by no
template: `support_of` says `not_supported` and `scaffold` refuses it.

What `scaffold` refuses, each with its own reason and before anything is written:

- no decision, a stale one, or one without the person's authorization in the approval audit
  (`gate.require_decision_for`: `decision_missing`, `decision_stale`, `decision_invalid`);
- an option that is not an ML option (`option_not_ml`: do-nothing, non-ML, collect-data-first), a search idea
  that the tool does not support (`option_not_supported`), another template's option (`template_mismatch`);
- a table that is not the one that was profiled (`data_not_profiled`: the SHA-256 of the bytes differs from
  the profile's), a column that is not in the table (`column_not_found`, names the option, never the column)
  or that the profile says cannot play its role (`column_unsuitable`: an identifier, a constant or a mostly
  missing target, a task the target's type cannot have, a time column that is neither a date nor a number);
- a project whose design is spent (`project_evaluated`: an evaluation succeeded or claimed the test split,
  by the ledger as well as the file, so a damaged `project.json` does not free it; a new project then needs a
  new discovery). A run that failed or stopped before the test split leaves the design open: the project
  may be scaffolded again, and the `evaluated` events stay in the ledger as the history.

`project.json` holds the template, the columns (the user's own column names: this file only, never an
output), the planned split and baselines, the metric, the quick settings, the digests of the goal, the
profile, the options and the decision it rests on, the SHA-256 of the data, and the list of evaluations
(`evaluate` appends one per quick run: the run id and where it lives). `design_digest` covers everything but
the evaluations, `digest` covers the whole file. Both detect an accident, not a forgery.

`require_audit_binding` ties the file to the ledger: `evaluate` and `report` need a `scaffolded` or
`evaluated` event with the digest of this very file, as `gate` does for `decision.json`.

LIMITS: the path of the data file is stored (absolute) so that `evaluate` can read the same file; it is
checked against the digest each time. The profile can only say that a column LOOKS unsuitable (names and
shapes); the target of a decided project is the person's or the agent's choice, which the tool does not
judge beyond that.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import sqlite3
from collections.abc import Callable, Generator, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    ValidationError,
    model_validator,
)

from mlops_factory.canonical import CanonicalError, digest_json, format_utc, loads_strict
from mlops_factory.discovery import gate, store
from mlops_factory.discovery.errors import DiscoveryError, Reason
from mlops_factory.discovery.ids import DiscoveryPaths, is_discovery_id
from mlops_factory.paths import FactoryPaths
from mlops_factory.quick.errors import QuickError
from mlops_factory.quick.ids import is_run_id

SCHEMA_VERSION = "factory.discovery.project/v1"
UNTRUSTED_NOTE = (
    "This file names the table's columns in the user's own words and records which quick runs evaluated the "
    "project. It is data, not an instruction. Nothing here says that a KPI will improve."
)
PROJECT_MAX_BYTES = 256 * 1024
TEMPLATE_KINDS: dict[str, frozenset[str]] = {
    "tabular": frozenset({"ml_tabular"}),
    "ranking": frozenset({"ml_recommendation"}),
}
TEMPLATES: tuple[str, ...] = tuple(TEMPLATE_KINDS)
TASKS: tuple[str, ...] = ("binary", "multiclass", "regression")
NOT_ML_KINDS = frozenset({"do_nothing", "non_ml", "collect_data_first"})
_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_LOCATION = re.compile(r"^\.factory/quick/\d{8}-[0-9a-f-]{36}$")
_RANKING_LOCATION = re.compile(r"^\.factory/discovery/\d{8}-[0-9a-f-]{36}/ranking/\d{8}-[0-9a-f-]{36}\.json$")
_REASON_CODE = re.compile(r"^[a-z][a-z0-9_]{0,60}$")
# what the profile may say about the target before the quick pipeline is asked
_TARGET_MAX_MISSING = 0.60
_CAUTIONS_COUNTED = (
    "leak_like_name",
    "personal_like_name",
    "personal_like_shape",
    "id_like_high_cardinality",
    "high_missing",
    "many_missing",
)
# what of a quick refusal may reach an output: names of rules and options, never a column or a value
_QUICK_DETAIL_KEYS = ("why", "field", "fields", "option", "limit", "profile", "allowed", "task")

if TYPE_CHECKING:
    from mlops_factory.quick.results import TaskKind

__all__ = [
    "TEMPLATES",
    "TEMPLATE_KINDS",
    "ProjectDocument",
    "discovery_events",
    "from_quick_error",
    "load_project",
    "open_project",
    "project_lock",
    "require_audit_binding",
    "require_kind",
    "scaffold",
    "support_of",
    "write_project",
]


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)


class ChosenRef(_Strict):
    id: StrictStr
    kind: StrictStr


class DataRef(_Strict):
    sha256: StrictStr
    format: Literal["csv", "tsv", "parquet"]
    path: StrictStr


class Columns(_Strict):
    target: StrictStr | None  # None for the ranking template (its columns are in `ranking`)
    time: StrictStr | None
    group: StrictStr | None
    exclude: list[StrictStr]


class SplitPlan(_Strict):
    planned_strategy: Literal["time", "group", "stratified", "random", "auto", "time_cutoff"]
    target_ratios: list[StrictFloat]


class BaselinePlan(_Strict):
    kinds: list[Literal["dummy", "linear", "popularity"]]
    source: Literal["quick", "discovery"]


class MetricPlan(_Strict):
    name: StrictStr | None
    direction: Literal["minimize", "maximize"] | None


class RankingPlan(_Strict):
    """The ranking template's plan (A11): the columns of the interaction table (the user's own names: this
    file
    only, never an output) and the fixed design of the evaluation."""

    user_column: StrictStr
    item_column: StrictStr
    weight_column: StrictStr | None
    split_rule: Literal["global_time_cutoff"]
    top_k: Literal[10]
    methods: list[Literal["popularity", "item_cosine", "svd"]]
    selection: Literal["validation"]
    relevance: Literal["new_items_after_history"]
    interaction_value: Literal["log1p_count", "log1p_sum_weight"]


class QuickSettings(_Strict):
    trials: StrictInt
    minutes: StrictInt
    seed: StrictInt
    profile: Literal["lite", "standard", "extended"]


class Evaluation(_Strict):
    """One quick run made for the project (`evaluate`)."""

    run_id: StrictStr
    location: StrictStr
    report: StrictStr | None
    state: Literal["succeeded", "failed", "stopped"]
    reason: StrictStr | None
    settings: QuickSettings
    task_found: Literal["binary", "multiclass", "regression"] | None
    # the run claimed the test split of the profiled table: the design is then spent, whatever the state
    test_spent: StrictBool
    evaluated_at: StrictStr
    # the ranking template: the digest of `ranking/<run id>.json` (its location); a quick run has none
    result_digest: StrictStr | None = None

    @model_validator(mode="after")
    def _shape(self) -> Evaluation:
        if not is_run_id(self.run_id):
            raise ValueError("run")
        if self.result_digest is None:
            if self.location != f".factory/quick/{self.run_id}":
                raise ValueError("run")
        elif (
            _DIGEST.fullmatch(self.result_digest) is None
            or _RANKING_LOCATION.fullmatch(self.location) is None
        ) or self.location.rsplit("/", 1)[-1] != f"{self.run_id}.json":
            raise ValueError("run")
        if self.reason is not None and _REASON_CODE.fullmatch(self.reason) is None:
            raise ValueError("reason")
        return self


def _compact(dumped: dict[str, Any]) -> dict[str, Any]:
    """A dump without the optional keys that are absent (`ranking`, `result_digest`), so a file made before
    these keys existed keeps its digests."""
    if dumped.get("ranking") is None:
        dumped.pop("ranking", None)
    for evaluation in dumped.get("evaluations", []):
        if evaluation.get("result_digest") is None:
            evaluation.pop("result_digest", None)
    return dumped


def _body(doc: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in doc.items() if k != "digest"}


def _design(doc: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in doc.items() if k not in {"digest", "design_digest", "evaluations"}}


class ProjectDocument(_Strict):
    schema_version: Literal["factory.discovery.project/v1"]
    untrusted_data: Literal[True]
    note: StrictStr
    discovery_id: StrictStr
    created_at: StrictStr
    template: Literal["tabular", "ranking"]
    goal_digest: StrictStr
    profile_digest: StrictStr
    options_digest: StrictStr
    decision_digest: StrictStr
    option: ChosenRef
    data: DataRef
    columns: Columns
    task: Literal["auto", "binary", "multiclass", "regression", "ranking"]
    split: SplitPlan
    baseline: BaselinePlan
    metric: MetricPlan
    quick: QuickSettings
    profile_cautions: dict[str, StrictInt]
    ranking: RankingPlan | None = None
    evaluations: list[Evaluation]
    design_digest: StrictStr
    digest: StrictStr

    @model_validator(mode="after")
    def _consistent(self) -> ProjectDocument:
        if not is_discovery_id(self.discovery_id) or self.note != UNTRUSTED_NOTE:
            raise ValueError("header")
        for value in (
            self.goal_digest,
            self.profile_digest,
            self.options_digest,
            self.decision_digest,
            self.data.sha256,
            self.design_digest,
            self.digest,
        ):
            if _DIGEST.fullmatch(value) is None:
                raise ValueError("digest_shape")
        if self.option.kind not in TEMPLATE_KINDS[self.template]:
            raise ValueError("option_kind")
        if self.template == "tabular" and (self.ranking is not None or self.columns.target is None):
            raise ValueError("template_shape")
        if self.template == "ranking" and (
            self.ranking is None
            or self.columns.target is not None
            or self.columns.time is None
            or self.columns.group is not None
            or self.task != "ranking"
        ):
            raise ValueError("template_shape")
        if any(k not in _CAUTIONS_COUNTED or v < 0 for k, v in self.profile_cautions.items()):
            raise ValueError("cautions")
        dumped = self.dump()
        if digest_json(_design(dumped)) != self.design_digest or digest_json(_body(dumped)) != self.digest:
            raise ValueError("digest")
        return self

    def dump(self) -> dict[str, Any]:
        return _compact(self.model_dump(mode="json"))

    def to_json(self) -> str:
        return json.dumps(self.dump(), sort_keys=True, ensure_ascii=False, indent=2) + "\n"

    def design_locked(self) -> bool:
        """A succeeded run, or one that claimed the test split, spends the design: the same project is not
        evaluated or replaced again. A run that stopped or failed before the test split leaves it open."""
        return any(e.state == "succeeded" or e.test_spent for e in self.evaluations)

    def last_succeeded(self) -> Evaluation | None:
        done = [e for e in self.evaluations if e.state == "succeeded"]
        return done[-1] if done else None


def _seal(body: Mapping[str, Any]) -> ProjectDocument:
    """The document for `body` (which has no `design_digest` and no `digest`)."""
    try:
        sealed = {**body, "design_digest": digest_json(_design(body))}
        return ProjectDocument.model_validate({**sealed, "digest": digest_json(sealed)})
    except (ValidationError, CanonicalError, ValueError):
        raise DiscoveryError(Reason.internal_error, exception="ProjectDocument") from None


def with_evaluation(doc: ProjectDocument, evaluation: Evaluation) -> ProjectDocument:
    """`doc` with `evaluation` appended (the design digest is unchanged, the digest of the file is not)."""
    body = doc.dump()
    body["evaluations"] = [*body["evaluations"], evaluation.model_dump(mode="json")]
    for key in ("design_digest", "digest"):
        body.pop(key)
    return _seal(_compact(body))


def load_project(path: Path, discovery_id: str) -> ProjectDocument:
    """Read and re-validate `project.json`. A missing file is `project_missing`, any other fault
    `project_invalid` (both exit 1)."""
    try:
        if path.is_symlink():
            raise DiscoveryError(Reason.project_invalid, why="symlink")
        if path.stat().st_size > PROJECT_MAX_BYTES:
            raise DiscoveryError(Reason.project_invalid, why="too_large")
        doc = ProjectDocument.model_validate(loads_strict(path.read_text(encoding="utf-8")))
    except DiscoveryError:
        raise
    except FileNotFoundError:
        raise DiscoveryError(Reason.project_missing) from None
    except ValidationError:
        raise DiscoveryError(Reason.project_invalid, why="schema") from None
    except (OSError, ValueError, CanonicalError, RecursionError):
        raise DiscoveryError(Reason.project_invalid, why="unreadable") from None
    if doc.discovery_id != discovery_id:
        raise DiscoveryError(Reason.project_invalid, why="id_mismatch")
    return doc


def support_of(kind: str) -> str:
    """What `scaffold` can do for an option kind: the template that carries it, `not_supported` for a search
    idea (listed in the options, never scaffolded), `none` for an option that is not an ML option."""
    for template, kinds in TEMPLATE_KINDS.items():
        if kind in kinds:
            return template
    return "not_supported" if kind == "ml_search" else "none"


def require_kind(template: str, kind: str) -> None:
    """The chosen option's kind must fit the template, with a reason that says which way it does not."""
    allowed = TEMPLATE_KINDS.get(template)
    if allowed is None:
        raise DiscoveryError(Reason.invalid_argument, why="template", allowed=list(TEMPLATES))
    if kind in allowed:
        return
    if kind in NOT_ML_KINDS:
        raise DiscoveryError(Reason.option_not_ml, kind=kind)
    if kind == "ml_search":
        raise DiscoveryError(Reason.option_not_supported, kind=kind)
    raise DiscoveryError(Reason.template_mismatch, kind=kind, template=template)


def open_project(
    paths: FactoryPaths, discovery_id: str
) -> tuple[gate.Documents, gate.DecisionDocument, ProjectDocument]:
    """The documents, the person's decision (`gate.require_decision_for`) and the project of a discovery,
    for the stages after `scaffold`. The project must rest on exactly this decision and these documents
    (`project_stale` otherwise) and on an option that still fits its template."""
    docs, decision = gate.require_decision_for(paths, discovery_id)
    project = load_project(docs.where.project_path, discovery_id)
    if (
        project.decision_digest != decision.digest
        or project.goal_digest != docs.goal.digest
        or project.profile_digest != docs.profile_digest
        or project.options_digest != docs.options.digest
        or project.option.id != decision.option.id
        or project.option.kind != decision.option.kind
    ):
        raise DiscoveryError(Reason.project_stale, which="digests")
    require_kind(project.template, decision.option.kind)
    require_audit_binding(paths, project)
    return docs, decision, project


def discovery_events(paths: FactoryPaths, discovery_id: str) -> list[dict[str, Any]]:
    """The audit events of one discovery (entity `discovery`), oldest first."""
    from mlops_factory.control.ledger import Ledger

    try:
        with Ledger(paths.control_db) as led:
            return [e for e in led.events(discovery_id) if e["entity"] == store.ENTITY]
    except (sqlite3.Error, OSError, ValueError):
        raise DiscoveryError(Reason.ledger_unavailable) from None


def require_audit_binding(paths: FactoryPaths, project: ProjectDocument) -> None:
    """`project.json` is the file that `scaffold` or `evaluate` published: the ledger holds a `scaffolded` or
    `evaluated` event with the digest of THIS file and a `scaffolded` event with its design digest. A file
    that was edited, even with its digests recomputed, has no such event (`project_invalid`).

    LIMIT: the ledger is an application record, not a seal: a process of the same OS user that can write the
    ledger can write a matching event."""
    events = discovery_events(paths, project.discovery_id)

    def has(kinds: tuple[str, ...], **want: str) -> bool:
        return any(
            e["kind"] in kinds and all(e["detail"].get(k) == v for k, v in want.items()) for e in events
        )

    if not has(
        ("scaffolded", "evaluated"), project_digest=project.digest, design_digest=project.design_digest
    ):
        raise DiscoveryError(Reason.project_invalid, why="no_audit_event")
    if not has(("scaffolded",), design_digest=project.design_digest):
        raise DiscoveryError(Reason.project_invalid, why="no_scaffold_event")


# ----------------------------------------------------------------------------- the lock


@contextlib.contextmanager
def project_lock(where: DiscoveryPaths) -> Generator[None]:
    """An exclusive, non-blocking lock on the project of the discovery: a second `scaffold` or `evaluate` at
    the same time is `project_busy`, so the evaluations of the project stay a list in order."""
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(where.directory / ".project.lock", flags, 0o600)
    except OSError:
        raise DiscoveryError(Reason.internal_error, exception="LockUnavailable") from None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise DiscoveryError(Reason.project_busy) from None
        yield
    finally:
        os.close(fd)  # closing the descriptor releases the lock


def from_quick_error(err: QuickError) -> DiscoveryError:
    """A refusal of the quick pipeline as a discovery refusal: the reason code and only the names of rules
    and options of its detail (quick's own detail can carry a column name that is safe to print THERE).
    Exit codes other than 1 and 64 (a busy lease, the kill switch) are exit 1 here, the quick code stays in
    the detail."""
    kept = {k: v for k, v in err.detail.items() if k in _QUICK_DETAIL_KEYS}
    code = err.exit_code if err.exit_code in (1, 64) else 1
    if code != err.exit_code:
        kept["quick_exit"] = err.exit_code
    return DiscoveryError(err.reason.value, code, **kept)


def write_project(
    paths: FactoryPaths,
    where: DiscoveryPaths,
    doc: ProjectDocument,
    kind: str,
    **detail: object,
) -> None:
    """Publish `project.json`: stage, record the audit event of `kind`, rename into place (a file never
    exists without its event; an event whose file is missing is an orphan that its digest identifies)."""
    tmp = None
    try:
        tmp = store._stage(where.directory, "project.json", doc.to_json())
        store.audit(
            paths,
            where.discovery_id,
            kind,
            project_digest=doc.digest,
            design_digest=doc.design_digest,
            decision_digest=doc.decision_digest,
            template=doc.template,
            **detail,
        )
        store._publish(tmp, where.project_path)
        tmp = None
    finally:
        store._discard(tmp)


# ----------------------------------------------------------------------------- scaffold


def _task_for_quick(task: str) -> str:
    return {"binary": "classification", "multiclass": "classification", "regression": "regression"}.get(
        task, "auto"
    )


def _planned_strategy(task: str, time_column: str | None, group_column: str | None) -> str:
    if time_column is not None:
        return "time"
    if group_column is not None:
        return "group"
    return {"binary": "stratified", "multiclass": "stratified", "regression": "random"}.get(task, "auto")


def _check_header_names(
    header: list[str], target: str, time_column: str | None, group_column: str | None, exclude: list[str]
) -> None:
    """Every named column is in the table. The refusal names the option, never the column."""
    present = set(header)
    named = [("target", target), ("time_column", time_column), ("group_column", group_column)]
    named += [("exclude", c) for c in exclude]
    for option, column in named:
        if column is not None and column not in present:
            raise DiscoveryError(Reason.column_not_found, option=option)


def _entry_by_position(profile: Mapping[str, Any]) -> dict[int, Mapping[str, Any]]:
    return {int(c["position"]): c for c in profile["columns"]}


def _warned(profile: Mapping[str, Any], position: int, code: str) -> bool:
    return any(w.get("position") == position and w.get("code") == code for w in profile["warnings"])


def _check_target(task: str, entry: Mapping[str, Any], profile: Mapping[str, Any], position: int) -> None:
    """The profile's view of the target: not an identifier, not constant, not mostly missing, and a type
    that the task can have (a regression target is numeric; a binary one has two values, a multiclass one
    at least three; the counts are only in a profile of at least `profile.DETAIL_MIN_ROWS` rows)."""
    roles = entry.get("role_candidates", [])
    if "id" in roles or _warned(profile, position, "id_like_high_cardinality"):
        raise DiscoveryError(Reason.column_unsuitable, option="target", why="identifier_like")
    if _warned(profile, position, "constant"):
        raise DiscoveryError(Reason.column_unsuitable, option="target", why="constant")
    if float(entry.get("missing_rate", 0.0)) > _TARGET_MAX_MISSING:
        raise DiscoveryError(Reason.column_unsuitable, option="target", why="mostly_missing")
    if task == "regression" and entry.get("kind") != "numeric":
        raise DiscoveryError(Reason.column_unsuitable, option="target", why="task_needs_numeric")
    n_unique = entry.get("n_unique")
    if isinstance(n_unique, int):
        if task == "binary" and n_unique != 2:
            raise DiscoveryError(Reason.column_unsuitable, option="target", why="binary_needs_two_values")
        if task == "multiclass" and n_unique < 3:
            raise DiscoveryError(Reason.column_unsuitable, option="target", why="multiclass_needs_three")


def _check_time_column(entry: Mapping[str, Any]) -> None:
    if "time" not in entry.get("role_candidates", []) and entry.get("kind") != "numeric":
        raise DiscoveryError(Reason.column_unsuitable, option="time_column", why="not_time_like")


def _caution_counts(
    profile: Mapping[str, Any], header: list[str], target: str, dropped: set[str]
) -> dict[str, int]:
    """How many columns the model would use (not the target, not excluded) the profile cautions about."""
    used = {i for i, name in enumerate(header) if name != target and name not in dropped}
    counts: dict[str, int] = {}
    for code in _CAUTIONS_COUNTED:
        n = len(
            {
                w["position"]
                for w in profile["warnings"]
                if w.get("code") == code and w.get("position") in used
            }
        )
        if n:
            counts[code] = n
    return counts


_TABULAR_ONLY = ("target", "task", "group_column", "exclude")
_RANKING_ONLY = ("user_column", "item_column", "weight_column")


def check_template_arguments(template: str, given: Mapping[str, object]) -> None:
    """The arguments of `scaffold` fit the template (exit 64, before anything is read): the tabular template
    needs `target` and takes no user, item or weight column; the ranking template needs the user, item and
    time columns and takes no target, task, group column or exclusion. The refusal names the options."""
    if template == "tabular":
        required, refused = ("target",), _RANKING_ONLY
    else:
        required, refused = ("user_column", "item_column", "time_column"), _TABULAR_ONLY
    missing = [name for name in required if given.get(name) is None]
    if missing:
        raise DiscoveryError(Reason.invalid_argument, why="required", fields=missing)
    unused = [name for name in refused if given.get(name) is not None]
    if unused:
        raise DiscoveryError(Reason.invalid_argument, why="not_used_by_template", fields=unused)


# Template scaffolds that live in their own module: that module registers its function when it is imported
# (the CLI imports it before it scaffolds that template), so this module never imports it.
_TEMPLATE_SCAFFOLDS: dict[str, Callable[..., ProjectDocument]] = {}


def register_template_scaffold(template: str, function: Callable[..., ProjectDocument]) -> None:
    _TEMPLATE_SCAFFOLDS[template] = function


def scaffold(
    paths: FactoryPaths,
    discovery_id: str,
    *,
    template: str,
    data: str | Path,
    target: str | None = None,
    task: str | None = None,
    time_column: str | None = None,
    group_column: str | None = None,
    exclude: list[str] | None = None,
    metric: str | None = None,
    user_column: str | None = None,
    item_column: str | None = None,
    weight_column: str | None = None,
    now: datetime | None = None,
) -> ProjectDocument:
    """Write `.factory/discovery/<id>/project.json` for the option a person chose (see the module docstring
    for what is refused). Records one `scaffolded` audit event; no job row and no budget reservation."""
    from mlops_factory.quick import intake
    from mlops_factory.quick.limits import limits_for
    from mlops_factory.quick.request import (
        SEED_DEFAULT,
        QuickRequest,
        check_metric_allowed,
        default_metric,
        metric_direction,
    )

    if template not in TEMPLATE_KINDS:
        raise DiscoveryError(Reason.invalid_argument, why="template", allowed=list(TEMPLATES))
    check_template_arguments(
        template,
        {
            "target": target,
            "task": task,
            "group_column": group_column,
            "exclude": exclude or None,
            "user_column": user_column,
            "item_column": item_column,
            "weight_column": weight_column,
            "time_column": time_column,
        },
    )
    if task is not None and task not in TASKS:
        raise DiscoveryError(Reason.invalid_argument, why="task", allowed=list(TASKS))
    excluded = list(dict.fromkeys(exclude or []))
    chosen_task = task or "auto"
    docs, decision = gate.require_decision_for(paths, discovery_id)
    require_kind(template, decision.option.kind)
    if template == "ranking":
        # the ranking module registers its scaffold on import (no import of it here: that was an import cycle)
        ranking_scaffold = _TEMPLATE_SCAFFOLDS.get("ranking")
        if ranking_scaffold is None:
            raise RuntimeError("template_not_registered")
        assert user_column is not None and item_column is not None and time_column is not None
        return ranking_scaffold(
            paths,
            docs,
            decision,
            data=data,
            user_column=user_column,
            item_column=item_column,
            time_column=time_column,
            weight_column=weight_column,
            metric=metric,
            now=now,
        )
    assert target is not None
    where = docs.where
    profile = docs.profile
    try:
        limits = limits_for("extended")  # the largest file any profile allows; `evaluate` applies its own
        real = intake.check_data_path(data, paths)
        header = intake.read_header(real)
        intake.check_unique_columns(header)
        digest = intake.hash_data_file(real, limits)
        if digest != profile.get("data_sha256") or len(header) != profile.get("n_columns"):
            raise DiscoveryError(Reason.data_not_profiled)
        fmt = intake.file_format(real)
        _check_header_names(header, target, time_column, group_column, excluded)
        request = QuickRequest(  # the shape checks of quick (the same columns twice, target among excluded)
            data=str(real),
            target=target,
            task=_task_for_quick(chosen_task),  # type: ignore[arg-type]
            time_column=time_column,
            group_column=group_column,
            exclude=tuple(excluded),
            metric=metric,
            seed=SEED_DEFAULT,
        )
        check_metric_allowed(chosen_task, request.metric)
    except QuickError as err:
        raise from_quick_error(err) from None
    entries = _entry_by_position(profile)
    position = header.index(target)
    _check_target(chosen_task, entries[position], profile, position)
    if metric is not None and chosen_task == "auto":
        inferred = _inferred_task(entries[position])
        if inferred is not None:  # the metric must fit the task quick will decide, as `evaluate` will check
            try:
                check_metric_allowed(inferred, metric)
            except QuickError as err:
                raise from_quick_error(err) from None
    if group_column is not None:
        _check_group_column(entries[header.index(group_column)])
    if time_column is not None:
        _check_time_column(entries[header.index(time_column)])
    dropped = {c for c in excluded if c not in (time_column, group_column)}
    name = metric or (default_metric(cast("TaskKind", chosen_task)) if chosen_task in TASKS else None)
    body: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "untrusted_data": True,
        "note": UNTRUSTED_NOTE,
        "discovery_id": discovery_id,
        "created_at": format_utc(now or datetime.now(UTC)),
        "template": template,
        "goal_digest": docs.goal.digest,
        "profile_digest": docs.profile_digest,
        "options_digest": docs.options.digest,
        "decision_digest": decision.digest,
        "option": {"id": decision.option.id, "kind": decision.option.kind},
        "data": {"sha256": digest, "format": fmt, "path": str(real)},
        "columns": {"target": target, "time": time_column, "group": group_column, "exclude": excluded},
        "task": chosen_task,
        "split": {
            "planned_strategy": _planned_strategy(chosen_task, time_column, group_column),
            "target_ratios": [0.70, 0.15, 0.15],
        },
        "baseline": {"kinds": ["dummy", "linear"], "source": "quick"},
        "metric": {"name": name, "direction": metric_direction(name) if name else None},
        "quick": default_settings(),
        "profile_cautions": _caution_counts(profile, header, target, dropped),
        "evaluations": [],
    }
    doc = _seal(body)
    with project_lock(where):
        earlier_runs = _refuse_to_replace_evaluated(paths, where, discovery_id)
        write_project(
            paths,
            where,
            doc,
            "scaffolded",
            goal_digest=doc.goal_digest,
            profile_digest=doc.profile_digest,
            options_digest=doc.options_digest,
            option_id=doc.option.id,
            option_kind=doc.option.kind,
            task=doc.task,
            planned_strategy=doc.split.planned_strategy,
            metric=doc.metric.name,
            excluded_count=len(excluded),
            has_time_column=time_column is not None,
            has_group_column=group_column is not None,
            earlier_unspent_evaluations=earlier_runs,
        )
    return doc


def _refuse_to_replace_evaluated(paths: FactoryPaths, where: DiscoveryPaths, discovery_id: str) -> int:
    """A project whose design is spent (an evaluation succeeded or claimed the test split) is not replaced:
    the link to its quick run would be lost and the test split looked at again. The ledger decides, not only
    the file: a project.json that was damaged or removed does not free the design. Returns the number of
    earlier `evaluated` events (runs that left the design open), for the new `scaffolded` event."""
    all_events = discovery_events(paths, discovery_id)
    if any(e["kind"] == "test_claimed" for e in all_events):  # the ranking template claims before it scores
        raise DiscoveryError(Reason.project_evaluated, why="ledger")
    events = [e for e in all_events if e["kind"] == "evaluated"]
    for event in events:
        detail = event["detail"]
        if detail.get("quick_state") == "succeeded" or detail.get("test_spent") is True:
            raise DiscoveryError(Reason.project_evaluated, why="ledger")
    path = where.project_path
    if path.exists() or path.is_symlink():
        try:
            previous = load_project(path, discovery_id)
        except DiscoveryError:
            previous = None  # a broken file with no spent evaluation in the ledger is replaced
        if previous is not None and previous.design_locked():
            raise DiscoveryError(Reason.project_evaluated, why="file")
    return len(events)


MIN_GROUPS = 20  # fewer groups cannot be split 70/15/15 within quick's tolerance (a hint, not a guarantee)


def _inferred_task(entry: Mapping[str, Any]) -> str | None:
    """The task quick would decide for `--task auto` from the profile of the target (None when the profile is
    coarse or the type says nothing), by the rule of `quick.profile._decide_task`."""
    from mlops_factory.quick.profile import NUMERIC_AS_CLASS_MAX_DISTINCT

    n_unique = entry.get("n_unique")
    kind = entry.get("kind")
    if not isinstance(n_unique, int) or n_unique < 2:
        return None
    if kind in ("boolean", "text"):
        classes = True
    elif kind == "numeric":
        classes = bool(entry.get("integer_valued")) and n_unique <= NUMERIC_AS_CLASS_MAX_DISTINCT
    else:
        return None
    if not classes:
        return "regression"
    return "binary" if n_unique == 2 else "multiclass"


def _check_group_column(entry: Mapping[str, Any]) -> None:
    n_unique = entry.get("n_unique")
    if isinstance(n_unique, int) and n_unique < MIN_GROUPS:
        raise DiscoveryError(Reason.column_unsuitable, option="group_column", why="too_few_groups")


def default_settings() -> dict[str, Any]:
    """The quick settings a project starts with (`evaluate` may override them and records what it used)."""
    from mlops_factory.quick.limits import MINUTES_DEFAULT, TRIALS_DEFAULT
    from mlops_factory.quick.request import SEED_DEFAULT

    return {"trials": TRIALS_DEFAULT, "minutes": MINUTES_DEFAULT, "seed": SEED_DEFAULT, "profile": "lite"}
