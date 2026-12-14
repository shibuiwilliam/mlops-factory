"""The ranking template of `factory discover` (ADR-0088 decision 5, A11): next-item recommendation from the
USER's interaction table (user, item, time, optionally an event weight), dev evaluation only.

It is the second template next to `tabular` (A10). It carries the option kind `ml_recommendation`; a search
or ranking-of-a-query idea (`ml_search`) is NOT supported and `scaffold` refuses it (`option_not_supported`).

`scaffold` (`project.scaffold --template ranking`) writes the same `project.json` as the tabular template,
with `template = ranking`, the three or four columns in `ranking`, and the fixed design of the evaluation:
the split is a GLOBAL TIME CUTOFF (70 % / 15 % / 15 % of the events in time order; a per-user leave-last split
would train on the future of other users), the baseline is popularity, the two methods are item cosine and a
truncated SVD, the model of a split sees only events before it, relevance is the new items a user has in the
split (see `ranking_core`). Everything the tool refuses and everything it keeps in `project.json` follows A10:
the gate is re-checked, the table must be the profiled one, a named column must be in the header and the
profile must not call it unsuitable (a constant, a mostly missing column, a float for an identifier, a time
column that is neither a date nor a number, a weight that is not numeric), and the names are never printed.

`evaluate` does NOT run the quick pipeline (it has no model of this kind): it reads the table with the quick
intake (the same size limits, hashing and path rules), checks the caps of the profile (rows, users, items:
a table over a cap is refused with `ranking_limit_exceeded`, never sampled), splits by time, fits the three
rankers on the train window, compares them on the validation window with the repository's metric library
(`evaluation.metrics`: Recall@10, NDCG@10, catalog coverage, one definition for the whole repository), picks
the better of the two methods on the primary metric, fits popularity and the chosen method on train and
validation (EVERY model is fitted before the claim: a fault in a fit, the kill switch or the time limit before
the claim is recorded as a failed or stopped evaluation with `test_spent` false, and the design stays open),
CLAIMS the test split (an audit event `test_claimed`, then the evaluation record) and scores the two models
once on it. A text time column must be ISO 8601 (or numeric): `dd/mm/yyyy` is refused, not guessed
(`time_format_not_iso`; the profile of `scaffold` reads dates permissively). The difference to popularity has
a paired bootstrap interval over users. The result is
`.factory/discovery/<id>/ranking/<run id>.json` (aggregates only), linked from `project.json`, with one
`evaluated` event. It takes the exclusive training lease and obeys the kill switch; it creates no job row, no
budget reservation, no MLflow run and no quick run. Values of the validation window are optimistic (one of two
methods was chosen on them); the values of the test window are the ones to report.

LIMITS: offline Recall@10 and NDCG@10 against popularity are a proxy for what a person is shown, not a KPI;
an interaction is taken as a positive signal, whatever it meant; the catalog is the items seen before the
window, a user without an earlier event is not evaluated; one time window of one table. Nothing of the data
leaves: ids, column names and the path of the data are in no output.
"""

from __future__ import annotations

import dataclasses
import json
import math
import time
import warnings
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from mlops_factory.canonical import CanonicalError, digest_json, format_utc, loads_strict
from mlops_factory.discovery import gate, store
from mlops_factory.discovery import project as project_mod
from mlops_factory.discovery import ranking_core as core
from mlops_factory.discovery.errors import DiscoveryError, Reason
from mlops_factory.discovery.ids import DiscoveryPaths, _private_dir
from mlops_factory.evaluation import bootstrap as bs
from mlops_factory.evaluation import metrics as lib
from mlops_factory.paths import FactoryPaths
from mlops_factory.quick.errors import QuickError
from mlops_factory.quick.errors import Reason as QuickReason

RESULT_SCHEMA = "factory.discovery.ranking_result/v1"
METRIC_CHOICES = ("ndcg_at_10", "recall_at_10")
DEFAULT_METRIC = "ndcg_at_10"
MINUTES_DEFAULT = 5
MINUTES_MAX = 30
MIN_EVENTS = 100  # events left after the unusable rows are dropped
MIN_TRAIN_EVENTS = 50
MIN_SPLIT_EVENTS = 20
MIN_USERS = 20
MIN_ITEMS = 10
MIN_EVAL_USERS = 20  # evaluable users in the validation and in the test window
SMALL_TEST_USERS = 200
MAX_DROPPED_SHARE = 0.5
BOOTSTRAP_RESAMPLES = 500
BOOTSTRAP_LEVEL = 0.95
ROUND = 6
RESULT_MAX_BYTES = 256 * 1024
# (events, users, items) a table may have, by the profile of `evaluate`; the dense item-item matrix of the
# cosine method is items x items
CAPS: dict[str, tuple[int, int, int]] = {
    "lite": (200_000, 20_000, 3_000),
    "standard": (1_000_000, 100_000, 6_000),
    "extended": (2_000_000, 300_000, 10_000),
}
_MISSING_MAX = 0.60

__all__ = ["CAPS", "evaluate_project", "scaffold"]


# ----------------------------------------------------------------------------- scaffold


def _identifier_entry(
    entry: Mapping[str, Any], profile: Mapping[str, Any], position: int, option: str
) -> None:
    """The profile's view of a user or an item column: a text or whole-number identifier, present, varying."""
    kind = entry.get("kind")
    if kind not in ("text", "numeric"):
        raise DiscoveryError(Reason.column_unsuitable, option=option, why="not_an_identifier")
    if kind == "numeric" and entry.get("integer_valued") is False:
        raise DiscoveryError(Reason.column_unsuitable, option=option, why="not_an_identifier")
    if project_mod._warned(profile, position, "constant"):
        raise DiscoveryError(Reason.column_unsuitable, option=option, why="constant")
    if float(entry.get("missing_rate", 0.0)) > _MISSING_MAX:
        raise DiscoveryError(Reason.column_unsuitable, option=option, why="mostly_missing")
    n_unique = entry.get("n_unique")
    if isinstance(n_unique, int):
        floor = MIN_USERS if option == "user_column" else MIN_ITEMS
        if n_unique < floor:
            raise DiscoveryError(
                Reason.column_unsuitable,
                option=option,
                why="too_few_users" if floor == MIN_USERS else "too_few_items",
            )


def _weight_entry(entry: Mapping[str, Any], profile: Mapping[str, Any], position: int) -> None:
    if entry.get("kind") != "numeric":
        raise DiscoveryError(Reason.column_unsuitable, option="weight_column", why="not_numeric")
    if project_mod._warned(profile, position, "constant"):
        raise DiscoveryError(Reason.column_unsuitable, option="weight_column", why="constant")
    if float(entry.get("missing_rate", 0.0)) > _MISSING_MAX:
        raise DiscoveryError(Reason.column_unsuitable, option="weight_column", why="mostly_missing")


def _time_entry(entry: Mapping[str, Any]) -> None:
    project_mod._check_time_column(entry)
    if float(entry.get("missing_rate", 0.0)) > _MISSING_MAX:
        raise DiscoveryError(Reason.column_unsuitable, option="time_column", why="mostly_missing")


def _caution_counts(profile: Mapping[str, Any], used: set[int]) -> dict[str, int]:
    """How many of the columns the evaluation uses the profile cautions about. An identifier-like user or
    item column is what the template needs, so `id_like_high_cardinality` is not counted."""
    counts: dict[str, int] = {}
    for code in project_mod._CAUTIONS_COUNTED:
        if code == "id_like_high_cardinality":
            continue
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


def scaffold(
    paths: FactoryPaths,
    docs: gate.Documents,
    decision: gate.DecisionDocument,
    *,
    data: str | Path,
    user_column: str,
    item_column: str,
    time_column: str,
    weight_column: str | None,
    metric: str | None,
    now: datetime | None = None,
) -> project_mod.ProjectDocument:
    """`project.json` of the ranking template for the option a person chose (the gate and the kind of the
    option were checked by the caller). See the module docstring."""
    from mlops_factory.quick import intake
    from mlops_factory.quick.limits import limits_for

    named = [user_column, item_column, time_column, *([weight_column] if weight_column is not None else [])]
    if len(set(named)) != len(named):
        raise DiscoveryError(Reason.invalid_argument, why="columns_not_distinct")
    name = metric or DEFAULT_METRIC
    if name not in METRIC_CHOICES:
        raise DiscoveryError(Reason.invalid_argument, why="metric", allowed=list(METRIC_CHOICES))
    where, profile = docs.where, docs.profile
    try:
        limits = limits_for("extended")  # the largest file any profile allows; `evaluate` applies its own
        real = intake.check_data_path(data, paths)
        header = intake.read_header(real)
        intake.check_unique_columns(header)
        digest = intake.hash_data_file(real, limits)
        if digest != profile.get("data_sha256") or len(header) != profile.get("n_columns"):
            raise DiscoveryError(Reason.data_not_profiled)
        fmt = intake.file_format(real)
    except QuickError as err:
        raise project_mod.from_quick_error(err) from None
    present = set(header)
    options = [("user_column", user_column), ("item_column", item_column), ("time_column", time_column)]
    if weight_column is not None:
        options.append(("weight_column", weight_column))
    for option, column in options:
        if column not in present:
            raise DiscoveryError(Reason.column_not_found, option=option)
    entries = project_mod._entry_by_position(profile)
    positions = {option: header.index(column) for option, column in options}
    _identifier_entry(entries[positions["user_column"]], profile, positions["user_column"], "user_column")
    _identifier_entry(entries[positions["item_column"]], profile, positions["item_column"], "item_column")
    _time_entry(entries[positions["time_column"]])
    if weight_column is not None:
        _weight_entry(entries[positions["weight_column"]], profile, positions["weight_column"])
    settings = project_mod.default_settings()
    settings.update({"trials": 0, "minutes": MINUTES_DEFAULT})
    body: dict[str, Any] = {
        "schema_version": project_mod.SCHEMA_VERSION,
        "untrusted_data": True,
        "note": project_mod.UNTRUSTED_NOTE,
        "discovery_id": docs.where.discovery_id,
        "created_at": format_utc(now or datetime.now(UTC)),
        "template": "ranking",
        "goal_digest": docs.goal.digest,
        "profile_digest": docs.profile_digest,
        "options_digest": docs.options.digest,
        "decision_digest": decision.digest,
        "option": {"id": decision.option.id, "kind": decision.option.kind},
        "data": {"sha256": digest, "format": fmt, "path": str(real)},
        "columns": {"target": None, "time": time_column, "group": None, "exclude": []},
        "task": "ranking",
        "split": {"planned_strategy": "time_cutoff", "target_ratios": list(core.SPLIT_SHARES)},
        "baseline": {"kinds": ["popularity"], "source": "discovery"},
        "metric": {"name": name, "direction": "maximize"},
        "quick": settings,
        "profile_cautions": _caution_counts(profile, set(positions.values())),
        "ranking": {
            "user_column": user_column,
            "item_column": item_column,
            "weight_column": weight_column,
            "split_rule": "global_time_cutoff",
            "top_k": core.TOP_K,
            "methods": list(core.METHODS),
            "selection": "validation",
            "relevance": "new_items_after_history",
            "interaction_value": "log1p_sum_weight" if weight_column is not None else "log1p_count",
        },
        "evaluations": [],
    }
    doc = project_mod._seal(body)
    with project_mod.project_lock(where):
        earlier_runs = project_mod._refuse_to_replace_evaluated(paths, where, where.discovery_id)
        project_mod.write_project(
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
            excluded_count=0,
            has_time_column=True,
            has_group_column=False,
            has_weight_column=weight_column is not None,
            earlier_unspent_evaluations=earlier_runs,
        )
    return doc


# ----------------------------------------------------------------------------- the table as events


def _time_values(series: pd.Series) -> np.ndarray:
    """The time column as floats: a number as it is, a date as seconds; what cannot be read is NaN.

    A text date must be ISO 8601 (or the column numeric, e.g. epoch seconds). A column of which fewer than
    half of the cells are ISO 8601 is refused (`time_format_not_iso`): the person is to supply ISO 8601 or
    numeric epoch times. Cells that are not ISO 8601 in a mostly ISO column are dropped and counted."""
    if pd.api.types.is_bool_dtype(series.dtype):
        raise DiscoveryError(Reason.ranking_data_unusable, why="time_not_readable")
    if pd.api.types.is_numeric_dtype(series.dtype):
        return pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    present = int(series.notna().sum())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # a text date is read as ISO 8601 only: "05/01/2024" is the 5th of January or the 1st of May, and
        # reading it either way would order the events silently wrong
        parsed = pd.to_datetime(series, errors="coerce", utc=True, format="ISO8601")
    if present and int(parsed.notna().sum()) < present * (1 - MAX_DROPPED_SHARE):
        raise DiscoveryError(Reason.ranking_data_unusable, why="time_format_not_iso")
    seconds = (parsed - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1)
    return np.asarray(seconds.to_numpy(dtype=np.float64))


def prepare(
    frame: pd.DataFrame, plan: project_mod.RankingPlan, time_column: str, profile_name: str
) -> tuple[core.Events, dict[str, int]]:
    """The events of the table and counts (see the module docstring). Rows with a missing user, item or time,
    an unreadable time, or a weight that is not a positive number are dropped and counted; more than half
    dropped is refused. A table over a cap of the profile is refused, never sampled."""
    n_read = len(frame)
    time_values = _time_values(frame[time_column])
    ok = frame[plan.user_column].notna().to_numpy() & frame[plan.item_column].notna().to_numpy()
    ok &= np.isfinite(time_values)
    weight = None
    if plan.weight_column is not None:
        raw = pd.to_numeric(frame[plan.weight_column], errors="coerce").to_numpy(dtype=np.float64)
        ok &= np.isfinite(raw) & (raw > 0)
        weight = raw
    n_used = int(ok.sum())
    if n_used < MIN_EVENTS or (n_read - n_used) / max(1, n_read) > MAX_DROPPED_SHARE:
        raise DiscoveryError(Reason.ranking_data_unusable, why="unusable_rows")
    max_events, max_users, max_items = CAPS[profile_name]
    if n_used > max_events:
        raise DiscoveryError(Reason.ranking_limit_exceeded, limit="rows", profile=profile_name)
    user_codes, user_labels = pd.factorize(frame[plan.user_column][ok].astype(str), sort=True)
    item_codes, item_labels = pd.factorize(frame[plan.item_column][ok].astype(str), sort=True)
    if len(user_labels) > max_users:
        raise DiscoveryError(Reason.ranking_limit_exceeded, limit="users", profile=profile_name)
    if len(item_labels) > max_items:
        raise DiscoveryError(Reason.ranking_limit_exceeded, limit="items", profile=profile_name)
    events = core.Events(
        np.asarray(user_codes, dtype=np.int64),
        np.asarray(item_codes, dtype=np.int64),
        time_values[ok],
        None if weight is None else weight[ok],
    )
    counts = {
        "n_rows_read": n_read,
        "n_events": n_used,
        "n_rows_dropped": n_read - n_used,
        "n_users": len(user_labels),
        "n_items": len(item_labels),
    }
    return events, counts


# ----------------------------------------------------------------------------- the metrics


def _round(value: float | None) -> float | None:
    return None if value is None or not math.isfinite(value) else round(float(value), ROUND)


def measure(relevant: list[list[int]], ranked: list[list[int]], catalog_size: int) -> dict[str, float | None]:
    """Recall@10, NDCG@10 and catalog coverage of the lists, by the repository's metric library (one
    definition: `evaluation.metrics`). The values are unrounded; `relevant` has no empty row."""
    truth = lib.as_ranking_array(relevant)
    pred = lib.as_ranking_array(ranked)
    return {
        "recall_at_10": lib.compute("recall_at_10", truth, pred),
        "ndcg_at_10": lib.compute("ndcg_at_10", truth, pred),
        "catalog_coverage": lib.compute("catalog_coverage", truth, pred, catalog_size=float(catalog_size)),
    }


def _per_user(name: str, relevant: list[list[int]], ranked: list[list[int]]) -> np.ndarray:
    fn = lib.get_metric(name).fn
    truth, pred = lib.as_ranking_array(relevant), lib.as_ranking_array(ranked)
    out = np.full(len(truth), np.nan)
    for i in range(len(truth)):
        value = fn(truth[i : i + 1], pred[i : i + 1])
        if value is not None:
            out[i] = value
    return out


def _paired_difference(
    name: str,
    relevant: list[list[int]],
    chosen: list[list[int]],
    baseline: list[list[int]],
    *,
    seed: int,
    point: float | None,
) -> bs.Interval:
    delta = _per_user(name, relevant, chosen) - _per_user(name, relevant, baseline)
    delta = delta[np.isfinite(delta)]
    sampler = bs.RowSampler(len(delta))
    rng = bs.rng_for(seed, "discover:ranking:test")
    values = np.full(BOOTSTRAP_RESAMPLES, np.nan)
    if delta.size:
        for r in range(BOOTSTRAP_RESAMPLES):
            values[r] = float(np.mean(delta[sampler.draw(rng)]))
    return bs.summarize(point, values, level=BOOTSTRAP_LEVEL, method=sampler.method)


def _verdict(interval: bs.Interval) -> str:
    if not interval.ok or interval.low is None or interval.high is None:
        return "undefined"
    if interval.low > 0:
        return "higher"
    if interval.high < 0:
        return "lower"
    return "no_clear_difference"


# ----------------------------------------------------------------------------- evaluate


def _refuse_if_stopped(paths: FactoryPaths) -> None:
    from mlops_factory.quick import guard

    try:
        stopped = guard.kill_switch_state(paths.root)
    except QuickError as err:
        raise project_mod.from_quick_error(err) from None
    if stopped:
        raise project_mod.from_quick_error(QuickError(QuickReason.kill_switch_set))


def _ledger_spent(paths: FactoryPaths, discovery_id: str) -> bool:
    """Whether the ledger says that a ranking evaluation claimed the test split (or a run succeeded)."""
    for event in project_mod.discovery_events(paths, discovery_id):
        detail = event["detail"]
        if event["kind"] == "test_claimed":
            return True
        if event["kind"] == "evaluated" and (
            detail.get("quick_state") == "succeeded" or detail.get("test_spent")
        ):
            return True
    return False


class _Clock:
    """The time limit of the part before the test split (a refusal, nothing recorded)."""

    def __init__(self, minutes: int) -> None:
        self.limit = minutes * 60.0
        self.start = time.monotonic()

    def check(self) -> None:
        if time.monotonic() - self.start > self.limit:
            raise DiscoveryError(Reason.ranking_time_limit)


def _check_split(split: core.TimeSplit) -> None:
    n_train, n_valid, n_test = split.counts()
    if n_train < MIN_TRAIN_EVENTS or n_valid < MIN_SPLIT_EVENTS or n_test < MIN_SPLIT_EVENTS:
        raise DiscoveryError(Reason.ranking_data_unusable, why="split_too_small")


def _stage_targets(history: core.Events, window: core.Events, hist: core.History, stage: str) -> core.Targets:
    tg = core.targets(history, window, hist.catalog, hist.users)
    if len(tg.users) < MIN_EVAL_USERS:
        raise DiscoveryError(Reason.ranking_data_unusable, why="too_few_eval_users", stage=stage)
    return tg


def _stage_block(tg: core.Targets, hist: core.History) -> dict[str, Any]:
    return {
        "n_users_in_window": tg.n_users_in_split,
        "n_users_evaluated": len(tg.users),
        "n_users_without_earlier_event": tg.n_cold_users,
        "n_users_without_new_item": tg.n_no_new_item,
        "n_relevant_items": tg.n_relevant,
        "n_relevant_items_outside_catalog": tg.n_relevant_out_of_catalog,
        "catalog_size": hist.catalog_size,
    }


def _rounded(values: Mapping[str, float | None]) -> dict[str, float | None]:
    return {k: _round(v) for k, v in values.items()}


def _write_result(where: DiscoveryPaths, run_id: str, body: Mapping[str, Any]) -> tuple[str, str]:
    """Publish `ranking/<run id>.json`; returns its project-relative location and its digest."""
    try:
        sealed = {**body, "digest": digest_json(body)}
    except CanonicalError:
        raise DiscoveryError(Reason.internal_error, exception="CanonicalError") from None
    text = json.dumps(sealed, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    try:
        _private_dir(where.ranking_directory)
    except (OSError, NotADirectoryError):
        raise DiscoveryError(Reason.internal_error, exception="ResultDirectory") from None
    tmp = None
    try:
        tmp = store._stage(where.ranking_directory, f"{run_id}.json", text)
        store._publish(tmp, where.ranking_result_path(run_id))
        tmp = None
    finally:
        store._discard(tmp)
    return where.relative(where.ranking_result_path(run_id)), str(sealed["digest"])


def evaluate_project(
    paths: FactoryPaths,
    where: DiscoveryPaths,
    project: project_mod.ProjectDocument,
    settings: project_mod.QuickSettings,
    *,
    now: datetime | None = None,
) -> tuple[project_mod.ProjectDocument, project_mod.Evaluation, dict[str, Any]]:
    """The evaluation of a ranking project (the caller holds the project lock and checked the gate, the
    design and the bytes of the data). Returns the project with the new evaluation, the evaluation and the
    summary. A refusal before the test split is claimed raises and records nothing; a failure after it is
    recorded as a failed evaluation with `test_spent`."""
    from mlops_factory.quick.ids import new_run_id
    from mlops_factory.runtime import exclusive

    plan = project.ranking
    assert plan is not None and project.columns.time is not None
    if _ledger_spent(paths, project.discovery_id):
        raise DiscoveryError(Reason.already_evaluated)
    clock = _Clock(settings.minutes)
    _refuse_if_stopped(paths)
    run_id = new_run_id()
    try:
        with exclusive.hold(paths, "training", detail=f"discover:{run_id}"):
            return _evaluate_held(paths, where, project, settings, plan, run_id, clock, now)
    except exclusive.ExclusiveBusy:
        raise project_mod.from_quick_error(QuickError(QuickReason.lease_busy)) from None


def _evaluate_held(
    paths: FactoryPaths,
    where: DiscoveryPaths,
    project: project_mod.ProjectDocument,
    settings: project_mod.QuickSettings,
    plan: project_mod.RankingPlan,
    run_id: str,
    clock: _Clock,
    now: datetime | None,
) -> tuple[project_mod.ProjectDocument, project_mod.Evaluation, dict[str, Any]]:
    from mlops_factory.quick import intake
    from mlops_factory.quick.limits import limits_for
    from mlops_factory.quick.request import QuickRequest

    time_column = project.columns.time
    assert time_column is not None
    try:
        limits = dataclasses.replace(limits_for(settings.profile), min_rows=MIN_EVENTS)
        real = intake.check_data_path(project.data.path, paths)
        header = intake.read_header(real)
        used = {
            plan.user_column,
            plan.item_column,
            time_column,
            *([plan.weight_column] if plan.weight_column else []),
        }
        request = QuickRequest(
            data=str(real),
            target=plan.user_column,
            time_column=time_column,
            exclude=tuple(c for c in header if c not in used),
            seed=settings.seed,
            profile=settings.profile,
        )
        frame, read = intake.load_frame(real, request, limits, paths)
    except QuickError as err:
        raise project_mod.from_quick_error(err) from None
    if read.data_sha256 != project.data.sha256:
        raise DiscoveryError(Reason.data_changed)
    events, counts = prepare(frame, plan, time_column, settings.profile)
    del frame
    split = core.time_split(events.time)
    _check_split(split)
    train, valid = events.take(split.train), events.take(split.valid)
    tests = events.take(split.test)
    if counts["n_users"] < MIN_USERS:
        raise DiscoveryError(Reason.ranking_data_unusable, why="too_few_users")
    clock.check()

    # the validation window: the three methods fitted on train, one of the two compared methods chosen
    hist_train = _history(train)
    if hist_train.catalog_size < MIN_ITEMS:
        raise DiscoveryError(Reason.ranking_data_unusable, why="too_few_items")
    valid_targets = _stage_targets(train, valid, hist_train, "validation")
    test_history = _concat(train, valid)
    hist_all = _history(test_history)
    # sizes of the test window only: refuse before the claim
    test_targets = _stage_targets(test_history, tests, hist_all, "test")
    primary = project.metric.name or DEFAULT_METRIC
    evaluated_at = format_utc(now or datetime.now(UTC))
    base = {
        "schema_version": RESULT_SCHEMA,
        "untrusted_data": True,
        "discovery_id": project.discovery_id,
        "run_id": run_id,
        "created_at": evaluated_at,
        "digests": {"project_design": project.design_digest, "data_sha256": project.data.sha256},
        "settings": {"seed": settings.seed, "profile": settings.profile, "minutes": settings.minutes},
        "metric": primary,
        "data": counts,
        "split": {
            "rule": plan.split_rule,
            "n_train_events": int(split.train.sum()),
            "n_valid_events": int(split.valid.sum()),
            "n_test_events": int(split.test.sum()),
        },
    }

    def conclude(
        body: dict[str, Any],
        state: Literal["succeeded", "failed", "stopped"],
        reason: str | None,
        spent: bool,
    ) -> tuple[project_mod.ProjectDocument, project_mod.Evaluation, dict[str, Any]]:
        return _record(paths, where, project, settings, run_id, evaluated_at, body, state, reason, spent)

    # EVERY model of the evaluation is fitted before the test window is claimed: a fault in a fit leaves the
    # design open (the evaluation is recorded as failed or stopped, `test_spent` false). The kill switch and
    # the time limit are checked between the fits for the same reason.
    validation: dict[str, dict[str, float | None]] = {}
    try:
        for method in core.METHODS:
            _refuse_if_stopped(paths)
            clock.check()
            model = core.fit(method, hist_train, seed=settings.seed)
            lists = core.recommend(model, valid_targets.users)
            validation[method] = measure(valid_targets.relevant, lists, hist_train.catalog_size)
        chosen = _choose(validation, primary)
        clock.check()
        _refuse_if_stopped(paths)
        pop_model = core.fit("popularity", hist_all, seed=settings.seed)
        chosen_model = core.fit(chosen, hist_all, seed=settings.seed)
        clock.check()
        _refuse_if_stopped(paths)
    except DiscoveryError as err:
        if err.reason not in _STOPS:
            raise
        return conclude({**base, "state": "stopped", "reason": err.reason}, "stopped", err.reason, False)
    except Exception as exc:  # noqa: BLE001 - a fault before the claim leaves the design open
        reason = _fault_reason(exc)
        return conclude({**base, "state": "failed", "reason": reason}, "failed", reason, False)

    # the test window is claimed here, before any model of it is scored
    store.audit(
        paths,
        project.discovery_id,
        "test_claimed",
        design_digest=project.design_digest,
        result_run_id=run_id,
        template="ranking",
    )
    try:
        pop_lists = core.recommend(pop_model, test_targets.users)
        chosen_lists = core.recommend(chosen_model, test_targets.users)
        pop_values = measure(test_targets.relevant, pop_lists, hist_all.catalog_size)
        chosen_values = measure(test_targets.relevant, chosen_lists, hist_all.catalog_size)
        got, base_value = chosen_values[primary], pop_values[primary]
        point = None if got is None or base_value is None else float(got - base_value)
        interval = _paired_difference(
            primary, test_targets.relevant, chosen_lists, pop_lists, seed=settings.seed, point=point
        )
        body = {
            **base,
            "state": "succeeded",
            "reason": None,
            "validation": {
                **_stage_block(valid_targets, hist_train),
                "values": {m: _rounded(v) for m, v in validation.items()},
                "chosen_method": chosen,
                "chosen_on": primary,
                "optimistic": True,
            },
            "test": {
                **_stage_block(test_targets, hist_all),
                "chosen_method": chosen,
                "values": {"popularity": _rounded(pop_values), "chosen": _rounded(chosen_values)},
                "difference": {
                    "metric": primary,
                    "value": _round(interval.value),
                    "lo": _round(interval.low),
                    "hi": _round(interval.high),
                    "level": interval.level,
                    "method": interval.method,
                    "resamples": interval.resamples,
                    "undefined": interval.undefined,
                },
                "verdict_vs_popularity": _verdict(interval),
            },
        }
        return conclude(body, "succeeded", None, True)
    except Exception as exc:  # noqa: BLE001 - after the claim any fault is a failed, spent evaluation
        reason = _fault_reason(exc)
        return conclude({**base, "state": "failed", "reason": reason}, "failed", reason, True)


_STOPS = ("kill_switch_set", "ranking_time_limit")


def _fault_reason(exc: Exception) -> str:
    """A closed code for a fault of a fit or of the scoring: a `RankingError`'s code, else a fixed one."""
    name = exc.args[0] if isinstance(exc, core.RankingError) and exc.args else "evaluation_error"
    return str(name) if str(name).isidentifier() else "evaluation_error"


def _record(
    paths: FactoryPaths,
    where: DiscoveryPaths,
    project: project_mod.ProjectDocument,
    settings: project_mod.QuickSettings,
    run_id: str,
    evaluated_at: str,
    body: dict[str, Any],
    state: Literal["succeeded", "failed", "stopped"],
    reason: str | None,
    spent: bool,
) -> tuple[project_mod.ProjectDocument, project_mod.Evaluation, dict[str, Any]]:
    """Write the result file, link it from `project.json` and record one `evaluated` event. `spent` says
    whether the test window was claimed (a stopped or failed evaluation before the claim leaves it open)."""
    location, result_digest = _write_result(where, run_id, body)
    evaluation = project_mod.Evaluation(
        run_id=run_id,
        location=location,
        report=None,
        state=state,
        reason=reason,
        settings=settings,
        task_found=None,
        test_spent=spent,
        evaluated_at=evaluated_at,
        result_digest=result_digest,
    )
    updated = project_mod.with_evaluation(project, evaluation)
    project_mod.write_project(
        paths,
        where,
        updated,
        "evaluated",
        result_run_id=run_id,
        quick_state=state,
        quick_reason=reason,
        test_spent=spent,
        seed=settings.seed,
        profile=settings.profile,
        minutes=settings.minutes,
        result_digest=result_digest,
        evaluation_count=len(updated.evaluations),
    )
    return updated, evaluation, _summary(body)


def _summary(body: Mapping[str, Any]) -> dict[str, Any]:
    """What the command prints: aggregates of the result."""
    if body.get("state") != "succeeded":
        return {"template": "ranking"}
    test, validation = body["test"], body["validation"]
    return {
        "template": "ranking",
        "primary_metric": body["metric"],
        "chosen_method": test["chosen_method"],
        "test_value": test["values"]["chosen"][body["metric"]],
        "popularity_value": test["values"]["popularity"][body["metric"]],
        "difference": test["difference"]["value"],
        "verdict_vs_popularity": test["verdict_vs_popularity"],
        "n_users_test": test["n_users_evaluated"],
        "n_users_validation": validation["n_users_evaluated"],
        "catalog_size": test["catalog_size"],
    }


def _history(events: core.Events) -> core.History:
    try:
        return core.build_history(events)
    except core.RankingError as err:
        raise DiscoveryError(Reason.ranking_data_unusable, why=str(err)) from None


def _concat(a: core.Events, b: core.Events) -> core.Events:
    weight = None if a.weight is None or b.weight is None else np.concatenate([a.weight, b.weight])
    return core.Events(
        np.concatenate([a.user, b.user]),
        np.concatenate([a.item, b.item]),
        np.concatenate([a.time, b.time]),
        weight,
    )


def _choose(validation: Mapping[str, Mapping[str, float | None]], primary: str) -> str:
    """The better of item cosine and SVD on the primary metric of the validation window (a tie, or a value
    that is undefined, gives item cosine: the first of the two)."""

    def value(method: str) -> float:
        v = validation[method][primary]
        return float("-inf") if v is None or not math.isfinite(v) else float(v)

    return "svd" if value("svd") > value("item_cosine") else "item_cosine"


# ----------------------------------------------------------------------------- the stored result


def load_result(
    where: DiscoveryPaths, project: project_mod.ProjectDocument, run: project_mod.Evaluation
) -> dict[str, Any]:
    """The stored result of a succeeded ranking evaluation, verified against the digest in `project.json`,
    the run, the data and the design it was made on (`project_stale` otherwise)."""
    path = where.ranking_result_path(run.run_id)
    try:
        if path.is_symlink() or path.stat().st_size > RESULT_MAX_BYTES:
            raise DiscoveryError(Reason.project_stale, which="run")
        doc = loads_strict(path.read_text(encoding="utf-8"))
    except DiscoveryError:
        raise
    except (OSError, ValueError, CanonicalError, RecursionError):
        raise DiscoveryError(Reason.project_stale, which="run") from None
    if not isinstance(doc, dict) or doc.get("schema_version") != RESULT_SCHEMA:
        raise DiscoveryError(Reason.project_stale, which="run")
    body = {k: v for k, v in doc.items() if k != "digest"}
    try:
        recomputed = digest_json(body)
    except (CanonicalError, ValueError, TypeError):
        raise DiscoveryError(Reason.project_stale, which="run") from None
    digests = doc.get("digests", {})
    if (
        doc.get("digest") != recomputed
        or recomputed != run.result_digest
        or doc.get("run_id") != run.run_id
        or doc.get("discovery_id") != project.discovery_id
        or doc.get("state") != "succeeded"
        or digests.get("data_sha256") != project.data.sha256
        or digests.get("project_design") != project.design_digest
    ):
        raise DiscoveryError(Reason.project_stale, which="run")
    return doc


# ----------------------------------------------------------------------------- the report's parts

SCOPE = (
    "This is a dev evaluation of one interaction table by the ranking template of this tool. It is not "
    "connected to acceptance, a held-out evaluation, a permit, serving or the model registry."
)
FIXED_LIMITS: tuple[str, ...] = (
    SCOPE,
    "The split is by time: the models see only events before a window, and the test window was used once.",
    "The values on the validation window are optimistic: one of the two methods was chosen on them.",
    "Offline Recall@10 and NDCG@10 against popularity are a proxy for what a person is shown. A higher "
    "value does not show whether the KPI moves. That can only be learned online.",
    "An interaction is read as a positive signal, whatever it meant. Items a user already had are not "
    "recommended and not counted as relevant.",
    "The bar written in the option is free text. This report does not compare the values with it.",
    "Only next-item recommendation from an interaction table is supported. A search or query-ranking idea "
    "is not_supported by this tool.",
)


def _num(value: float | None) -> str:
    return "undefined" if value is None or not math.isfinite(value) else f"{value:.4f}"


def report_evaluation(
    project: project_mod.ProjectDocument, run: project_mod.Evaluation, result: Mapping[str, Any]
) -> dict[str, Any]:
    """The `evaluation` section of the report of a ranking project: aggregates of the stored result."""
    test, validation = result["test"], result["validation"]
    return {
        "template": "ranking",
        "run_id": run.run_id,
        "result_location": run.location,
        "evaluations_recorded": len(project.evaluations),
        "metric": result["metric"],
        "direction": "maximize",
        "data": result["data"],
        "split": result["split"],
        "validation": validation,
        "test": test,
        "chosen_method": test["chosen_method"],
        "verdict_vs_popularity": test["verdict_vs_popularity"],
        "small_test_users": test["n_users_evaluated"] < SMALL_TEST_USERS,
    }


def dev_lines(ev: Mapping[str, Any]) -> list[str]:
    test, val = ev["test"], ev["validation"]
    metric, chosen = ev["metric"], ev["chosen_method"]
    diff, values, split = test["difference"], test["values"], ev["split"]
    pop, cho = values["popularity"], values["chosen"]
    on_validation = ", ".join(f"{m} {_num(v[metric])}" for m, v in val["values"].items())
    return [
        f"Metric {metric} (maximize), top {core.TOP_K}, split by time: {split['n_train_events']} train, "
        f"{split['n_valid_events']} validation, {split['n_test_events']} test events.",
        f"Validation window (optimistic, the two methods were compared here): {on_validation}. "
        f"Chosen: {chosen}.",
        f"Test window, {test['n_users_evaluated']} users, catalog {test['catalog_size']} items: "
        f"popularity {_num(pop[metric])}, {chosen} {_num(cho[metric])}.",
        f"Other test values (popularity then {chosen}): "
        f"Recall@10 {_num(pop['recall_at_10'])} and {_num(cho['recall_at_10'])}, "
        f"NDCG@10 {_num(pop['ndcg_at_10'])} and {_num(cho['ndcg_at_10'])}, "
        f"catalog coverage {_num(pop['catalog_coverage'])} and {_num(cho['catalog_coverage'])}.",
        f"Difference to popularity on {metric}: {_num(diff['value'])}, interval {_num(diff['lo'])} to "
        f"{_num(diff['hi'])} ({diff['method']}, level {diff['level']}). Reading: "
        f"{test['verdict_vs_popularity']}.",
    ]


def limits(project: project_mod.ProjectDocument, ev: Mapping[str, Any]) -> list[str]:
    lines = list(FIXED_LIMITS)
    test = ev["test"]
    if ev["small_test_users"]:
        lines.append(
            f"The test window has {test['n_users_evaluated']} evaluated users, fewer than "
            f"{SMALL_TEST_USERS}. "
            "A difference can come from noise at this size."
        )
    if test["n_users_without_earlier_event"]:
        lines.append(
            f"{test['n_users_without_earlier_event']} users of the test window had no earlier event and were "
            "not evaluated."
        )
    if test["n_relevant_items_outside_catalog"]:
        lines.append(
            f"{test['n_relevant_items_outside_catalog']} of {test['n_relevant_items']} relevant items of the "
            "test window were not in the catalog. They count as misses for every method."
        )
    if ev["data"]["n_rows_dropped"]:
        lines.append(
            f"{ev['data']['n_rows_dropped']} rows were dropped (a missing user, item or time, or a weight "
            "that "
            "is not a positive number)."
        )
    if ev["evaluations_recorded"] > 1:
        lines.append(
            f"{ev['evaluations_recorded']} evaluations were recorded for this project. This report is about "
            "the last one that succeeded."
        )
    for code, n in sorted(project.profile_cautions.items()):
        lines.append(
            f"The profile cautioned about {n} columns ({code}) that the evaluation uses. "
            "A person looks at them."
        )
    return lines


project_mod.register_template_scaffold("ranking", scaffold)
