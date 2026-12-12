"""A01 (M11): the core of Quick modeling. Scenarios A01-S1 (ids, request, limits) and A01-S2 (safe intake).

A01-S1  the run id is {YYYYMMDD}-{uuid4} and unique per run; QuickRequest checks the required and optional
        options and refuses an unknown value, a range or a combination with a reason code and an exit code,
        never echoing a value; the profile decides size, memory, storage, time and thread limits and never
        the number of trials (1..200).
A01-S2  intake reads only a regular, non-symlink file with an accepted extension that is outside every
        `.factory`, within the limits and with enough rows; parquet metadata and a chunked csv count are read
        before the data (a bomb is not loaded); csv, tsv and parquet read; refusals carry no value and only
        safe column names; the storage cap is checked before the copy.

The canary tests plant a distinctive cell, category and column value and look for them in every exception
text, repr, formatted traceback, result and manifest. The last section shows that the checks fail on a
weakened implementation (a self-check of the tests).
"""

from __future__ import annotations

import hashlib
import io
import os
import traceback
import uuid
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import TypeAdapter, ValidationError

from mlops_factory.contracts.base import Identifier
from mlops_factory.paths import FactoryPaths
from mlops_factory.profiles import PROFILES
from mlops_factory.quick import intake
from mlops_factory.quick.errors import (
    DEFAULT_EXIT,
    EXCLUSION_PRIORITY,
    ExclusionReason,
    QuickError,
    Reason,
    WarningCode,
    safe_class_labels,
    safe_column_name,
    safe_column_names,
)
from mlops_factory.quick.ids import (
    RUN_ID_RE,
    QuickPaths,
    is_run_id,
    mlflow_experiment,
    new_run_id,
    trial_key,
)
from mlops_factory.quick.limits import TRIALS_MAX, TRIALS_MIN, Limits, limits_for
from mlops_factory.quick.request import (
    METRICS_BY_TASK,
    QuickRequest,
    ResumeRequest,
    allowed_metrics,
    check_metric_allowed,
    default_metric,
    metric_direction,
    validate_for_profile,
)
from mlops_factory.quick.results import (
    ClassCount,
    ColumnDecision,
    ColumnRef,
    ColumnRoles,
    ExcludedColumn,
    FeatureMapEntry,
    FinalResult,
    ProfileResult,
    ScreenResult,
    SplitResult,
)

CANARY = "CANARY_91c7e2"


def _fp(tmp_path: Path) -> FactoryPaths:
    return FactoryPaths(tmp_path / "proj")


@pytest.fixture
def proj(tmp_path: Path) -> FactoryPaths:
    paths = _fp(tmp_path)
    paths.root.mkdir()
    paths.factory.mkdir()
    return paths


def _frame(n: int = 300, **extra: Any) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "amount": rng.normal(size=n),
            "count": rng.integers(0, 50, size=n),
            "kind": np.where(np.arange(n) % 3 == 0, "a", "b"),
            "y": np.arange(n) % 2,
        }
    )
    for k, v in extra.items():
        df[k] = v
    return df


def _csv(path: Path, df: pd.DataFrame, sep: str = ",") -> Path:
    df.to_csv(path, index=False, sep=sep)
    return path


def _req(path: Path, **kw: Any) -> QuickRequest:
    kw.setdefault("target", "y")
    return QuickRequest(data=str(path), **kw)


def _refusal(fn: Callable[[], object]) -> QuickError:
    with pytest.raises(QuickError) as info:
        fn()
    return info.value


def _everything_about(err: BaseException) -> str:
    """The message, repr, chained causes and the formatted traceback: all that a user or a log could show."""
    return " ".join([str(err), repr(err), "".join(traceback.format_exception(err))])


# ============================================================================== A01-S1: run id


def test_run_id_format_date_and_uuid() -> None:
    fixed = uuid.UUID("3f2a9c1e-5b7d-4e21-9a8c-0d4e6f1a2b3c")
    rid = new_run_id(datetime(2026, 11, 28, 23, 59, 59), lambda: fixed)  # naive = local time
    assert rid == "20261128-3f2a9c1e-5b7d-4e21-9a8c-0d4e6f1a2b3c"
    assert RUN_ID_RE.fullmatch(rid) and is_run_id(rid)
    # an aware time is converted to the local date (the spec: the local run date)
    aware = datetime(2026, 11, 28, 12, 0, tzinfo=UTC)
    assert new_run_id(aware, lambda: fixed)[:8] == f"{aware.astimezone():%Y%m%d}"
    assert RUN_ID_RE.fullmatch(new_run_id())  # default: now and uuid4


def test_run_ids_are_unique_and_use_uuid4() -> None:
    ids = {new_run_id() for _ in range(2000)}
    assert len(ids) == 2000
    version_nibbles = {i.split("-")[3][0] for i in ids}
    assert version_nibbles == {"4"}  # uuid4 standard text form


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "20261128",
        "2026-11-28-3f2a9c1e-5b7d-4e21-9a8c-0d4e6f1a2b3c",
        "20261128-3F2A9C1E-5B7D-4E21-9A8C-0D4E6F1A2B3C",  # upper case
        "20261128-3f2a9c1e5b7d4e219a8c0d4e6f1a2b3c",  # no hyphens
        "20261128-3f2a9c1e-5b7d-4e21-9a8c-0d4e6f1a2b3",  # short
        "20261128-3f2a9c1e-5b7d-4e21-9a8c-0d4e6f1a2b3cc",  # long
        "../20261128-3f2a9c1e-5b7d-4e21-9a8c-0d4e6f1a2b3c",
        "20261128-3f2a9c1e-5b7d-4e21-9a8c-0d4e6f1a2b3c\n",  # a trailing newline must not pass `$`
    ],
)
def test_run_id_regex_refuses(bad: str) -> None:
    assert not is_run_id(bad)
    with pytest.raises(ValueError):
        QuickPaths(FactoryPaths(Path("/nonexistent-root")), bad)


def test_non_string_is_not_a_run_id() -> None:
    assert not is_run_id(None) and not is_run_id(20261128)


def test_mlflow_names_and_trial_key_are_valid_tracking_identifiers() -> None:
    rid = new_run_id()
    assert mlflow_experiment(rid) == f"quick/{rid}"
    adapter = TypeAdapter(Identifier)
    for step in ("baseline-dummy", "baseline-linear", "lightgbm-trial-001", "Final"):
        key = trial_key(rid, step)
        assert key == key.lower() and key.startswith(f"quick-{rid}-") and len(key) <= 128
        assert adapter.validate_python(key) == key  # the same regex as the tracking Identifier
    with pytest.raises(ValueError):
        trial_key(rid, "x" * 200)
    with pytest.raises(ValueError):
        trial_key(rid, "bad step!")
    with pytest.raises(ValueError):
        trial_key("not-a-run-id", "final")
    with pytest.raises(ValueError):
        mlflow_experiment("../x")


def test_quick_paths_layout_and_private_dirs(tmp_path: Path) -> None:
    fp = _fp(tmp_path)
    rid = new_run_id()
    qp = QuickPaths(fp, rid)
    assert qp.run_dir == fp.factory / "quick" / rid
    assert qp.logs_dir == qp.run_dir / "logs" and qp.logs_dir.parent != fp.logs  # not .factory/logs
    assert qp.report_dir == fp.reports / "quick" / rid
    assert qp.frame_path == qp.run_dir / "data" / "frame.parquet"
    assert qp.step_path("split") == qp.run_dir / "steps" / "split.json"
    assert qp.lock_path == fp.locks / f"quick-{rid}.lock"
    assert not qp.exists()
    qp.create_run_dirs()
    for d in (qp.run_dir, qp.steps_dir, qp.data_dir, qp.models_dir, qp.logs_dir):
        assert d.is_dir() and (d.stat().st_mode & 0o777) == 0o700
    assert qp.exists()
    with pytest.raises(FileExistsError):  # a second run with the same id never reuses a directory
        qp.create_run_dirs()
    assert qp.create_report_dir() == qp.report_dir and qp.report_dir.is_dir()
    other = QuickPaths(fp, new_run_id())
    assert other.run_dir != qp.run_dir and other.report_dir != qp.report_dir  # runs are independent


def test_quick_paths_refuse_a_symlinked_quick_root(tmp_path: Path) -> None:
    fp = _fp(tmp_path)
    fp.factory.mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (fp.factory / "quick").symlink_to(elsewhere)
    with pytest.raises(NotADirectoryError):
        QuickPaths(fp, new_run_id()).create_run_dirs()
    assert list(elsewhere.iterdir()) == []


# ============================================================================== A01-S1: the request


def test_request_defaults_and_digest(tmp_path: Path) -> None:
    req = QuickRequest(data="d.csv", target="y")
    assert (req.task, req.trials, req.minutes, req.seed, req.profile) == ("auto", 20, 10, 42, "lite")
    assert req.exclude == () and req.time_column is None and req.group_column is None and req.metric is None
    same = QuickRequest.from_mapping(req.model_dump(mode="json"))
    assert same == req and same.digest() == req.digest()
    assert req.digest().startswith("sha256:")
    assert QuickRequest(data="d.csv", target="y", seed=7).digest() != req.digest()
    assert QuickRequest(data="d.csv", target="y", exclude=["a"]).exclude == ("a",)


def test_request_is_frozen_and_forbids_unknown_options() -> None:
    req = QuickRequest(data="d.csv", target="y")
    with pytest.raises(Exception):
        req.trials = 5  # type: ignore[misc]
    err = _refusal(lambda: QuickRequest(data="d.csv", target="y", resume="x"))
    assert (err.reason, err.exit_code) == (Reason.invalid_argument, 64)


@pytest.mark.parametrize(
    ("kw", "field"),
    [
        ({"trials": 0}, "trials"),
        ({"trials": TRIALS_MAX + 1}, "trials"),
        ({"trials": -3}, "trials"),
        ({"trials": 1.5}, "trials"),
        ({"trials": True}, "trials"),
        ({"trials": "20"}, "trials"),
        ({"minutes": 0}, "minutes"),
        ({"minutes": 241}, "minutes"),  # above the largest profile cap
        ({"seed": -1}, "seed"),
        ({"seed": 2**32}, "seed"),
        ({"seed": 1.0}, "seed"),
        ({"profile": "huge"}, "profile"),
        ({"profile": "LITE"}, "profile"),
        ({"task": "forecast_demo"}, "task"),
        ({"data": ""}, "data"),
        ({"data": 5}, "data"),
        ({"target": ""}, "target"),
        ({"target": None}, "target"),
        ({"exclude": [1]}, "exclude"),
        ({"time_column": ""}, "time_column"),
        ({"metric": ""}, "metric"),
    ],
)
def test_request_refuses_bad_types_and_ranges_with_64(kw: dict[str, Any], field: str) -> None:
    base: dict[str, Any] = {"data": "d.csv", "target": "y"}
    err = _refusal(lambda: QuickRequest(**{**base, **kw}))
    assert (err.reason, err.exit_code) == (Reason.invalid_argument, 64)
    assert field in err.detail["fields"]  # type: ignore[operator]


def test_request_required_options_are_data_and_target() -> None:
    for kw in ({"data": "d.csv"}, {"target": "y"}, {}):
        err = _refusal(lambda kw=kw: QuickRequest(**kw))  # type: ignore[misc]
        assert err.exit_code == 64


def test_request_boundaries_are_accepted() -> None:
    assert QuickRequest(data="d", target="y", trials=TRIALS_MIN, minutes=1, seed=0).trials == 1
    top = QuickRequest(
        data="d", target="y", trials=TRIALS_MAX, minutes=240, seed=2**32 - 1, profile="extended"
    )
    assert (top.trials, top.minutes) == (200, 240)


def test_time_group_conflict_and_other_combinations() -> None:
    err = _refusal(lambda: QuickRequest(data="d", target="y", time_column="t", group_column="g"))
    assert (err.reason, err.exit_code) == (Reason.time_group_conflict, 64)
    assert _refusal(lambda: QuickRequest(data="d", target="y", exclude=["y"])).exit_code == 64
    assert _refusal(lambda: QuickRequest(data="d", target="y", time_column="y")).exit_code == 64
    assert _refusal(lambda: QuickRequest(data="d", target="y", group_column="y")).exit_code == 64
    # a time (or group) column that is also excluded is tolerated: it is still kept for the split
    assert QuickRequest(data="d", target="y", time_column="t", exclude=["t"]).time_column == "t"


def test_request_refusal_never_echoes_a_value() -> None:
    err = _refusal(lambda: QuickRequest(data="d.csv", target="y", trials=CANARY))  # type: ignore[arg-type]
    err2 = _refusal(lambda: QuickRequest(data=CANARY, target="y", profile=CANARY))  # type: ignore[arg-type]
    err3 = _refusal(lambda: QuickRequest(data="d.csv", target=CANARY, exclude=[CANARY]))
    for e in (err, err2, err3):
        assert CANARY not in _everything_about(e)


def test_validate_for_profile_minutes_follow_the_profile_cap() -> None:
    lite = QuickRequest(data="d", target="y", minutes=30)
    assert validate_for_profile(lite).profile == "lite"
    over = QuickRequest(data="d", target="y", minutes=31)
    err = _refusal(lambda: validate_for_profile(over))
    assert (err.reason, err.exit_code) == (Reason.invalid_argument, 64)
    assert validate_for_profile(over, "standard").max_request_minutes == 120
    assert validate_for_profile(
        QuickRequest(data="d", target="y", minutes=240, profile="extended")
    ).profile == ("extended")
    assert _refusal(lambda: validate_for_profile(lite, "nope")).exit_code == 64


def test_resume_request_only_takes_a_run_id() -> None:
    rid = new_run_id()
    assert ResumeRequest(run_id=rid).run_id == rid
    for bad in ("", "x", rid.upper(), rid + "x", "../" + rid):
        err = _refusal(lambda bad=bad: ResumeRequest(run_id=bad))  # type: ignore[misc]
        assert (err.reason, err.exit_code) == (Reason.run_not_found, 64)
    assert _refusal(lambda: ResumeRequest(run_id=rid, data="d.csv")).reason is Reason.run_not_found  # type: ignore[call-arg]


# ============================================================================== A01-S1: metrics


@pytest.mark.parametrize(
    ("task", "metric", "ok"),
    [
        ("regression", "mae", True),
        ("regression", "accuracy", False),
        ("regression", "average_precision", False),
        ("classification", "average_precision", True),  # binary
        ("classification", "macro_f1", True),  # multiclass
        ("classification", "mae", False),
        ("classification", "r2", False),
        ("auto", "mae", True),
        ("auto", "macro_f1", True),
        ("auto", "r2", True),
        ("auto", "bogus", False),
        ("binary", "macro_f1", False),
        ("multiclass", "roc_auc", False),
        ("multiclass", "macro_f1", True),
    ],
)
def test_metric_allowed_matrix(task: str, metric: str, ok: bool) -> None:
    if ok:
        check_metric_allowed(task, metric)
        return
    err = _refusal(lambda: check_metric_allowed(task, metric))
    assert (err.reason, err.exit_code) == (Reason.metric_not_allowed, 64)  # before the run exists
    late = _refusal(lambda: check_metric_allowed(task, metric, decided=True))
    assert late.exit_code == 1  # after the task is decided from the data: the run is kept as failed


def test_metric_tables_defaults_and_directions() -> None:
    assert default_metric("binary") == "average_precision"
    assert default_metric("multiclass") == "macro_f1"
    assert default_metric("regression") == "mae"
    assert set(METRICS_BY_TASK["binary"]) == {"average_precision", "roc_auc", "f1", "log_loss", "accuracy"}
    assert set(METRICS_BY_TASK["multiclass"]) == {"macro_f1", "accuracy", "log_loss"}
    assert set(METRICS_BY_TASK["regression"]) == {"mae", "rmse", "r2"}
    assert {m for m in allowed_metrics("auto") if metric_direction(m) == "minimize"} == {
        "log_loss",
        "mae",
        "rmse",
    }
    check_metric_allowed("auto", None)


# ============================================================================== A01-S1: limits


def test_limits_per_profile_match_the_design_table() -> None:
    mib = 1024**2
    lite, std, ext = (limits_for(p) for p in ("lite", "standard", "extended"))
    assert (lite.max_file_bytes, lite.max_rows, lite.max_columns) == (100 * mib, 500_000, 300)
    assert (std.max_file_bytes, std.max_rows, std.max_columns) == (500 * mib, 2_000_000, 500)
    assert (ext.max_file_bytes, ext.max_rows, ext.max_columns) == (1024 * mib, 5_000_000, 1_000)
    assert (lite.rss_target_gib, std.rss_target_gib, ext.rss_target_gib) == (2.0, 6.0, 10.0)
    assert (lite.storage_cap_gib, std.storage_cap_gib, ext.storage_cap_gib) == (3, 10, 20)
    assert (lite.cpu_threads, std.cpu_threads, ext.cpu_threads) == (2, 4, 4)
    assert (lite.max_trial_minutes, std.max_trial_minutes, ext.max_trial_minutes) == (10, 30, 60)
    assert (lite.max_request_minutes, std.max_request_minutes, ext.max_request_minutes) == (30, 120, 240)
    assert (lite.min_rows, lite.warn_rows) == (50, 200)
    # the figures come from profiles.py (the source), not a copy that can drift
    for name, p in PROFILES.items():
        lim = limits_for(name)
        assert (lim.rss_target_gib, lim.cpu_threads, lim.storage_cap_gib) == (
            p.rss_target_gib,
            p.cpu_threads,
            p.storage_cap_gib,
        )
    assert limits_for(PROFILES["lite"]).profile == "lite"


def test_limits_never_decide_the_number_of_trials() -> None:
    fields = set(Limits.__dataclass_fields__)
    assert not {f for f in fields if "trial" in f and "minutes" not in f}  # no trials cap on Limits
    for profile in ("lite", "standard", "extended"):
        req = QuickRequest(data="d", target="y", trials=TRIALS_MAX, profile=profile)  # type: ignore[arg-type]
        assert validate_for_profile(req).profile == profile  # 200 trials fit every profile
    assert (
        min(PROFILES[p].max_trials_per_request for p in PROFILES) < TRIALS_MAX
    )  # the cases' cap is not applied


def test_unknown_profile_is_a_usage_error() -> None:
    err = _refusal(lambda: limits_for("giant"))
    assert (err.reason, err.exit_code) == (Reason.invalid_argument, 64)


def test_memory_rule_boundary_and_cell_cap() -> None:
    lite = limits_for("lite")
    assert lite.intake_memory_budget_bytes == 1024**3  # half of 2 GiB
    assert lite.memory_cell_cap == 33_554_432  # 1 GiB / 32 bytes per cell
    lite.check_intake_memory(33_554_432, 1)  # exactly at the budget: allowed
    err = _refusal(lambda: lite.check_intake_memory(33_554_433, 1))
    assert (err.reason, err.exit_code) == (Reason.too_large_for_profile, 1)
    # the stricter of the caps and the memory rule wins: 500,000 rows x 300 columns passes the caps
    # but is 150M cells, over the memory rule
    assert lite.max_rows >= 500_000 and lite.max_columns >= 300
    assert _refusal(lambda: lite.check_intake_memory(500_000, 300)).reason is Reason.too_large_for_profile
    lite.check_intake_memory(100_000, 300)  # 30M cells: under
    assert limits_for("standard").memory_cell_cap == 100_663_296
    assert limits_for("extended").memory_cell_cap == 167_772_160


def test_expanded_matrix_rule_is_35_percent() -> None:
    lite = limits_for("lite")
    budget = lite.expanded_matrix_budget_bytes
    assert budget == int(2.0 * 1024**3 * 0.35)
    lite.check_expanded_matrix(budget // 8, 1)
    assert (
        _refusal(lambda: lite.check_expanded_matrix(budget // 8 + 1, 1)).reason
        is Reason.too_large_for_profile
    )


def test_storage_check_counts_the_factory_and_the_estimate(proj: FactoryPaths) -> None:
    lite = limits_for("lite")
    cap = lite.storage_cap_bytes
    assert cap == 3 * 1024**3
    lite.check_storage(proj, 10, used_bytes=cap - 10)
    err = _refusal(lambda: lite.check_storage(proj, 11, used_bytes=cap - 10))
    assert (err.reason, err.exit_code) == (Reason.storage_cap_reached, 1)
    # measured size of .factory (regular files below it): a cap of 0 GiB refuses any non-empty tree
    (proj.factory / "x.bin").write_bytes(b"1234")
    tiny = replace(lite, storage_cap_gib=0)
    assert _refusal(lambda: tiny.check_storage(proj, 1)).reason is Reason.storage_cap_reached


# ============================================================================== errors and redaction


EXPECTED_EXIT = {
    "path_refused": 1,
    "header_missing": 1,
    "too_few_rows": 1,
    "encoding_unreadable": 1,
    "split_too_small": 1,
    "class_too_small": 1,
    "group_split_unbalanced": 1,
    "split_invariant_violated": 1,
    "too_many_classes": 1,
    "single_class": 1,
    "too_large_for_profile": 1,
    "storage_cap_reached": 1,
    "no_model": 1,
    "test_already_used": 1,
    "run_corrupt": 1,
    "code_changed": 1,
    "not_resumable": 1,
    "kill_switch_unknown": 1,
    "internal_error": 1,
    "column_not_found": 64,
    "metric_not_allowed": 64,
    "time_group_conflict": 64,
    "resume_with_args": 64,
    "run_not_found": 64,
    "kill_switch_set": 75,
    "lease_busy": 73,
    # codes the design table of section 5.12 does not list yet (the code keeps them)
    "datetime_unparsed": 1,
    "unreadable_file": 1,
    "invalid_argument": 64,
}


@pytest.mark.parametrize(("code", "exit_code"), sorted(EXPECTED_EXIT.items()))
def test_every_reason_code_of_the_design_has_its_exit_code(code: str, exit_code: int) -> None:
    err = QuickError(code)
    assert err.reason.value == code and err.exit_code == exit_code == DEFAULT_EXIT[Reason(code)]


def test_every_reason_has_an_exit_code_and_exit_codes_are_checked() -> None:
    assert set(DEFAULT_EXIT) == set(Reason)
    assert set(EXPECTED_EXIT) == {
        r.value for r in Reason
    }  # a new reason code needs its exit code stated here
    for bad in (0, 2, 3 + 1, 65, 74, 255):
        with pytest.raises(ValueError):
            QuickError(Reason.path_refused, bad)
    assert QuickError(Reason.metric_not_allowed, 1).exit_code == 1  # after the task is decided
    assert QuickError(Reason.path_refused, 3).exit_code == 3  # outside the project
    with pytest.raises(ValueError):
        QuickError("not_a_reason")


def test_exclusion_and_warning_codes_follow_the_design() -> None:
    assert [r.value for r in EXCLUSION_PRIORITY] == [
        "user_excluded",
        "split_key",
        "high_missing",
        "constant",
        "id_like",
        "text_like",
        "datetime_unparsed",
    ]
    assert {r.value for r in ExclusionReason} == {
        *(r.value for r in EXCLUSION_PRIORITY),
        "target_reproduction",
    }
    assert {w.value for w in WarningCode} == {
        "leak_suspect",
        "class_imbalance",
        "small_data",
        "duplicate_rows",
        "numeric_as_class",
        "many_missing",
        "screen_time_cut",
        "booster_unavailable",
        "family_unavailable",
        "family_skipped_budget",
        "trial_failed",
        "family_failed",
        "no_trials_completed",
    }


def test_quick_error_detail_keeps_only_safe_values() -> None:
    err = QuickError(
        Reason.column_not_found,
        option="target",
        column="plain_name",
        rows=5,
        flag=True,
        nothing=None,
        ratio=0.5,
        bad=float("nan"),
        evil=f"{CANARY}\n<script>",
        obj=object(),
        items=["ok", f"{CANARY}!"],
    )
    assert err.detail["column"] == "plain_name" and err.detail["rows"] == 5 and err.detail["flag"] is True
    assert (
        err.detail["bad"] is None and err.detail["evil"] == "<redacted>" and err.detail["obj"] == "<redacted>"
    )
    assert err.detail["items"] == ["ok", "<redacted>"]
    assert CANARY not in _everything_about(err) and "<script>" not in _everything_about(err)
    assert "column_not_found" in str(err) and "option=target" in str(err)
    assert err.as_dict()["exit_code"] == 64
    dropped = QuickError(Reason.path_refused, **{"Bad Key": 1, "ok_key": 2})
    assert "Bad Key" not in dropped.detail and dropped.detail["ok_key"] == 2


@pytest.mark.parametrize(
    ("name", "shown"),
    [
        ("amount", True),
        ("Total Amount (usd)", False),  # parentheses are outside the alphabet
        ("total_amount.v2-x y", True),
        ("a", True),
        ("x" * 80, True),
        ("x" * 81, False),
        ("", False),
        ("tab\there", False),
        ("new\nline", False),
        ("quote'name", False),
        ("<b>", False),
        ("日本語", False),
        ("naïve", False),
        ("a;b", False),
        ("abc\n", False),  # a trailing newline must not slip through `$`
    ],
)
def test_safe_column_name_rule(name: str, shown: bool) -> None:
    assert safe_column_name(name, 7) == (name if shown else "col_7")


def test_safe_column_names_are_positional_and_deterministic() -> None:
    names = ["ok", "bad name!", "fine_2", "ünï", 5, None]
    out = safe_column_names(names)
    assert out == ["ok", "col_1", "fine_2", "col_3", "col_4", "col_5"]
    assert out == safe_column_names(names)  # the replacement carries nothing of the name
    assert safe_column_name(object(), 0) == "col_0"


def test_safe_class_labels_follow_the_label_rule() -> None:
    assert safe_class_labels(["yes", "no"]) == ["yes", "no"]
    assert safe_class_labels(["a b", "x" * 40, "y" * 41, "bad!", "tab\t"]) == [
        "a b",
        "x" * 40,
        "class_2",
        "class_3",
        "class_4",
    ]
    assert safe_class_labels([f"c{i}" for i in range(20)]) == [f"c{i}" for i in range(20)]
    assert safe_class_labels([f"c{i}" for i in range(21)]) == [f"class_{i}" for i in range(21)]
    # numbers and bools are shown through their str() (so integer 0/1 targets keep their labels) ...
    assert safe_class_labels([0, 1]) == ["0", "1"]
    assert safe_class_labels([np.int64(3), np.float64(1.5), True, 2.0]) == ["3", "1.5", "True", "2.0"]
    assert safe_class_labels([10**41, -1, float("nan"), float("inf")]) == [
        "class_0",
        "-1",
        "class_2",
        "class_3",
    ]

    # ... any other object has no safe text: it is replaced, whatever its str() says
    class Sneaky:
        def __str__(self) -> str:
            return "looks_fine"

    assert safe_class_labels([Sneaky(), None, b"bytes", (1, 2)]) == [f"class_{k}" for k in range(4)]
    assert safe_class_labels(list(range(21))) == [f"class_{k}" for k in range(21)]  # more than 20 classes


# ============================================================================== A01-S2: the path


def test_check_data_path_accepts_the_four_extensions(proj: FactoryPaths, tmp_path: Path) -> None:
    df = _frame(60)
    ok = [
        _csv(tmp_path / "a.csv", df),
        _csv(tmp_path / "b.tsv", df, "\t"),
        _csv(tmp_path / "C.CSV", df),  # an upper-case extension is accepted
    ]
    for name in ("p.parquet", "q.pq"):
        df.to_parquet(tmp_path / name)
        ok.append(tmp_path / name)
    for path in ok:
        assert intake.check_data_path(path, proj) == path.resolve()
    assert intake.file_format(Path("x.TSV")) == "tsv"
    assert intake.file_format(Path("x.pq")) == "parquet"


@pytest.mark.parametrize("name", ["a.txt", "a.xlsx", "a.json", "a", "a.csv.gz", "a.parquet.bak", "csv"])
def test_check_data_path_refuses_other_extensions(proj: FactoryPaths, tmp_path: Path, name: str) -> None:
    target = tmp_path / name
    target.write_text("a,b\n1,2\n")
    err = _refusal(lambda: intake.check_data_path(target, proj))
    assert (err.reason, err.exit_code, err.detail["why"]) == (Reason.path_refused, 1, "extension")


def test_check_data_path_refuses_missing_directory_fifo(proj: FactoryPaths, tmp_path: Path) -> None:
    for target, why in (
        (tmp_path / "missing.csv", "not_a_file"),
        (tmp_path, None),  # a directory: refused by extension first
    ):
        err = _refusal(lambda target=target: intake.check_data_path(target, proj))  # type: ignore[misc]
        assert err.reason is Reason.path_refused
        if why:
            assert err.detail["why"] == why
    adir = tmp_path / "dir.csv"
    adir.mkdir()
    assert _refusal(lambda: intake.check_data_path(adir, proj)).detail["why"] == "not_a_regular_file"
    fifo = tmp_path / "pipe.csv"
    os.mkfifo(fifo)
    assert _refusal(lambda: intake.check_data_path(fifo, proj)).detail["why"] == "not_a_regular_file"


def test_check_data_path_refuses_a_symlink_even_to_a_good_file(proj: FactoryPaths, tmp_path: Path) -> None:
    real = _csv(tmp_path / "real.csv", _frame(60))
    link = tmp_path / "link.csv"
    link.symlink_to(real)
    err = _refusal(lambda: intake.check_data_path(link, proj))
    assert (err.reason, err.detail["why"]) == (Reason.path_refused, "symlink")
    dangling = tmp_path / "dangling.csv"
    dangling.symlink_to(tmp_path / "nowhere.csv")
    assert _refusal(lambda: intake.check_data_path(dangling, proj)).reason is Reason.path_refused
    # the open itself also refuses a link (a swap between the check and the open)
    assert _refusal(lambda: intake._open_regular(link)).reason is Reason.path_refused


def test_check_data_path_resolves_a_linked_directory_but_still_checks_where_it_lands(
    proj: FactoryPaths, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    _csv(outside / "d.csv", _frame(60))
    (tmp_path / "linkdir").symlink_to(outside)
    assert intake.check_data_path(tmp_path / "linkdir" / "d.csv", proj) == (outside / "d.csv").resolve()
    # a directory link that lands inside .factory is refused by its realpath
    inside = proj.raw / "set"
    inside.mkdir(parents=True)
    _csv(inside / "d.csv", _frame(60))
    (tmp_path / "sneaky").symlink_to(inside)
    err = _refusal(lambda: intake.check_data_path(tmp_path / "sneaky" / "d.csv", proj))
    assert (err.reason, err.detail["why"]) == (Reason.path_refused, "inside_factory")


@pytest.mark.parametrize(
    "sub",
    [
        ("data", "raw"),
        ("operator",),
        ("data", "derived"),
        ("data", "labels"),
        ("data", "splits"),
        ("quick", "20261128-3f2a9c1e-5b7d-4e21-9a8c-0d4e6f1a2b3c", "data"),
        ("reports",),
        (),  # directly under .factory
    ],
)
def test_check_data_path_refuses_anything_under_factory(proj: FactoryPaths, sub: tuple[str, ...]) -> None:
    folder = proj.factory.joinpath(*sub)
    folder.mkdir(parents=True, exist_ok=True)
    target = _csv(folder / "d.csv", _frame(60))
    err = _refusal(lambda: intake.check_data_path(target, proj))
    assert (err.reason, err.exit_code, err.detail["why"]) == (Reason.path_refused, 1, "inside_factory")


def test_check_data_path_refuses_any_dot_factory_directory_and_the_operator_area(
    proj: FactoryPaths, tmp_path: Path
) -> None:
    other = tmp_path / "other-project" / ".factory" / "data"
    other.mkdir(parents=True)
    target = _csv(other / "d.csv", _frame(60))
    assert _refusal(lambda: intake.check_data_path(target, proj)).detail["why"] == "inside_factory"
    # the relative form of a path inside the project is resolved before it is judged
    proj.operator.mkdir(parents=True)
    secret = _csv(proj.operator / "tokens.csv", _frame(60))
    cwd = os.getcwd()
    os.chdir(proj.root)
    try:
        err = _refusal(lambda: intake.check_data_path(Path(".factory/operator/tokens.csv"), proj))
    finally:
        os.chdir(cwd)
    assert err.reason is Reason.path_refused and secret.exists()


def test_check_data_path_refuses_a_hard_link_to_a_file_inside_factory(
    proj: FactoryPaths, tmp_path: Path
) -> None:
    inside = _csv(proj.factory / "held.csv", _frame(60))
    outside = tmp_path / "hardlink.csv"
    os.link(inside, outside)
    err = _refusal(lambda: intake.check_data_path(outside, proj))
    assert (err.reason, err.detail["why"]) == (Reason.path_refused, "same_inode_as_factory_file")
    # a file with two links, none inside .factory, is fine
    solo = _csv(tmp_path / "solo.csv", _frame(60))
    os.link(solo, tmp_path / "solo2.csv")
    assert intake.check_data_path(solo, proj) == solo.resolve()


def test_hard_link_scan_is_bounded_and_refuses_when_it_cannot_rule_the_link_out(
    proj: FactoryPaths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for i in range(5):
        (proj.factory / f"f{i}").write_text("x")
    solo = _csv(tmp_path / "solo.csv", _frame(60))
    os.link(solo, tmp_path / "solo2.csv")
    monkeypatch.setattr(intake, "_INODE_SCAN_LIMIT", 2)
    assert _refusal(lambda: intake.check_data_path(solo, proj)).detail["why"] == "inode_scan_limit"


# ============================================================================== A01-S2: the header


class CountingRaw(io.RawIOBase):
    """A raw stream over bytes that counts how much was read: shows that a check read only a prefix."""

    def __init__(self, data: bytes) -> None:
        self._buf = io.BytesIO(data)
        self.read_bytes = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        return self._buf.seek(offset, whence)

    def tell(self) -> int:
        return self._buf.tell()

    def readinto(self, b: Any) -> int:
        data = self._buf.read(len(b))
        b[: len(data)] = data
        self.read_bytes += len(data)
        return len(data)


def test_read_header_csv_tsv_parquet_and_bom(tmp_path: Path) -> None:
    df = _frame(60)
    assert intake.read_header(_csv(tmp_path / "a.csv", df)) == ["amount", "count", "kind", "y"]
    assert intake.read_header(_csv(tmp_path / "a.tsv", df, "\t")) == ["amount", "count", "kind", "y"]
    df.to_parquet(tmp_path / "a.parquet")
    assert intake.read_header(tmp_path / "a.parquet") == ["amount", "count", "kind", "y"]
    bom = tmp_path / "bom.csv"
    bom.write_bytes(b"\xef\xbb\xbfx,y\n1,2\n")
    assert intake.read_header(bom) == ["x", "y"]  # a BOM is not part of the first column name
    quoted = tmp_path / "q.csv"
    quoted.write_text('"a,b",c\n1,2\n')
    assert intake.read_header(quoted) == ["a,b", "c"]


def test_read_header_reads_only_a_prefix_of_a_large_file() -> None:
    body = b"id,value,label\n" + b"".join(b"%d,%d.5,%d\n" % (i, i, i % 2) for i in range(300_000))
    raw = CountingRaw(body)
    stream = io.BufferedReader(raw, buffer_size=4096)
    assert intake._csv_header(stream, ",") == ["id", "value", "label"]  # type: ignore[arg-type]
    assert len(body) > 4_000_000 and raw.read_bytes <= 64 * 1024  # header only; the data rows are not read


@pytest.mark.parametrize(
    "content",
    [b"", b"\n", b"   \n1,2\n", b",,\n1,2\n", b"1,2,3\n4,5,6\n", b"1.5,2e3,-4\n"],
)
def test_csv_without_a_header_row_is_header_missing(tmp_path: Path, content: bytes) -> None:
    f = tmp_path / "x.csv"
    f.write_bytes(content)
    err = _refusal(lambda: intake.read_header(f))
    assert (err.reason, err.exit_code) == (Reason.header_missing, 1)


def test_header_with_one_text_name_is_a_header(tmp_path: Path) -> None:
    f = tmp_path / "x.csv"
    f.write_text("1,two,3\n4,5,6\n")  # one non-numeric field: a header (the numbers are names)
    assert intake.read_header(f) == ["1", "two", "3"]


def test_header_encoding_and_parse_errors_have_reason_codes_and_no_text(tmp_path: Path) -> None:
    f = tmp_path / "x.csv"
    f.write_bytes(b"caf\xe9_" + CANARY.encode() + b",b\n1,2\n")  # latin-1, not utf-8
    err = _refusal(lambda: intake.read_header(f))
    assert (err.reason, err.exit_code) == (Reason.encoding_unreadable, 1)
    assert CANARY not in _everything_about(err)
    big = tmp_path / "big.csv"
    big.write_text(CANARY * 40000 + ",b\n1,2\n")  # a field above the csv module's size limit
    err2 = _refusal(lambda: intake.read_header(big))
    assert err2.reason is Reason.unreadable_file and CANARY not in _everything_about(err2)


def test_unreadable_parquet_is_mapped_without_the_library_text(tmp_path: Path) -> None:
    bad = tmp_path / "bad.parquet"
    bad.write_bytes(b"PAR1" + CANARY.encode() * 10)
    err = _refusal(lambda: intake.read_header(bad))
    assert (err.reason, err.exit_code) == (Reason.unreadable_file, 1)
    assert CANARY not in _everything_about(err)


def test_validate_columns_uses_the_header_only_and_names_the_option(tmp_path: Path) -> None:
    header = ["amount", "count", "kind", "y"]
    intake.validate_columns(QuickRequest(data="d", target="y", exclude=["count"]), header)
    for kw, option in (
        ({"target": "nope"}, "target"),
        ({"time_column": "nope"}, "time_column"),
        ({"group_column": "nope"}, "group_column"),
        ({"exclude": ["amount", "nope"]}, "exclude"),
    ):
        req = QuickRequest(data="d", **{"target": "y", **kw})
        err = _refusal(lambda req=req: intake.validate_columns(req, header))  # type: ignore[misc]
        assert (err.reason, err.exit_code, err.detail["option"]) == (Reason.column_not_found, 64, option)
        assert err.detail["column"] == "nope"  # a safe name may be shown
    hostile = f"{CANARY}\n<img src=x>"
    err2 = _refusal(lambda: intake.validate_columns(QuickRequest(data="d", target=hostile), header))
    assert err2.reason is Reason.column_not_found and err2.detail["column"] is None
    assert CANARY not in _everything_about(err2)


def test_duplicate_header_names_are_refused(proj: FactoryPaths, tmp_path: Path) -> None:
    f = tmp_path / "dup.csv"
    f.write_text("a,a,y\n" + "1,2,0\n" * 60)
    err = _refusal(lambda: intake.load_frame(f, _req(f), limits_for("lite"), proj))
    assert (err.reason, err.detail["why"]) == (Reason.unreadable_file, "duplicate_columns")


def test_used_columns_keep_file_order_and_the_split_columns() -> None:
    header = ["id", "t", "g", "a", "b", "y"]
    req = QuickRequest(data="d", target="y", exclude=["id", "a"], time_column="t")
    assert intake.used_columns(req, header) == ["t", "g", "b", "y"]
    req2 = QuickRequest(
        data="d", target="y", exclude=["t"], time_column="t"
    )  # a split column survives --exclude
    assert intake.used_columns(req2, header) == ["id", "t", "g", "a", "b", "y"]


# ============================================================================== A01-S2: loading


def test_load_csv_reads_used_columns_counts_and_hashes_the_bytes(proj: FactoryPaths, tmp_path: Path) -> None:
    df = _frame(300)
    f = _csv(tmp_path / "d.csv", df)
    req = _req(f, exclude=["count"])
    frame, facts = intake.load_frame(f, req, limits_for("lite"), proj)
    assert list(frame.columns) == ["amount", "kind", "y"]  # file order, --exclude dropped, nothing else
    assert len(frame) == 300 and frame["y"].tolist() == df["y"].tolist()
    assert facts.input_format == "csv" and facts.n_rows == 300
    assert (facts.n_columns_file, facts.n_columns_used) == (4, 3)
    assert facts.dtype_counts == {"numeric": 2, "bool": 0, "datetime": 0, "object": 1}
    assert facts.data_sha256 == "sha256:" + hashlib.sha256(f.read_bytes()).hexdigest()
    assert facts.file_bytes == f.stat().st_size and facts.warnings == ()
    assert facts.frame_digest is None  # filled by the step that writes the copy
    assert facts.digest() == facts.digest().lower() and facts.digest().startswith("sha256:")


def test_load_tsv_and_parquet_give_the_same_frame(proj: FactoryPaths, tmp_path: Path) -> None:
    df = _frame(120)
    lim = limits_for("lite")
    csv_f, tsv_f = _csv(tmp_path / "a.csv", df), _csv(tmp_path / "a.tsv", df, "\t")
    df.to_parquet(tmp_path / "a.parquet")
    df.to_parquet(tmp_path / "a.pq")
    frames = {}
    for p in (csv_f, tsv_f, tmp_path / "a.parquet", tmp_path / "a.pq"):
        frame, facts = intake.load_frame(p, _req(p), lim, proj)
        assert facts.n_rows == 120 and list(frame.columns) == list(df.columns)
        frames[p.suffix] = frame
    assert facts.input_format == "parquet"
    pd.testing.assert_frame_equal(frames[".csv"], frames[".tsv"])
    assert frames[".parquet"]["y"].tolist() == df["y"].tolist()
    np.testing.assert_allclose(frames[".parquet"]["amount"], df["amount"])


def test_unnamed_index_column_in_a_csv_is_readable(proj: FactoryPaths, tmp_path: Path) -> None:
    f = tmp_path / "idx.csv"
    _frame(80).to_csv(f)  # pandas writes an empty first header cell
    frame, facts = intake.load_frame(f, _req(f), limits_for("lite"), proj)
    assert facts.n_columns_file == 5 and "" in frame.columns
    assert safe_column_name("", 0) == "col_0"  # shown as col_<position>


def test_time_and_group_columns_are_kept_even_when_excluded(proj: FactoryPaths, tmp_path: Path) -> None:
    df = _frame(100, t=np.arange(100), g=np.arange(100) % 7)
    f = _csv(tmp_path / "d.csv", df)
    frame, _ = intake.load_frame(
        f, _req(f, time_column="t", exclude=["t", "g", "count"]), limits_for("lite"), proj
    )
    assert list(frame.columns) == ["amount", "kind", "y", "t"]


def test_small_data_warning_at_199_but_not_200(proj: FactoryPaths, tmp_path: Path) -> None:
    lim = limits_for("lite")
    f199 = _csv(tmp_path / "a.csv", _frame(199))
    f200 = _csv(tmp_path / "b.csv", _frame(200))
    assert [w.code for w in intake.load_frame(f199, _req(f199), lim, proj)[1].warnings] == [
        WarningCode.small_data
    ]
    assert intake.load_frame(f200, _req(f200), lim, proj)[1].warnings == ()


def test_minimum_rows_is_50(proj: FactoryPaths, tmp_path: Path) -> None:
    lim = limits_for("lite")
    f49, f50 = _csv(tmp_path / "a.csv", _frame(49)), _csv(tmp_path / "b.csv", _frame(50))
    err = _refusal(lambda: intake.load_frame(f49, _req(f49), lim, proj))
    assert (err.reason, err.exit_code, err.detail["rows"]) == (Reason.too_few_rows, 1, 49)
    assert intake.load_frame(f50, _req(f50), lim, proj)[1].n_rows == 50
    header_only = tmp_path / "h.csv"
    header_only.write_text("a,y\n")
    assert (
        _refusal(lambda: intake.load_frame(header_only, _req(header_only), lim, proj)).reason
        is Reason.too_few_rows
    )


def test_load_refuses_a_missing_column_before_reading_rows(
    proj: FactoryPaths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = _csv(tmp_path / "d.csv", _frame(80))
    monkeypatch.setattr(intake, "_count_csv_rows", lambda *a, **k: pytest.fail("rows were counted"))
    monkeypatch.setattr(intake, "_read_used", lambda *a, **k: pytest.fail("the data was read"))
    err = _refusal(lambda: intake.load_frame(f, _req(f, target="nope"), limits_for("lite"), proj))
    assert (err.reason, err.exit_code) == (Reason.column_not_found, 64)


def _no_load(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        intake, "_read_used", lambda *a, **k: pytest.fail("the data was loaded before a limit")
    )


def test_file_size_cap_is_checked_before_anything_is_read(
    proj: FactoryPaths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = _csv(tmp_path / "d.csv", _frame(100))
    _no_load(monkeypatch)
    monkeypatch.setattr(intake, "_csv_header", lambda *a, **k: pytest.fail("the file was opened for reading"))
    lim = replace(limits_for("lite"), max_file_bytes=f.stat().st_size - 1)
    err = _refusal(lambda: intake.load_frame(f, _req(f), lim, proj))
    assert (err.reason, err.exit_code, err.detail["limit"]) == (Reason.too_large_for_profile, 1, "file_bytes")
    ok = replace(limits_for("lite"), max_file_bytes=f.stat().st_size)
    monkeypatch.undo()
    assert intake.load_frame(f, _req(f), ok, proj)[1].n_rows == 100  # exactly at the cap is allowed


def test_column_cap(proj: FactoryPaths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    f = _csv(tmp_path / "d.csv", _frame(100))
    _no_load(monkeypatch)
    lim = replace(limits_for("lite"), max_columns=3)
    err = _refusal(lambda: intake.load_frame(f, _req(f), lim, proj))
    assert (err.reason, err.detail["limit"], err.detail["columns"]) == (
        Reason.too_large_for_profile,
        "columns",
        4,
    )
    monkeypatch.undo()
    assert intake.load_frame(f, _req(f), replace(lim, max_columns=4), proj)[1].n_columns_file == 4


def test_row_cap_csv_is_a_bomb_refused_without_loading(
    proj: FactoryPaths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = _csv(tmp_path / "d.csv", _frame(2000))
    _no_load(monkeypatch)
    lim = replace(limits_for("lite"), max_rows=100)
    err = _refusal(lambda: intake.load_frame(f, _req(f), lim, proj, chunk_rows=50))
    assert (err.reason, err.exit_code, err.detail["limit"]) == (Reason.too_large_for_profile, 1, "rows")
    monkeypatch.undo()
    exact = replace(limits_for("lite"), max_rows=2000)
    assert intake.load_frame(f, _req(f), exact, proj, chunk_rows=50)[1].n_rows == 2000  # at the cap: allowed


def test_csv_row_count_stops_at_the_cap_plus_one_and_reads_a_prefix() -> None:
    body = b"id,value,label\n" + b"".join(b"%d,%d.5,%d\n" % (i, i, i % 2) for i in range(200_000))
    raw = CountingRaw(body)
    stream = io.BufferedReader(raw, buffer_size=8192)
    counted = intake._count_csv_rows(stream, ",", ["id", "value", "label"], cap=1000, chunk_rows=500)  # type: ignore[arg-type]
    assert counted == 1001  # cap + 1: more than the cap, and no more is counted
    assert raw.read_bytes < len(body) * 0.10  # the rest of a 3 MB file was never read
    raw2 = CountingRaw(body)
    full = intake._count_csv_rows(  # type: ignore[arg-type]
        io.BufferedReader(raw2, buffer_size=8192),
        ",",
        ["id", "value", "label"],
        cap=10**9,
        chunk_rows=50_000,
    )
    assert full == 200_000  # under the cap: the exact count


def test_row_cap_parquet_comes_from_metadata(
    proj: FactoryPaths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _frame(500).to_parquet(tmp_path / "d.parquet")
    p = tmp_path / "d.parquet"
    _no_load(monkeypatch)
    lim = replace(limits_for("lite"), max_rows=499)
    err = _refusal(lambda: intake.load_frame(p, _req(p), lim, proj))
    assert (err.reason, err.detail["limit"]) == (Reason.too_large_for_profile, "rows")


def test_parquet_uncompressed_size_from_metadata_is_a_bomb_guard(
    proj: FactoryPaths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # long text cells: the rows x columns x 32 estimate is small, the bytes of the columns are not
    rng = np.random.default_rng(1)
    text = ["".join(rng.choice(list("0123456789abcdef"), 100)) for _ in range(20_000)]
    df = pd.DataFrame({"x": text, "y": np.arange(20_000) % 2})
    p = tmp_path / "z.parquet"
    df.to_parquet(p)
    with open(p, "rb") as fh:
        rows, uncompressed, nested = intake._parquet_facts(fh, ["x", "y"])
    assert rows == 20_000 and not nested and uncompressed > 1_000_000
    lite = limits_for("lite")
    estimate = lite.estimated_intake_bytes(rows, 2)
    assert estimate < uncompressed  # the memory estimate alone would let this through
    _no_load(monkeypatch)
    budget_gib = 2 * ((estimate + uncompressed) // 2) / 1024**3  # a budget between the two
    tight = replace(lite, rss_target_gib=budget_gib)
    assert estimate <= tight.intake_memory_budget_bytes < uncompressed
    err = _refusal(lambda: intake.load_frame(p, _req(p), tight, proj))
    assert (err.reason, err.detail["limit"]) == (Reason.too_large_for_profile, "uncompressed_bytes")


def test_a_csv_row_with_more_fields_than_the_header_is_refused_not_shifted(
    proj: FactoryPaths, tmp_path: Path
) -> None:
    """pandas drops extra fields silently when some columns are read: the counting pass reads all."""
    f = tmp_path / "r.csv"
    f.write_text("a,b,y\n" + "1,2,0\n" * 60 + "1,2,0,9,9,9\n" + "1,2,1\n" * 5)
    err = _refusal(lambda: intake.load_frame(f, _req(f, exclude=["b"]), limits_for("lite"), proj))
    assert (err.reason, err.exit_code) == (Reason.unreadable_file, 1)
    assert err.__cause__ is None and err.__suppress_context__  # the parser's own message is not chained


def test_estimated_memory_rule_applies_at_intake(
    proj: FactoryPaths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = _csv(tmp_path / "d.csv", _frame(60))  # 60 rows x 4 columns x 32 bytes = 7680
    _no_load(monkeypatch)
    lim = replace(limits_for("lite"), rss_target_gib=0.00001)  # budget 5368 bytes
    err = _refusal(lambda: intake.load_frame(f, _req(f), lim, proj))
    assert (err.reason, err.exit_code, err.detail["limit"]) == (
        Reason.too_large_for_profile,
        1,
        "estimated_memory",
    )
    # --exclude columns are not counted: 60 x 2 x 32 = 3840 fits the same budget
    monkeypatch.undo()
    assert intake.load_frame(f, _req(f, exclude=["amount", "count"]), lim, proj)[1].n_columns_used == 2


def test_storage_cap_is_checked_before_the_data_is_loaded(
    proj: FactoryPaths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = _csv(tmp_path / "d.csv", _frame(100))
    _no_load(monkeypatch)
    (proj.factory / "filler.bin").write_bytes(b"x" * 10)
    lim = replace(limits_for("lite"), storage_cap_gib=0)
    err = _refusal(lambda: intake.load_frame(f, _req(f), lim, proj))
    assert (err.reason, err.exit_code) == (Reason.storage_cap_reached, 1)


def test_nested_parquet_columns_are_refused(proj: FactoryPaths, tmp_path: Path) -> None:
    df = pd.DataFrame({"y": np.arange(80) % 2, "lst": [[1, 2]] * 80, "ok": np.arange(80)})
    p = tmp_path / "n.parquet"
    df.to_parquet(p)
    err = _refusal(lambda: intake.load_frame(p, _req(p), limits_for("lite"), proj))
    assert (err.reason, err.detail["why"]) == (Reason.unreadable_file, "nested_column")
    ok = intake.load_frame(p, _req(p, exclude=["lst"]), limits_for("lite"), proj)  # excluded: not read
    assert list(ok[0].columns) == ["y", "ok"]


def test_ragged_csv_and_bad_encoding_in_the_body_leak_nothing(proj: FactoryPaths, tmp_path: Path) -> None:
    lim = limits_for("lite")
    ragged = tmp_path / "r.csv"
    ragged.write_text("a,b,y\n" + "1,2,0\n" * 60 + f"1,{CANARY},0,9,9,9\n" + "1,2,1\n" * 5)
    err = _refusal(lambda: intake.load_frame(ragged, _req(ragged), lim, proj))
    assert err.exit_code == 1 and err.reason is Reason.unreadable_file
    assert CANARY not in _everything_about(err)
    latin = tmp_path / "l.csv"
    latin.write_bytes(b"a,b,y\n" + b"1,2,0\n" * 60 + b"1,caf\xe9_" + CANARY.encode() + b",1\n")
    err2 = _refusal(lambda: intake.load_frame(latin, _req(latin), lim, proj))
    assert (err2.reason, err2.exit_code) == (Reason.encoding_unreadable, 1)
    assert CANARY not in _everything_about(err2)
    assert err2.__cause__ is None and err2.__suppress_context__  # `from None`: no chained library text


def test_intake_refusals_are_the_only_exceptions_that_leave_and_never_chain(
    proj: FactoryPaths, tmp_path: Path
) -> None:
    """Whatever the failure, the exception that leaves intake is a QuickError with no chained cause."""
    lim = limits_for("lite")
    cases = []
    bad_parquet = tmp_path / "b.parquet"
    bad_parquet.write_bytes(b"not parquet" + CANARY.encode())
    cases.append(bad_parquet)
    empty = tmp_path / "e.csv"
    empty.write_text("")
    cases.append(empty)
    for path in cases:
        err = _refusal(lambda path=path: intake.load_frame(path, _req(path), lim, proj))  # type: ignore[misc]
        assert err.__cause__ is None and (err.__context__ is None or err.__suppress_context__)
        assert CANARY not in _everything_about(err)


# ======================================================================= canary: nothing of the data leaves


def _canary_frame(n: int = 120) -> pd.DataFrame:
    return _frame(
        n,
        secret_id=[f"{CANARY}-id-{i}" for i in range(n)],
        city=np.where(np.arange(n) % 2 == 0, f"{CANARY}-Paris", f"{CANARY}-Oslo"),
        note=f"{CANARY} free text",
    )


def test_canary_values_never_reach_a_result_or_a_digest_input(proj: FactoryPaths, tmp_path: Path) -> None:
    f = _csv(tmp_path / "d.csv", _canary_frame())
    frame, facts = intake.load_frame(f, _req(f), limits_for("lite"), proj)
    assert CANARY in frame["city"].iloc[0]  # the data itself holds it (it is the data)
    dumped = facts.model_dump_json()
    assert CANARY not in dumped
    assert set(facts.model_dump()) == {
        "input_format",
        "file_bytes",
        "n_rows",
        "n_columns_file",
        "n_columns_used",
        "dtype_counts",
        "data_sha256",
        "frame_digest",
        "warnings",
    }  # counts and one digest: no name, no value
    assert CANARY not in repr(_req(f))  # the request holds the typed path and target only


@pytest.mark.parametrize(
    "scenario",
    [
        "column_missing",
        "bad_target_name",
        "too_few",
        "too_many_rows",
        "bad_ext",
        "encoding",
        "ragged",
        "storage",
    ],
)
def test_no_canary_in_any_refusal(proj: FactoryPaths, tmp_path: Path, scenario: str) -> None:
    lim = limits_for("lite")
    df = _canary_frame(60)
    f = _csv(tmp_path / "d.csv", df)
    req = _req(f)
    if scenario == "column_missing":
        req = _req(f, target=f"{CANARY} nope!")
    elif scenario == "bad_target_name":
        req = _req(f, exclude=[f"{CANARY}\n<b>"])
    elif scenario == "too_few":
        f = _csv(tmp_path / "s.csv", df.head(10))
        req = _req(f)
    elif scenario == "too_many_rows":
        lim = replace(lim, max_rows=10)
    elif scenario == "bad_ext":
        f = tmp_path / f"{CANARY}.txt"
        f.write_text("a,y\n1,2\n")
        req = _req(f)
    elif scenario == "encoding":
        f.write_bytes(f.read_bytes() + b"x,\xff" + CANARY.encode() + b"\n")
    elif scenario == "ragged":
        f.write_text(f.read_text() + f"1,2,{CANARY},4,5,6,7,8\n")
    else:
        lim = replace(lim, storage_cap_gib=0)
        (proj.factory / "x").write_bytes(b"1")
    err = _refusal(lambda: intake.load_frame(f, req, lim, proj))
    assert CANARY not in _everything_about(err)
    assert isinstance(err, QuickError) and err.exit_code in (1, 64)
    assert err.__cause__ is None and (err.__context__ is None or err.__suppress_context__)  # nothing chained


# ======================================================================= review fixes: the path (M1, m5)


def _spelling_exists(root: Path, spelling: str) -> bool:
    """True when `spelling` names the `.factory` directory too (a case-insensitive volume)."""
    return (root / spelling).exists()


@pytest.mark.parametrize("spelling", [".FACTORY", ".Factory", ".fACTORY"])
@pytest.mark.parametrize("sub", [("data", "labels"), ("data", "raw"), ("operator",), ()])
def test_check_data_path_refuses_the_factory_spelled_in_another_case(
    proj: FactoryPaths, spelling: str, sub: tuple[str, ...]
) -> None:
    """On a case-insensitive volume (the default on macOS) `.FACTORY/data/labels/y.csv` is the labels file."""
    folder = proj.factory.joinpath(*sub)
    folder.mkdir(parents=True, exist_ok=True)
    _csv(folder / "y.csv", _frame(60))
    alias = proj.root.joinpath(spelling, *sub, "y.csv")
    err = _refusal(lambda: intake.check_data_path(alias, proj))
    assert err.reason is Reason.path_refused and err.exit_code == 1
    if _spelling_exists(
        proj.root, spelling
    ):  # this volume folds case: it was the .factory file, refused as such
        assert err.detail["why"] == "inside_factory"


def test_check_data_path_refuses_a_directory_that_only_case_folds_to_dot_factory(
    proj: FactoryPaths, tmp_path: Path
) -> None:
    other = tmp_path / "another-project" / ".FaCtOrY" / "data"
    other.mkdir(parents=True)
    target = _csv(other / "d.csv", _frame(60))
    assert _refusal(lambda: intake.check_data_path(target, proj)).detail["why"] == "inside_factory"


def test_refuse_factory_compares_inodes_of_every_ancestor(proj: FactoryPaths, tmp_path: Path) -> None:
    """A directory that is the same inode as `.factory`, `operator` or `data/raw` is refused whatever its
    name: a path that is neither under the realpath of the area nor named `.factory`."""
    for area in (proj.factory, proj.operator, proj.raw):
        area.mkdir(parents=True, exist_ok=True)
        _csv(area / "d.csv", _frame(60))
    for k, area in enumerate((proj.factory, proj.operator, proj.raw)):
        alias = tmp_path / f"alias{k}"
        alias.symlink_to(area)
        unresolved = alias / "d.csv"  # not resolved on purpose: only the inode of `alias` gives it away
        assert ".factory" not in unresolved.parts
        err = _refusal(lambda unresolved=unresolved: intake._refuse_factory(unresolved, proj))  # type: ignore[misc]
        assert (err.reason, err.detail["why"]) == (Reason.path_refused, "inside_factory")
    # a sibling directory is not refused
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    intake._refuse_factory(elsewhere / "d.csv", proj)


def test_a_nul_byte_in_the_path_is_an_argument_error_not_a_raw_exception(proj: FactoryPaths) -> None:
    err = _refusal(lambda: intake.check_data_path("data\0.csv", proj))
    assert (err.reason, err.exit_code) == (Reason.invalid_argument, 64)
    assert err.detail["why"] == "nul_byte"
    err2 = _refusal(lambda: QuickRequest(data="a\0.csv", target="y"))
    assert (err2.reason, err2.exit_code) == (Reason.invalid_argument, 64) and "data" in err2.detail["fields"]  # type: ignore[operator]
    err3 = _refusal(
        lambda: intake.load_frame("x\0.csv", QuickRequest.model_construct(), limits_for("lite"), proj)
    )
    assert err3.reason is Reason.invalid_argument


def test_opening_a_fifo_swapped_in_after_the_check_does_not_block(tmp_path: Path) -> None:
    """The lstat said "regular file"; a FIFO took its place. The open must refuse it instead of waiting for a
    writer (a bounded join: without O_NONBLOCK the thread would still be waiting)."""
    import threading

    fifo = tmp_path / "swapped.csv"
    os.mkfifo(fifo)
    outcome: list[object] = []

    def attempt() -> None:
        try:
            intake._open_regular(fifo)
        except QuickError as err:
            outcome.append(err)

    worker = threading.Thread(target=attempt, daemon=True)
    worker.start()
    worker.join(timeout=5)
    blocked = worker.is_alive()
    if blocked:  # release it so that the test process can finish, then fail
        fd = os.open(fifo, os.O_WRONLY)
        os.close(fd)
        worker.join(timeout=5)
    assert not blocked, "the open waited for a writer on a FIFO"
    assert len(outcome) == 1 and isinstance(outcome[0], QuickError)
    assert outcome[0].reason is Reason.path_refused and outcome[0].detail["why"] == "not_a_regular_file"


# ======================================================================= review fixes: bounds (M5)


def test_the_csv_header_is_capped_at_one_mebibyte(tmp_path: Path) -> None:
    cap = intake.HEADER_MAX_BYTES
    assert cap == 1 << 20
    # a header record of exactly `cap` bytes (with its newline) is read; one byte more is refused
    fits = tmp_path / "fits.csv"
    fits.write_bytes(b"a" + b",a" * ((cap - 3) // 2) + b"\n")  # cap-2 bytes + padding below
    pad = cap - (fits.stat().st_size)
    fits.write_bytes(b"a" * pad + fits.read_bytes())  # first name takes the padding
    assert fits.stat().st_size == cap
    assert len(intake.read_header(fits)) == (cap - 3) // 2 + 1
    over = tmp_path / "over.csv"
    over.write_bytes(b"a" * pad + b"a" + fits.read_bytes()[pad:])  # one byte longer
    assert over.stat().st_size == cap + 1
    err = _refusal(lambda: intake.read_header(over))
    assert (err.reason, err.exit_code, err.detail["limit"]) == (
        Reason.too_large_for_profile,
        1,
        "header_bytes",
    )


def test_a_huge_single_line_csv_header_is_not_read_into_memory() -> None:
    body = b"a" + b",a" * 3_000_000  # 6 MB, no newline
    raw = CountingRaw(body)
    stream = io.BufferedReader(raw, buffer_size=4096)
    err = _refusal(lambda: intake._csv_header(stream, ","))  # type: ignore[arg-type]
    assert err.reason is Reason.too_large_for_profile
    assert raw.read_bytes <= intake.HEADER_MAX_BYTES + 64 * 1024  # a prefix, not the 6 MB


def test_the_file_size_cap_is_checked_before_a_file_is_hashed_or_parsed(
    proj: FactoryPaths, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = _csv(tmp_path / "d.csv", _frame(100))
    lim = replace(limits_for("lite"), max_file_bytes=f.stat().st_size - 1)
    seen: list[str] = []
    monkeypatch.setattr(intake, "_csv_header", lambda *a, **k: seen.append("parsed") or [])
    monkeypatch.setattr(hashlib, "sha256", lambda *a, **k: seen.append("hashed") or hashlib.md5())
    err = _refusal(lambda: intake.check_file_size(intake.check_data_path(f, proj), lim))
    assert (err.reason, err.exit_code, err.detail["limit"]) == (Reason.too_large_for_profile, 1, "file_bytes")
    err2 = _refusal(lambda: intake.hash_data_file(f, lim))  # also without a prior size check
    assert err2.detail["limit"] == "file_bytes"
    assert seen == []  # nothing was parsed or hashed
    monkeypatch.undo()
    exact = replace(limits_for("lite"), max_file_bytes=f.stat().st_size)
    assert intake.check_file_size(f, exact) == f.stat().st_size  # at the cap: allowed
    assert intake.hash_data_file(f, exact).startswith("sha256:")


def test_hashing_stops_when_a_file_grew_past_the_cap(tmp_path: Path) -> None:
    f = tmp_path / "grow.csv"
    f.write_bytes(b"x" * 5000)
    lim = replace(limits_for("lite"), max_file_bytes=1000)
    with open(f, "rb") as fh:
        err = _refusal(lambda: intake.sha256_stream(fh, lim))
    assert err.detail["limit"] == "file_bytes"


def test_a_dictionary_encoded_parquet_bomb_is_stopped_while_decoding(
    proj: FactoryPaths, tmp_path: Path
) -> None:
    """The file is a few KB and its metadata says so (the dictionary holds the value once), but decoded it is
    40 MB: the running decoded-bytes budget stops the read, which the metadata check cannot."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    big = "X" * 100_000
    table = pa.table(
        {
            "a": pa.array(np.arange(400)),
            "y": pa.array(np.arange(400) % 2),
            "s": pa.array([big] * 400),
        }
    )
    p = tmp_path / "bomb.parquet"
    pq.write_table(table, p, compression="zstd", use_dictionary=True)
    assert p.stat().st_size < 50_000
    lite = limits_for("lite")
    tight = replace(lite, rss_target_gib=2 * (8 * 1024**2) / 1024**3)  # a decoded budget of 8 MiB
    assert tight.intake_memory_budget_bytes == 8 * 1024**2
    with open(p, "rb") as fh:  # the metadata alone passes every earlier check
        rows, uncompressed, nested = intake._parquet_facts(fh, ["a", "y", "s"])
    assert rows == 400 and not nested and uncompressed < tight.intake_memory_budget_bytes
    assert tight.estimated_intake_bytes(rows, 3) < tight.intake_memory_budget_bytes
    err = _refusal(lambda: intake.load_frame(p, _req(p), tight, proj))
    assert (err.reason, err.exit_code, err.detail["limit"]) == (
        Reason.too_large_for_profile,
        1,
        "decoded_bytes",
    )
    # the same file under a budget that fits is read in full
    frame, result = intake.load_frame(p, _req(p), lite, proj)
    assert len(frame) == 400 and frame["s"].str.len().iloc[0] == 100_000 and result.n_rows == 400


def test_a_parquet_with_many_row_groups_reads_in_batches_and_keeps_every_row(
    proj: FactoryPaths, tmp_path: Path
) -> None:
    df = _frame(5_000)
    p = tmp_path / "groups.parquet"
    df.to_parquet(p, row_group_size=700)
    frame, result = intake.load_frame(p, _req(p), limits_for("lite"), proj)
    pd.testing.assert_frame_equal(frame, df, check_dtype=False)
    assert result.n_rows == 5_000


# ================================================================ review fixes: parquet columns (M4, m5)


def test_parquet_categoricals_are_read_as_categories_not_refused_as_nested(
    proj: FactoryPaths, tmp_path: Path
) -> None:
    n = 3_000
    df = pd.DataFrame(
        {
            "a": np.arange(n),
            "y": np.arange(n) % 2,
            "c": pd.Categorical(np.array(["u", "v", "w"])[np.arange(n) % 3]),
        }
    )
    p = tmp_path / "cat.parquet"
    df.to_parquet(p, row_group_size=700)  # several row groups
    frame, result = intake.load_frame(p, _req(p), limits_for("lite"), proj)
    assert str(frame["c"].dtype) == "category" and result.n_columns_used == 3
    assert list(frame["c"].astype(str)) == list(df["c"].astype(str))  # every value, across the row groups
    assert (
        result.dtype_counts["object"] == 1 or result.dtype_counts["numeric"] == 2
    )  # a category is not numeric


def test_lists_structs_maps_and_unions_are_still_nested_and_a_dictionary_of_them_too() -> None:
    import pyarrow as pa

    for t in (
        pa.list_(pa.int64()),
        pa.large_list(pa.int8()),
        pa.list_(pa.int8(), 2),
        pa.struct([("a", pa.int8())]),
        pa.map_(pa.string(), pa.int8()),
        pa.union([pa.field("a", pa.int8())], mode="dense"),
    ):
        assert intake._is_nested(t), t
    for t in (pa.int64(), pa.string(), pa.dictionary(pa.int32(), pa.string()), pa.timestamp("us")):
        assert not intake._is_nested(t), t


def test_a_pandas_index_is_not_a_column_and_a_named_index_is_kept(proj: FactoryPaths, tmp_path: Path) -> None:
    n = 80
    plain = pd.DataFrame({"a": np.arange(n), "y": np.arange(n) % 2}, index=[f"k{i}" for i in range(n)])
    p = tmp_path / "idx.parquet"
    plain.to_parquet(p)
    assert intake.read_header(p) == ["a", "y"]  # `__index_level_0__` is not a column of the table
    frame, result = intake.load_frame(p, _req(p), limits_for("lite"), proj)
    assert (result.n_columns_file, result.n_columns_used, list(frame.columns)) == (2, 2, ["a", "y"])
    named = plain.rename_axis("key")
    q = tmp_path / "named.parquet"
    named.to_parquet(q)
    frame2, result2 = intake.load_frame(q, _req(q), limits_for("lite"), proj)
    assert (
        list(frame2.columns) == ["a", "y", "key"] and result2.n_columns_used == 3
    )  # a real column: not dropped
    assert list(frame2["key"]) == list(named.index)
    # a csv is unaffected: a column that merely looks like the pandas name is a column there
    c = _csv(tmp_path / "x.csv", pd.DataFrame({"__index_level_0__": np.arange(n), "y": np.arange(n) % 2}))
    assert intake.read_header(c) == ["__index_level_0__", "y"]


# ======================================================================= review fixes: stored copy (m3)


def test_write_frame_stores_the_copy_atomically_and_returns_the_digest(tmp_path: Path) -> None:
    from mlops_factory.canonical import digest_file

    qp = QuickPaths(FactoryPaths(tmp_path / "p"), new_run_id())
    qp.create_run_dirs()
    df = pd.DataFrame({"a": [1, 2, 3], "c": pd.Categorical(["x", "y", "x"]), "y": [0, 1, 0]})
    digest = intake.write_frame(qp, df)
    assert digest == digest_file(qp.frame_path)
    assert (qp.frame_path.stat().st_mode & 0o777) == 0o600
    assert [p.name for p in qp.data_dir.iterdir()] == ["frame.parquet"]  # no temporary file left
    back = pd.read_parquet(qp.frame_path)
    assert list(back.columns) == ["a", "c", "y"] and list(back["a"]) == [1, 2, 3]  # no index column added
    assert intake.write_frame(qp, df.assign(a=[9, 9, 9])) != digest  # another frame, another digest
    assert digest_file(qp.frame_path) != digest


def test_write_frame_does_not_replace_the_copy_when_the_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    qp = QuickPaths(FactoryPaths(tmp_path / "p"), new_run_id())
    qp.create_run_dirs()
    df = pd.DataFrame({"a": [1, 2], "y": [0, 1]})
    first = intake.write_frame(qp, df)
    monkeypatch.setattr(os, "replace", lambda a, b: (_ for _ in ()).throw(OSError("killed")))
    with pytest.raises(OSError):
        intake.write_frame(qp, df.assign(a=[5, 6]))
    monkeypatch.undo()
    from mlops_factory.canonical import digest_file

    assert digest_file(qp.frame_path) == first and [p.name for p in qp.data_dir.iterdir()] == [
        "frame.parquet"
    ]


# ================================================================ review fixes: errors, result types (m2, m6)


def test_quick_error_takes_the_exit_code_as_a_keyword_or_positionally() -> None:
    by_keyword = QuickError(Reason.path_refused, exit_code=64)
    assert by_keyword.exit_code == 64 and "exit_code" not in by_keyword.detail
    assert QuickError(Reason.path_refused, 64).exit_code == 64
    assert QuickError(Reason.path_refused).exit_code == 1
    with pytest.raises(ValueError):
        QuickError(Reason.path_refused, exit_code=2)  # not a failure exit code of factory quick
    with pytest.raises(ValueError):
        QuickError(Reason.path_refused, exit_code=0)


@pytest.mark.parametrize(
    "build",
    [
        lambda v: ColumnRef(position=0, name=v),
        lambda v: ExcludedColumn(position=0, name=v, reason=ExclusionReason.constant),
        lambda v: ColumnDecision(position=0, name=v, role="feature"),
        lambda v: ClassCount(label=v, count=1),
        lambda v: ProfileResult(
            n_rows_in=1,
            n_rows=1,
            target_missing_dropped=0,
            task="binary",
            positive_label=v,
            roles=ColumnRoles(target=ColumnRef(position=0, name="y")),
        ),
        lambda v: ColumnRoles(target=ColumnRef(position=0, name=v)),
        lambda v: FeatureMapEntry(source=ColumnRef(position=0, name=v), treatment="numeric", n_features=1),
    ],
)
def test_result_types_accept_only_the_output_form_of_the_safe_name_rule(
    build: Callable[[str], object],
) -> None:
    for fine in ("amount", "col_3", "class_2", "a b.c-d_9", "x" * 40):
        build(fine)  # what safe_column_name / safe_class_labels produce is accepted
    for bad in ("bad\nname", "has'quote", "<b>x</b>", "ünï", "", "x" * 81, "a%s", "tab\t"):
        with pytest.raises(ValidationError) as info:
            build(f"{bad}{CANARY}" if bad else bad)
        assert CANARY not in str(info.value) and CANARY not in repr(info.value)  # the value is not echoed


def test_a_class_label_is_at_most_forty_characters_in_the_type() -> None:
    ClassCount(label="y" * 40, count=1)
    with pytest.raises(ValidationError):
        ClassCount(label="y" * 41, count=1)
    ColumnRef(position=0, name="n" * 80)  # a column name may be 80 characters, a label only 40
    safe = safe_column_names(["ok", "bad name!", "x" * 90])
    assert all(ColumnRef(position=i, name=n).name == n for i, n in enumerate(safe))
    assert all(ClassCount(label=lab, count=1) for lab in safe_class_labels(["yes", "bad!", 3, 0.5]))


def test_validation_errors_of_every_result_type_never_echo_the_input() -> None:
    probes: list[Callable[[], object]] = [
        lambda: ScreenResult.model_validate({"columns_checked": f"x{CANARY}"}),
        lambda: ScreenResult.model_validate({"columns_checked": 1, f"extra_{CANARY} key": CANARY}),
        lambda: ScreenResult(columns_checked=-1, **{CANARY: CANARY}),  # type: ignore[arg-type]
        lambda: ColumnRoles.model_validate({"target": {"position": 0, "name": f"bad {CANARY}\n"}}),
        lambda: FinalResult.model_validate({"primary_metric": CANARY}),
        lambda: SplitResult.model_validate({"strategy": CANARY}),
    ]
    for probe in probes:
        with pytest.raises(ValidationError) as info:
            probe()
        text = " ".join([str(info.value), repr(info.value), str(info.value.errors())])
        assert CANARY not in text, probe
        assert info.value.error_count() >= 1  # still a ValidationError that says which fields are wrong
