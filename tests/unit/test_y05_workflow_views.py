"""Y05-S2 (and the building blocks of S1 and S3): the search screen and the workflow views' read models.

S2: the search answer and the search screen always say how many searches there are and that the value a
search picked is optimistic, and never show a holdout (acceptance) value: no response field can hold one, the
read model does not read one, and the screen's Vitest tests (run here, asserted by name to have passed) show
the notice while loading, on a failure, with no search, with an unreadable list and with data.

The rest are checks that each read model's closed vocabularies cover what their owners can write (a word that
is missing would silently become `other`), that the study database is judged by the search's own rules, that
the stores are opened read-only, and that the console process never imports a booster or torch.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any, get_args

import pytest
from pydantic import ValidationError

from mlops_factory.approval.tokens import register_actor
from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.console import schemas
from mlops_factory.console.readmodels import search as search_rm
from mlops_factory.console.readmodels import wf_models as wm
from mlops_factory.console.readmodels.dashboard import ReadModels
from mlops_factory.console.webcheck import offline_env
from mlops_factory.contracts.base import Role
from mlops_factory.control.db import connect, migrate
from mlops_factory.control.ledger import Ledger
from mlops_factory.paths import FactoryPaths

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
SRC = CONSOLE / "src"
SRC_PY = ROOT / "src" / "mlops_factory"
HOLDOUT = "0.987654321"


def make_project(root: Path) -> FactoryPaths:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    paths = FactoryPaths(root)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    register_actor(paths, "alice", Role.reviewer)
    return paths


@pytest.fixture
def paths(tmp_path: Path) -> FactoryPaths:
    return make_project(tmp_path / "proj")


def seed_search(paths: FactoryPaths, *, holdout: bool = False) -> str:
    """One search loop with two trials; with `holdout`, values an acceptance run would hold are planted in the
    created event, the range, the trial records and the events."""
    from mlops_factory.loops.experiment import store

    extra = {"holdout_value": HOLDOUT, "acceptance_metric": HOLDOUT, "test_score": HOLDOUT} if holdout else {}
    with Ledger(paths.control_db) as led:
        view = store.create(
            led,
            "req-s2",
            actor="t",
            generation=1,
            detail={
                "case": "forecast_demo",
                "tuning": {"enabled": True, "sampler": "tpe", "seed": 0, "trials_per_range": 2, **extra},
                **extra,
            },
        )
        view = store.append(led, view, "transition", "t", to_state="proposing", detail={})
        for i, value in enumerate((0.5, 0.7)):
            record = {
                "case": "forecast_demo",
                "state": "complete",
                "params": {"train.hgb.max_iter": 100 + i},
                "value": value,
                "tuning": {"trial_number": i, "direction": "maximize", "seed": 0},
                **extra,
            }
            view = store.append(
                led,
                view,
                "tuning_trial",
                "t",
                detail={"proposal": i + 1, "trial": i + 1, "record": record, "workflow": None, **extra},
            )
        return view.loop_id


def test_s2_a_project_with_no_search_still_says_how_many_and_that_dev_values_are_optimistic(
    paths: FactoryPaths,
) -> None:
    answer = search_rm.searches(ReadModels(paths), wm.SearchQuery())
    assert answer.optimism_notice == get_args(wm.Optimism)[0]
    assert "optimistic" in answer.optimism_notice and "never an acceptance result" in answer.optimism_notice
    # none is a measured 0 (a readable, empty list), not a missing number
    assert answer.items == []
    assert answer.search_count.state == "measured" and answer.search_count.value == 0
    assert answer.search_count.metric == "search_count"
    assert answer.total.value == 0


def test_s2_an_unreadable_ledger_gives_no_number_of_searches_but_still_the_notice(
    paths: FactoryPaths,
) -> None:
    for suffix in ("", "-wal", "-shm"):
        paths.control_db.with_name(paths.control_db.name + suffix).unlink(missing_ok=True)
    paths.control_db.write_bytes(b"not a ledger")
    answer = search_rm.searches(ReadModels(paths), wm.SearchQuery())
    assert answer.items is None
    assert answer.search_count.state == "not_measured" and answer.search_count.value is None
    assert answer.search_count.reason == "unavailable"
    assert "optimistic" in answer.optimism_notice


def test_s2_the_number_of_searches_is_the_number_that_exist(paths: FactoryPaths) -> None:
    seed_search(paths)
    answer = search_rm.searches(ReadModels(paths), wm.SearchQuery())
    assert answer.search_count.value == 1 and answer.total.value == 1
    (item,) = answer.items or []
    assert item.trial_count.value == 2 and item.dev_values_optimistic is True
    # every trial value carries the optimism note, the best one too
    notes = {t.dev_value.note for t in item.trials} | {item.best_dev_value.note}
    assert notes == {"dev value of a search trial: optimistic after selection, not an acceptance result"}
    assert item.best_trial == 1 and item.best_dev_value.value == 0.7


def test_s2_a_search_cannot_claim_its_dev_values_are_not_optimistic(paths: FactoryPaths) -> None:
    seed_search(paths)
    answer = search_rm.searches(ReadModels(paths), wm.SearchQuery())
    (item,) = answer.items or []
    with pytest.raises(ValidationError):
        wm.SearchItem(**{**item.model_dump(), "dev_values_optimistic": False})
    with pytest.raises(ValidationError):
        wm.SearchesResponse(**{**answer.model_dump(), "optimism_notice": "These values are final."})
    with pytest.raises(ValidationError):  # the notice is not optional
        wm.SearchesResponse(**{k: v for k, v in answer.model_dump().items() if k != "optimism_notice"})


def test_s2_no_response_field_names_a_holdout_or_acceptance_value() -> None:
    names: dict[str, set[str]] = {}
    for model in schemas.all_response_models():
        if model.__module__ == wm.__name__:
            names[model.__name__] = set(model.model_fields)
    assert {"SearchItem", "TrialItem", "SearchesResponse"} <= set(names)
    banned = re.compile(r"holdout|acceptance|accept|test_|final_|truth|label|y_true|score", re.IGNORECASE)
    assert {m: sorted(f for f in fields if banned.search(f)) for m, fields in names.items()} == {
        m: [] for m in names
    }
    # the only value of a trial is the dev value, a Measure named for what it is
    trial = wm.TrialItem.model_fields
    assert {n for n, f in trial.items() if f.annotation is wm.Measure} == {"dev_value"}
    assert wm.SearchItem.model_fields["best_dev_value"].annotation is wm.Measure


def test_s2_holdout_values_in_the_ledger_never_reach_the_answer(paths: FactoryPaths) -> None:
    seed_search(paths, holdout=True)
    answer = search_rm.searches(ReadModels(paths), wm.SearchQuery())
    text = answer.model_dump_json()
    assert HOLDOUT not in text and "holdout" not in text.lower() and "acceptance_metric" not in text
    assert "test_score" not in text
    (item,) = answer.items or []
    assert [t.dev_value.value for t in item.trials] == [0.5, 0.7]
    loops = search_rm.loops(ReadModels(paths), wm.LoopQuery())
    assert HOLDOUT not in loops.model_dump_json()


# ----------------------------------------------------------------------------- S2: the screen


def require_toolchain() -> None:
    problems = []
    if shutil.which("node") is None:
        problems.append("node is not on PATH")
    if shutil.which("npm") is None:
        problems.append("npm is not on PATH")
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y05 tests need the frontend toolchain, not a skip: "
        + "; ".join(problems)
        + ". A human installs Node (^22.13 or ^24); then run `make console-setup`."
    )


@pytest.fixture(scope="module")
def vitest(tmp_path_factory: pytest.TempPathFactory) -> Iterator[list[dict[str, str]]]:
    """The Vitest tests of the search screen, run once, as (file, fullName, status)."""
    require_toolchain()
    out = tmp_path_factory.mktemp("y05-vitest") / "report.json"
    env = offline_env(os.environ, sys.executable)
    env.pop("Y04_LIVE_FIXTURES", None)
    env.pop("Y05_LIVE_FIXTURES", None)
    run = subprocess.run(
        [
            "npx",
            "--no-install",
            "vitest",
            "run",
            "src/views/Search.test.tsx",
            "--reporter=json",
            f"--outputFile={out}",
        ],
        cwd=CONSOLE,
        env=env,
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert out.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-800:]}"
    report = json.loads(out.read_text(encoding="utf-8"))
    tests = [
        {"file": Path(s["name"]).name, "name": t["fullName"], "status": t["status"]}
        for s in report["testResults"]
        for t in s["assertionResults"]
    ]
    assert tests, f"vitest ran no test (exit {run.returncode})"
    assert report["numFailedTests"] == 0 and run.returncode == 0, [
        t for t in tests if t["status"] != "passed"
    ]
    assert report["numPendingTests"] == 0, "a Search test was skipped"
    yield tests


def passed(tests: list[dict[str, str]], title: str, *, at_least: int = 1) -> None:
    hits = [t for t in tests if title in t["name"]]
    assert len(hits) >= at_least, f"expected {at_least}+ test(s) named {title!r}, found {len(hits)}"
    assert all(t["status"] == "passed" for t in hits), hits


def test_s2_the_search_screen_shows_the_notice_in_every_state(vitest: list[dict[str, str]]) -> None:
    for state in (
        "while loading",
        "when the console answers 503",
        "when no search exists, and with the number of searches",
        "when the list cannot be read, the number of searches is not 0",
        "with the searches, their number and the trials",
    ):
        passed(vitest, f"always shows the optimism notice: {state}")
    passed(vitest, "an answer that says its dev values are not optimistic is refused")
    passed(vitest, "a trial with no value says why: not measured, never 0")
    passed(vitest, "no acceptance or holdout value is shown, whatever else the answer carries")
    passed(vitest, "shows the study, the ranges, the trials, the best and adopted trials and the stop reason")


def test_s2_the_search_screen_puts_the_notice_before_and_outside_the_data() -> None:
    """The notice is rendered by the view itself, before the answer is looked at, so no state can hide it."""
    text = (SRC / "views" / "Search.tsx").read_text(encoding="utf-8")
    notice = text.index("{t(OPTIMISM_NOTICE_KEY)}")
    assert notice < text.index("query.isPending") < text.index("data === undefined ? null")
    assert "optimistic" in text[text.index("export const OPTIMISM_NOTICE") : notice]
    # the screen reads no holdout or acceptance value and has no name for one
    code = re.sub(r"/\*[\s\S]*?\*/|(?<![:\w])//[^\n]*", "", text)
    code = re.sub(
        r'"(?:[^"\\\n]|\\.)*"', '""', code
    )  # the sentences that say none is shown are text, not names
    banned = re.findall(r"\b\w*(?:holdout|acceptance)\w*\b", code, flags=re.IGNORECASE)
    assert banned == [], banned


# ----------------------------------------------------------------------------- the vocabularies


def test_the_stage_and_workflow_vocabularies_cover_what_the_pipeline_can_write() -> None:
    from mlops_factory.orchestration import payloads, workflows

    assert set(get_args(payloads.Reason)) | {"other"} == set(get_args(wm.StageReason))
    assert set(get_args(payloads.StageName)) == set(get_args(wm.StageName))
    assert set(get_args(payloads.StatusLiteral)) <= set(get_args(wm.StageStatus))
    assert set(get_args(wm.StageStatus)) - set(get_args(payloads.StatusLiteral)) == {
        "pending",
        "running",
        "unknown",
    }
    assert set(get_args(payloads.CacheState)) == set(get_args(wm.CacheStateName))
    assert set(get_args(payloads.BudgetState)) == set(get_args(wm.StageBudget))
    assert set(get_args(workflows.PipelineReason)) | {"other"} == set(get_args(wm.WorkflowReason))
    assert set(get_args(workflows.PipelineState)) <= set(get_args(wm.WorkflowStatus))
    assert set(get_args(wm.WorkflowStatus)) - set(get_args(workflows.PipelineState)) == {
        "running",
        "unfinished",
        "unreadable",
    }
    from mlops_factory.console.readmodels import pipelines

    assert tuple(get_args(payloads.StageName)) == pipelines.STAGE_ORDER
    assert (
        tuple(s for s in __import__("mlops_factory.pipelines.runner", fromlist=["STAGES"]).STAGES)
        == pipelines.STAGE_ORDER
    )


def test_the_stage_job_operation_is_the_one_the_stage_activity_submits() -> None:
    from mlops_factory.console.readmodels import pipelines
    from mlops_factory.orchestration import activities

    assert pipelines.STAGE_OPERATION == activities.OPERATION_NAME


def test_a_real_workflow_id_has_the_shape_the_views_accept() -> None:
    from mlops_factory.console.readmodels import pipelines
    from mlops_factory.orchestration.workflows import workflow_id_for

    for case in CASES:
        w = workflow_id_for(case, "sha256:" + "1" * 64, "sha256:" + "2" * 64, "sha256:" + "3" * 64)
        assert pipelines.WORKFLOW_RX.fullmatch(w), w
        assert wm.PipelineQuery(workflow=w).workflow == w  # the filter accepts it, and refuses anything else
        with pytest.raises(ValidationError):
            wm.PipelineQuery(workflow=w + "x")


def test_the_loop_vocabularies_cover_every_status_and_reason_the_controllers_write() -> None:
    from mlops_factory.loops import store as dev_store
    from mlops_factory.loops.experiment import store as exp_store

    statuses = set(get_args(wm.LoopStatus))
    assert set(exp_store.STATES) | set(dev_store.STATES) <= statuses
    reasons = set(get_args(wm.LoopReason))

    def constants(path: Path, calls: dict[str, int]) -> set[str]:
        out: set[str] = set()
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in calls
            ):
                at = calls[node.func.attr]
                if len(node.args) > at and isinstance(node.args[at], ast.Constant):
                    out.add(str(node.args[at].value))
        return out

    experiment = constants(SRC_PY / "loops" / "experiment" / "controller.py", {"_finish": 1, "_halt": 1})
    development = constants(SRC_PY / "loops" / "dev.py", {"_pause": 2, "refuse": 0})
    assert experiment and development
    assert (experiment | development) - {""} <= reasons, sorted((experiment | development) - reasons)


def test_the_async_job_and_batch_vocabularies_are_the_stores_own() -> None:
    from mlops_factory.serving import jobs

    assert set(get_args(wm.AsyncJobStatus)) == set(jobs.STATES)
    assert set(get_args(wm.AsyncJobReason)) == set(jobs.REASONS) | {"other"}
    sql = (SRC_PY / "control" / "migrations" / "0007_batch_jobs.sql").read_text(encoding="utf-8")
    states = re.search(r"state TEXT NOT NULL CHECK \(state IN \(([^)]*)\)\)", sql)
    assert states is not None
    assert set(re.findall(r"'([a-z_]+)'", states.group(1))) == set(get_args(wm.BatchJobStatus))
    from mlops_factory.console.readmodels import asyncjobs

    assert asyncjobs.DB_NAME == jobs.DB_NAME and asyncjobs.JOBS_DIR == jobs.JOBS_DIR
    assert asyncjobs.ASYNC_JOB_RX.fullmatch(jobs.JobStore._new_id())


def test_the_choices_a_parameter_may_take_are_the_tunables_choices() -> None:
    from mlops_factory.loops.experiment.scope import TUNABLES

    choices = {str(c) for tunables in TUNABLES.values() for t in tunables for c in t.choices}
    assert choices <= set(wm.PARAM_CHOICES), sorted(choices - set(wm.PARAM_CHOICES))
    for tunables in TUNABLES.values():
        for t in tunables:
            assert re.fullmatch(search_rm.PARAM_PATH_RX.pattern, t.path), t.path


def test_a_value_that_is_not_a_known_word_or_shape_is_never_shown() -> None:
    from mlops_factory.console.readmodels import wf_common as c

    assert c.word_or("stage_failed", ("stage_failed",)) == "stage_failed"
    assert c.word_or("tell me a secret", ("stage_failed",)) == "other"
    assert c.word_or(3, ("stage_failed",)) == "other"
    assert c.word_or_none("x", ("y",)) is None
    rx = [re.compile(r"job-[0-9a-f]{16}")]
    assert c.shaped("job-0123456789abcdef", rx) == "job-0123456789abcdef"
    shown = c.shaped("job-CANARY", rx)
    assert shown is not None and re.fullmatch(r"text-sha256:[0-9a-f]{16}", shown) and "CANARY" not in shown
    assert c.shaped(None, rx) is None and c.shaped_or_none("job-CANARY", rx) is None
    for bad in (True, float("nan"), float("inf"), "1", None, [1]):
        assert c.as_number(bad) is None, bad
    assert c.as_number(0) == 0 and c.as_number(2.5) == 2.5
    assert c.as_int(True) is None and c.as_int(5, 1, 3) is None and c.as_int(2, 1, 3) == 2
    assert (
        c.json_object("[1]") is None and c.json_object("{") is None and c.json_object('{"a": 1}') == {"a": 1}
    )
    assert c.json_object("x" * (c.MAX_JSON_BYTES + 1)) is None
    assert c.epoch_time(None) is None and c.epoch_time(-1) is None and c.epoch_time(1.8e9) is not None


# ----------------------------------------------------------------------------- read-only stores


def test_a_read_only_open_cannot_write_and_never_creates_a_file(tmp_path: Path) -> None:
    from mlops_factory.console.readmodels.wf_common import open_sqlite_ro

    missing = tmp_path / "nothing.sqlite"
    with open_sqlite_ro(missing) as conn:
        assert conn is None
    assert not missing.exists()
    db = tmp_path / "a.sqlite"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE t(x)")
    con.execute("INSERT INTO t VALUES (1)")
    con.commit()
    con.close()
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    with open_sqlite_ro(db) as conn:
        assert conn is not None
        assert conn.execute("SELECT x FROM t").fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("INSERT INTO t VALUES (2)")
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("CREATE TABLE u(y)")
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before
    junk = tmp_path / "junk.sqlite"
    junk.write_bytes(b"not sqlite at all")
    with open_sqlite_ro(junk) as conn:
        assert conn is None
    link = tmp_path / "link.sqlite"
    link.symlink_to(db)
    with open_sqlite_ro(link) as conn:
        assert conn is None  # a symlink is not followed


def make_study_db(db: Path) -> None:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    db.parent.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(storage=f"sqlite:///{db}", study_name="s")
    study.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=2)


def test_the_study_database_is_judged_by_the_searches_own_rules(paths: FactoryPaths) -> None:
    """The console's read-only check agrees with `tuning.study.inspect_db` on every kind of database."""
    from mlops_factory.tuning.study import StudyRefusal, inspect_db

    db = paths.factory / "tuning" / "forecast_demo.db"

    def search_says() -> str | None:
        try:
            inspect_db(db)
        except StudyRefusal as exc:
            return exc.code
        return None

    def console_says() -> tuple[str, str | None]:
        search_rm._STUDY_CACHE.clear()
        state, refusal, _s, _t = search_rm.inspect_study_db(paths, "forecast_demo")
        return state, refusal

    assert console_says()[0] == "missing" and search_says() is None  # (no file: new for the search)
    make_study_db(db)
    assert console_says() == ("present", None) and search_says() is None
    state, _r, studies, trials = search_rm.inspect_study_db(paths, "forecast_demo")
    assert (state, studies, trials) == ("present", 1, 2)

    def damaged(statement: str, args: tuple[Any, ...] = ()) -> None:
        make_study_db_fresh()
        con = sqlite3.connect(db)
        con.execute(statement, args)
        con.commit()
        con.close()

    def make_study_db_fresh() -> None:
        db.unlink(missing_ok=True)
        make_study_db(db)

    damaged(
        "INSERT INTO study_user_attributes(study_id, key, value_json) VALUES (1,'k',?)", (b"\x80\x04K\x01.",)
    )
    assert search_says() == "pickle_in_db" and console_says() == ("refused", "pickle_in_db")
    damaged(
        "INSERT INTO study_user_attributes(study_id, key, value_json) VALUES (1,'k',?)", (b"\x00\x01binary",)
    )
    assert search_says() == "binary_in_db" and console_says() == ("refused", "binary_in_db")
    damaged(
        "INSERT INTO study_user_attributes(study_id, key, value_json) VALUES (1,'k',?)", ("\x80\x04text",)
    )
    assert search_says() == "pickle_in_db" and console_says() == ("refused", "pickle_in_db")
    db.unlink()
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE other(x)")
    con.commit()
    con.close()
    assert search_says() == "not_a_study_db" and console_says() == ("refused", "not_a_study_db")
    db.write_bytes(b"this is not a database" * 10)
    assert search_says() == "corrupt_db" and console_says() == ("refused", "corrupt_db")
    db.unlink()
    elsewhere = paths.root.parent / "elsewhere.db"
    make_study_db(elsewhere)
    db.symlink_to(elsewhere)
    assert console_says() == ("refused", "symlink_in_path")


def test_the_study_database_is_not_opened_with_optuna_and_not_changed(paths: FactoryPaths) -> None:
    db = paths.factory / "tuning" / "forecast_demo.db"
    make_study_db(db)
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    listing = sorted(p.name for p in db.parent.iterdir())
    search_rm._STUDY_CACHE.clear()
    assert search_rm.inspect_study_db(paths, "forecast_demo")[0] == "present"
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before
    assert sorted(p.name for p in db.parent.iterdir()) == listing  # no lock file, no journal
    source = (SRC_PY / "console" / "readmodels" / "search.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = {
        n.module if isinstance(n, ast.ImportFrom) else a.name
        for n in ast.walk(tree)
        if isinstance(n, ast.Import | ast.ImportFrom)
        for a in (n.names if isinstance(n, ast.Import) else [None])
        if (n.module if isinstance(n, ast.ImportFrom) else a.name)
    }
    assert not any(
        m and m.split(".")[0] in ("optuna", "pickle", "joblib", "dill", "cloudpickle") for m in imported
    )
    assert not any(m and m.startswith("mlops_factory.tuning") for m in imported)


def test_the_async_job_read_model_never_selects_the_idempotency_key() -> None:
    """A reference derived from a client's key is reversible for a guessable key: the key is not even read."""
    from mlops_factory.console.readmodels import asyncjobs, wf_models

    assert "idempotency" not in asyncjobs.JOB_COLUMNS and "idempotency_key" not in asyncjobs.JOB_COLUMNS
    assert "client_key" in asyncjobs.JOB_COLUMNS
    assert not hasattr(asyncjobs, "idempotency_ref")
    assert set(wf_models.AsyncJobItem.model_fields) & {"idempotency_ref", "idempotency_key"} == set()
    assert wf_models.AsyncJobItem.model_fields["deduplicated_by_client"].annotation is bool


# ----------------------------------------------------------------------------- the API surface


def test_the_workflow_routes_are_get_only_have_no_path_parameter_and_refuse_unknown_queries() -> None:
    from mlops_factory.console.app import openapi_document

    doc = openapi_document()
    mine = ("/api/pipelines", "/api/tuning", "/api/development", "/api/async-jobs", "/api/batch-jobs")
    for path in mine:
        assert set(doc["paths"][path]) == {"get"}, path
        assert "{" not in path
        op = doc["paths"][path]["get"]
        names = {p["name"] for p in op["parameters"]}
        assert {"limit", "offset"} <= names and all(p["in"] == "query" for p in op["parameters"]), path
        # no login (ADR-0073): a read is never a 401
        assert {"422", "503"} <= set(op["responses"]) and "401" not in op["responses"], path
    limit = next(p for p in doc["paths"]["/api/pipelines"]["get"]["parameters"] if p["name"] == "limit")
    assert limit["schema"]["maximum"] == 100
    for query in (wm.PipelineQuery, wm.SearchQuery, wm.LoopQuery, wm.AsyncJobQuery, wm.BatchJobQuery):
        with pytest.raises(ValidationError):
            query(bogus=1)
        with pytest.raises(ValidationError):
            query(limit=101)


def test_the_workflow_views_never_import_a_booster_or_torch_in_this_process() -> None:
    # Hermetic: a fresh `python -I` interpreter. The pytest process itself may legitimately hold `torch`
    # (another test of the same xdist worker imported it), so `sys.modules` of this process proves nothing.
    # Every read model and every route module of the console is imported there, and none of the heavy
    # packages may be loaded by them.
    code = (
        "import importlib, pkgutil, sys\n"
        "import mlops_factory.console.app, mlops_factory.console.readmodels as rm, "
        "mlops_factory.console.routes as rt\n"
        "names = [m.name for pkg in (rm, rt)\n"
        "         for m in pkgutil.iter_modules(pkg.__path__, pkg.__name__ + '.')]\n"
        "assert 'mlops_factory.console.routes.workflows' in names and "
        "'mlops_factory.console.readmodels.search' in names, names\n"
        "for name in names:\n"
        "    importlib.import_module(name)\n"
        "heavy = {'xgboost', 'lightgbm', 'torch', 'temporalio', 'optuna'}\n"
        "bad = sorted({m.split('.')[0] for m in sys.modules} & heavy)\n"
        "print('IMPORTED', bad)\n"
    )
    run = subprocess.run(
        [sys.executable, "-I", "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        env={**offline_env(os.environ, sys.executable), "PYTHONPATH": str(ROOT / "src")},
    )
    assert run.returncode == 0, run.stderr[-600:]
    assert "IMPORTED []" in run.stdout, run.stdout


def test_the_development_loop_fold_agrees_with_the_development_loops_own_store(paths: FactoryPaths) -> None:
    """The console may not import the development loop's store (a development module), so it folds the events
    itself; on a loop that was paused, resumed, fixed twice and abandoned, both folds say the same."""
    from mlops_factory.console.readmodels.ledger import open_reader
    from mlops_factory.loops import store as dev_store

    steps = [
        ("implementing", {}),
        ("fast_checks", {}),
        ("fixing", {"failure": {"sig": "a"}}),
        ("implementing", {}),
        ("stopped", {"reason": "kill_switch", "resume_to": "implementing"}),
        ("implementing", {}),
        ("fast_checks", {}),
        ("fixing", {"failure": {"sig": "b"}}),
        ("implementing", {}),
        ("waiting_human", {"reason": "same_failure_twice", "resume_to": "implementing"}),
        ("abandoned", {"by": "factory_admin", "reason": "free text that is not a code"}),
    ]
    with Ledger(paths.control_db) as led:
        view = dev_store.create(led, "Y05", actor="t", generation=1, detail={})
        seen: list[tuple[str, str | None, int, int, int]] = []
        for to, detail in steps:
            view = dev_store.append(led, view, "transition", "t", to_state=to, detail=detail)
            if to == "implementing" and view.attempts == 3:
                view = dev_store.append(led, view, "resumed", "t", detail={})
            with open_reader(paths) as reader:
                ours = search_rm.fold_dev_loop(reader, view.loop_id)
            seen.append((ours.state, ours.reason, ours.attempts, ours.fixes, ours.resumes))
            assert (ours.state, ours.reason, ours.attempts, ours.fixes, ours.resumes) == (
                view.state,
                view.reason,
                view.attempts,
                view.fixes,
                view.resumes,
            ), to
    assert [s[0] for s in seen][-3:] == ["implementing", "waiting_human", "abandoned"]
    assert seen[-1][3] == 2 and seen[-1][4] == 1  # two fixes, one resume


def test_no_product_module_of_the_console_imports_a_development_module() -> None:
    """The console is a product module: it reads the loops' events itself and imports no `loops/*.py`."""
    for path in (SRC_PY / "console").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            for name in names:
                assert name not in ("mlops_factory.loops.store", "mlops_factory.loops.dev"), (path.name, name)
                assert not name.startswith("mlops_factory.loops.") or name.startswith(
                    "mlops_factory.loops.experiment"
                ), (path.name, name)


def test_a_wal_database_is_read_without_changing_its_main_file_and_cannot_be_written(tmp_path: Path) -> None:
    """SQLite may make `-wal` and `-shm` sidecars for any reader of a WAL database; the main file is not
    changed, a write is refused, and what a live writer committed is seen."""
    from mlops_factory.console.readmodels.wf_common import open_sqlite_ro

    db = tmp_path / "wal.sqlite"
    writer = sqlite3.connect(db)
    assert writer.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
    writer.execute("CREATE TABLE t(x)")
    writer.execute("INSERT INTO t VALUES (1)")
    writer.commit()
    writer.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    before = hashlib.sha256(db.read_bytes()).hexdigest()
    with open_sqlite_ro(db) as conn:
        assert conn is not None
        assert conn.execute("SELECT count(*) FROM t").fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("INSERT INTO t VALUES (2)")
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("CREATE TABLE u(y)")
        writer.execute("INSERT INTO t VALUES (3)")
        writer.commit()  # lives in the WAL until a checkpoint
        assert conn.execute("SELECT count(*) FROM t").fetchone()[0] == 2
    assert hashlib.sha256(db.read_bytes()).hexdigest() == before  # the reader never touched the main file
    assert {p.name for p in tmp_path.iterdir()} <= {"wal.sqlite", "wal.sqlite-wal", "wal.sqlite-shm"}
    writer.close()


def test_a_project_path_with_query_or_fragment_characters_is_read_safely(tmp_path: Path) -> None:
    """`?`, `#` and `%` in the project path are fine for the console's percent-encoded read-only URI."""
    odd = make_project(tmp_path / "pro?j#%25x")
    plain = tmp_path / "plain" / "forecast.db"
    make_study_db(plain)  # (Optuna itself cannot build its URL for such a path: copy a finished study there)
    db = odd.factory / "tuning" / "forecast_demo.db"
    db.parent.mkdir(parents=True)
    shutil.copy(plain, db)
    search_rm._STUDY_CACHE.clear()
    state, refusal, studies, trials = search_rm.inspect_study_db(odd, "forecast_demo")
    assert (state, refusal, studies, trials) == ("present", None, 1, 2)


def test_a_study_database_over_the_scan_cap_is_reported_not_scanned(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = paths.factory / "tuning" / "forecast_demo.db"
    make_study_db(db)
    monkeypatch.setattr(search_rm, "MAX_STUDY_BYTES", 1024)
    search_rm._STUDY_CACHE.clear()
    assert search_rm.inspect_study_db(paths, "forecast_demo") == ("too_large", None, None, None)
