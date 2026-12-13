"""Y32-S1: the Tracking reader opens `.factory/mlflow/mlflow.db` read-only, writing through it fails, and the
console never imports mlflow (ADR-0077 decision 2, design 17 section 8.2).

Checked against a store written here with plain SQLite (the columns of MLflow's own schema; the integration test
checks the real one): the connection is `mode=ro` and refuses every write even with `query_only` switched off; only
the allowlisted columns can be read; a link on the path, another kind of file, another schema, a locked, damaged or
half-written database is said with a code and a null list (never 503 for a list, never a count of 0); one stored row
or value that cannot be read refuses that item only; times, numbers and sizes at the edges are handled; the WAL
behaviour is as the design says. The vocabularies are compared with their owners. No source file of the console
imports mlflow, and a fresh process that serves every Tracking route never loads it.
"""

# ruff: noqa: E501  (the long lines are quoted SQL and sentences of the description)

from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import signal
import sqlite3
import subprocess
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any, get_args

import pytest
from fastapi.testclient import TestClient

from mlops_factory.caseids import ACTIVE_CASES as CASES
from mlops_factory.console import e2echeck as e2e
from mlops_factory.console.app import create_app
from mlops_factory.console.readmodels import tracking
from mlops_factory.console.readmodels import tracking_vocab as tv
from mlops_factory.console.readmodels.dashboard import ReadModels
from mlops_factory.console.readmodels.tracking_models import TrackingQuery, TrackingRunsQuery
from mlops_factory.control.db import connect, migrate
from mlops_factory.paths import FactoryPaths

ROOT = Path(__file__).resolve().parents[2]
CONSOLE_SRC = ROOT / "src" / "mlops_factory" / "console"
PORT = 8332
BASE = f"http://127.0.0.1:{PORT}"
RUN = e2e.TRACKING_RUN_ID
QUICK = e2e.TRACKING_QUICK_RUN_ID
LISTS = ("/api/tracking", "/api/tracking/runs", "/api/tracking/models")
DETAILS = ("/api/tracking/experiments/1", f"/api/tracking/runs/{RUN}")


def make_project(root: Path) -> FactoryPaths:
    root.mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    paths = FactoryPaths(root)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    return paths


@pytest.fixture
def paths(tmp_path: Path) -> FactoryPaths:
    made = make_project(tmp_path / "proj")
    e2e.write_mlflow_store(made)
    return made


@pytest.fixture
def client(paths: FactoryPaths) -> Iterator[TestClient]:
    app = create_app(paths.root, port=PORT, default_static=False)
    try:
        with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
            yield c
    finally:
        app.state.console.close()


def sql(paths: FactoryPaths, statement: str, args: tuple[Any, ...] = ()) -> None:
    conn = sqlite3.connect(tracking.db_path(paths))
    try:
        conn.execute(statement, args)
        conn.commit()
    finally:
        conn.close()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def get(client: TestClient, route: str, status: int = 200) -> dict[str, Any]:
    answer = client.get(route)
    assert answer.status_code == status, (route, answer.status_code, answer.text[:300])
    body: dict[str, Any] = answer.json()
    return body


def by(items: list[dict[str, Any]], field: str) -> dict[Any, dict[str, Any]]:
    return {i[field]: i for i in items}


# ----------------------------------------------------------------------------- mlflow is never imported

FORBIDDEN_MODULES = (
    "mlflow",
    "mlops_factory.tracking.mlflow_adapter",
    "mlops_factory.tracking.server",
    "mlops_factory.quick.record",
)


def imported_modules(source: str, package: str) -> set[str]:
    """Every module a source file imports (also relative ones, and `importlib`/`__import__` of a literal)."""
    out: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".")
                base = ".".join([*parts[: len(parts) - node.level + 1], *([base] if base else [])])
            out.add(base)
            out |= {f"{base}.{a.name}" for a in node.names}
        elif isinstance(node, ast.Call):
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            if (
                name in ("import_module", "__import__")
                and node.args
                and isinstance(node.args[0], ast.Constant)
            ):
                out.add(str(node.args[0].value))
    return out


def mlflow_imports(modules: set[str]) -> list[str]:
    return sorted(m for m in modules if any(m == f or m.startswith(f + ".") for f in FORBIDDEN_MODULES))


def test_s1_no_source_file_of_the_console_imports_mlflow() -> None:
    files = sorted(CONSOLE_SRC.rglob("*.py"))
    assert len(files) > 20 and CONSOLE_SRC / "readmodels" / "tracking.py" in files
    for path in files:
        package = ".".join(path.relative_to(ROOT / "src").with_suffix("").parts[:-1])
        found = mlflow_imports(imported_modules(path.read_text(encoding="utf-8"), package))
        assert found == [], f"{path}: {found}"


@pytest.mark.parametrize(
    "line",
    [
        "import mlflow",
        "import mlflow.tracking as t",
        "from mlflow.tracking import MlflowClient",
        "from mlops_factory.tracking.mlflow_adapter import MlflowTracking",
        "from ...tracking import mlflow_adapter",
        "from mlops_factory.quick import record",
        "import importlib\nimportlib.import_module('mlflow')",
        "__import__('mlflow')",
    ],
)
def test_s1_the_static_check_finds_every_way_of_importing_it(line: str) -> None:
    assert mlflow_imports(imported_modules(line, "mlops_factory.console.readmodels")), line


def test_s1_a_process_that_serves_every_tracking_route_never_loads_mlflow(paths: FactoryPaths) -> None:
    script = f"""
import json, pathlib, sys
from fastapi.testclient import TestClient
from mlops_factory.console.app import create_app
app = create_app(pathlib.Path({str(paths.root)!r}), port={PORT}, default_static=False)
with TestClient(app, base_url={BASE!r}) as c:
    codes = [c.get(r).status_code for r in {[*LISTS, *DETAILS]!r}]
app.state.console.close()
loaded = sorted(m for m in sys.modules if m == "mlflow" or m.startswith("mlflow.") or m.endswith("mlflow_adapter"))
print(json.dumps({{"codes": codes, "loaded": loaded, "tracking": "mlops_factory.console.readmodels.tracking" in sys.modules}}))
"""
    run = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=240, check=False
    )
    assert run.returncode == 0, run.stderr[-2000:]
    out = json.loads(run.stdout.strip().splitlines()[-1])
    assert out == {"codes": [200] * 5, "loaded": [], "tracking": True}


# ----------------------------------------------------------------------------- read-only


WRITES = (
    "INSERT INTO params VALUES ('seed', '1', 'x')",
    "UPDATE experiments SET name = 'other'",
    "DELETE FROM runs",
    "CREATE TABLE made_by_reader (a)",
    "DROP TABLE tags",
    "ALTER TABLE runs ADD COLUMN extra",
)


@pytest.mark.parametrize("statement", WRITES)
def test_s1_writing_through_the_connection_fails_even_without_query_only(
    paths: FactoryPaths, statement: str
) -> None:
    db = tracking.db_path(paths)
    before = (digest(db), sorted(p.name for p in db.parent.iterdir()))
    conn = tracking.connect_ro(db)
    try:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute(statement)
        conn.execute("PRAGMA query_only=0")  # the connection itself is read-only, not only the pragma
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute(statement)
    finally:
        conn.close()
    assert (digest(db), sorted(p.name for p in db.parent.iterdir())) == before


def test_s1_the_database_is_opened_with_mode_ro(paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[str, dict[str, Any]]] = []
    real = sqlite3.connect

    def spy(database: Any, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        seen.append((str(database), kwargs))
        return real(database, *args, **kwargs)

    monkeypatch.setattr(tracking.sqlite3, "connect", spy)
    rm = ReadModels(paths)
    tracking.experiments(rm, TrackingQuery())
    tracking.runs(rm, TrackingRunsQuery())
    tracking.models(rm, TrackingQuery())
    assert tracking.run_detail(rm, RUN) is not None and tracking.experiment_detail(rm, "1") is not None
    mine = [(d, k) for d, k in seen if "mlflow.db" in d]
    assert len(mine) == 5
    for database, kwargs in mine:
        assert database == tracking.db_path(paths).resolve().as_uri() + "?mode=ro" and kwargs["uri"] is True
        assert "immutable" not in database


def schema_columns(db: Path) -> dict[str, set[str]]:
    conn = sqlite3.connect(db)
    try:
        tables = [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        return {t: {r[1] for r in conn.execute(f'PRAGMA table_info("{t}")')} for t in tables}
    finally:
        conn.close()


def test_s1_only_the_allowlisted_tables_and_columns_can_be_read(paths: FactoryPaths) -> None:
    columns = schema_columns(tracking.db_path(paths))
    forbidden = {
        "experiments": {"artifact_location"},
        "runs": {"artifact_uri", "source_name", "user_id"},
        "model_versions": {
            "source",
            "description",
            "user_id",
            "status_message",
            "run_link",
            "storage_location",
        },
        "registered_models": {"description"},
    }
    for table, names in forbidden.items():
        assert names <= columns[table] and not names & set(tracking.ALLOWED[table])
    refused = 0
    with tracking.open_store(paths) as store:
        assert store.state == "present" and store.conn is not None
        for table, have in columns.items():
            for column in have:
                statement = f'SELECT "{column}" FROM "{table}"'
                if column in tracking.ALLOWED.get(table, ()):
                    store.conn.execute(statement).fetchall()
                else:
                    refused += 1
                    with pytest.raises(sqlite3.DatabaseError, match=r"prohibited|not authorized"):
                        store.conn.execute(statement).fetchall()
        for statement in (
            "SELECT * FROM runs",
            "SELECT name FROM sqlite_master",
            "PRAGMA table_info(runs)",
            "ATTACH DATABASE ':memory:' AS other",
            "SELECT load_extension('x')",
            "SELECT run_uuid FROM runs WHERE artifact_uri LIKE 'f%'",
            "SELECT run_uuid FROM runs ORDER BY user_id",
        ):
            with pytest.raises(sqlite3.DatabaseError, match=r"prohibited|not authorized"):
                store.conn.execute(statement).fetchall()
    assert refused >= 10


def test_s1_a_view_that_reaches_a_forbidden_column_is_refused(paths: FactoryPaths) -> None:
    """A database whose `registered_models` is a view over a forbidden column cannot leak it."""
    sql(paths, "ALTER TABLE registered_models RENAME TO hidden_models")
    sql(
        paths,
        "CREATE VIEW registered_models AS SELECT description AS name, creation_time, last_updated_time, workspace FROM hidden_models",
    )
    got = tracking.models(ReadModels(paths), TrackingQuery())
    assert got.store in ("unreadable", "refused") and got.items is None
    assert e2e.CANARIES["exception"] not in got.model_dump_json()


# ----------------------------------------------------------------------------- what the store is


def assert_not_read(client: TestClient, state: str, problem: str | None) -> None:
    for route in LISTS:
        body = get(client, route)
        assert (body["store"], body["problem"], body["items"]) == (state, problem, None), route
        assert body["total"]["state"] == "not_measured" and body["total"]["value"] is None, route
        assert body["refused"]["value"] is None, route
    for route in DETAILS:
        if state == "missing":
            assert get(client, route, 404)["error"] == "not_found"
        else:
            assert get(client, route, 503)["error"].endswith("_unavailable")


def test_s1_a_project_with_no_store_is_missing_never_empty(tmp_path: Path) -> None:
    made = make_project(tmp_path / "bare")
    app = create_app(made.root, port=PORT, default_static=False)
    try:
        with TestClient(app, base_url=BASE) as c:
            assert_not_read(c, "missing", None)
    finally:
        app.state.console.close()
    assert not made.mlflow.exists()  # nothing was created


@pytest.mark.parametrize(
    "what",
    [
        ".factory/mlflow/mlflow.db",
        ".factory/mlflow",
        ".factory/mlflow/mlflow.db-wal",
        ".factory/mlflow/mlflow.db-journal",
        ".factory/mlflow/mlflow.db-shm",
    ],
)
def test_s1_a_symbolic_link_on_the_path_is_refused_and_its_target_untouched(
    paths: FactoryPaths, tmp_path: Path, what: str
) -> None:
    link = paths.root / what
    outside = tmp_path / "outside"
    outside.mkdir()
    if what == ".factory/mlflow":
        target = outside / "mlflow"
        link.rename(target)
        link.symlink_to(target, target_is_directory=True)
        kept = target / "mlflow.db"
    elif what.endswith("mlflow.db"):
        kept = outside / "real.db"
        link.rename(kept)
        link.symlink_to(kept)
    else:
        kept = outside / "sidecar"
        kept.write_bytes(b"not a journal")
        link.symlink_to(kept)
    before = digest(kept)
    names = sorted(p.name for p in kept.parent.iterdir())
    app = create_app(paths.root, port=PORT, default_static=False)
    try:
        with TestClient(app, base_url=BASE) as c:
            assert_not_read(c, "refused", "symlink_in_path")
    finally:
        app.state.console.close()
    assert digest(kept) == before and sorted(p.name for p in kept.parent.iterdir()) == names


def test_s1_a_linked_factory_directory_is_refused(paths: FactoryPaths, tmp_path: Path) -> None:
    moved = tmp_path / "factory-elsewhere"
    paths.factory.rename(moved)
    paths.factory.symlink_to(moved, target_is_directory=True)
    got = tracking.experiments(ReadModels(paths), TrackingQuery())
    assert (got.store, got.problem, got.items) == ("refused", "symlink_in_path", None)


def replace_db(paths: FactoryPaths, content: bytes) -> None:
    tracking.db_path(paths).write_bytes(content)


@pytest.mark.parametrize(
    ("case", "state", "problem"),
    [
        ("empty", "refused", "unexpected_schema"),
        ("text", "refused", "not_a_database"),
        ("directory", "refused", "not_a_file"),
        ("fifo", "refused", "not_a_file"),
        ("other_schema", "refused", "unexpected_schema"),
        ("missing_column", "refused", "unexpected_schema"),
        ("missing_table", "refused", "unexpected_schema"),
        ("damaged", "unreadable", "corrupt_db"),
        ("header_only", "refused", None),
    ],
)
def test_s1_a_file_that_is_not_the_mlflow_store_is_said_so(
    paths: FactoryPaths, case: str, state: str, problem: str | None
) -> None:
    db = tracking.db_path(paths)
    if case == "empty":
        replace_db(paths, b"")
    elif case == "text":
        replace_db(paths, b"this is not a database" * 100)
    elif case in ("directory", "fifo"):
        db.unlink()
        db.mkdir() if case == "directory" else os.mkfifo(db)
    elif case == "other_schema":
        db.unlink()
        sql(paths, "CREATE TABLE studies (a)")
    elif case == "missing_column":
        sql(paths, "ALTER TABLE runs DROP COLUMN status")
    elif case == "missing_table":
        sql(paths, "DROP TABLE latest_metrics")
    elif case == "damaged":
        raw = bytearray(db.read_bytes())
        raw[100 : len(raw)] = os.urandom(len(raw) - 100)
        replace_db(paths, bytes(raw))
    elif case == "header_only":
        replace_db(paths, db.read_bytes()[:100])
    for query, read in (
        (TrackingQuery(), tracking.experiments),
        (TrackingRunsQuery(), tracking.runs),
        (TrackingQuery(), tracking.models),
    ):
        got = read(ReadModels(paths), query)  # type: ignore[operator]
        assert got.items is None and got.total.value is None, case
        assert got.store == state or (
            case in ("damaged", "header_only") and got.store in ("refused", "unreadable")
        ), (case, got.store, got.problem)
        if problem is not None and case != "damaged":
            assert got.problem == problem, case


def test_s1_a_locked_database_is_locked_and_read_again_later(
    paths: FactoryPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tracking, "BUSY_MS", 50)
    writer = sqlite3.connect(tracking.db_path(paths), isolation_level=None)
    try:
        writer.execute("BEGIN EXCLUSIVE")
        writer.execute("UPDATE experiments SET name = name")
        got = tracking.experiments(ReadModels(paths), TrackingQuery())
        assert (got.store, got.problem, got.items, got.total.value) == ("unreadable", "locked", None, None)
        writer.execute("ROLLBACK")
    finally:
        writer.close()
    assert tracking.experiments(ReadModels(paths), TrackingQuery()).store == "present"


def test_s1_a_hot_journal_is_not_recovered_by_the_reader(paths: FactoryPaths) -> None:
    db = tracking.db_path(paths)
    child = f"""
import os, signal, sqlite3
c = sqlite3.connect({str(db)!r}, isolation_level=None)
c.execute('PRAGMA cache_size=2'); c.execute('PRAGMA cache_spill=1')
c.execute('BEGIN EXCLUSIVE')
c.executemany('INSERT INTO params VALUES (?, ?, ?)', [('seed' + str(i), 'z' * 900, 'r') for i in range(400)])
os.kill(os.getpid(), signal.SIGKILL)
"""
    run = subprocess.run([sys.executable, "-I", "-c", child], check=False, timeout=60)
    assert run.returncode == -signal.SIGKILL
    journal = db.with_name(db.name + "-journal")
    assert journal.is_file()
    before = (digest(db), digest(journal))
    got = tracking.experiments(ReadModels(paths), TrackingQuery())
    assert (got.store, got.problem, got.items) == ("unreadable", "needs_recovery", None)
    assert (digest(db), digest(journal)) == before  # nothing was rolled back or removed


def test_s1_a_wal_store_is_read_with_what_was_committed_and_the_main_file_is_not_changed(
    paths: FactoryPaths,
) -> None:
    db = tracking.db_path(paths)
    writer = sqlite3.connect(db)
    try:
        assert writer.execute("PRAGMA journal_mode=WAL").fetchone()[0] == "wal"
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("INSERT INTO experiments VALUES (9, 'fraud_demo', 'x', 'active', 1, 1, 'default')")
        writer.commit()  # committed, only in the -wal file
        writer.execute(
            "INSERT INTO experiments VALUES (10, 'nlp_demo', 'x', 'active', 1, 1, 'default')"
        )  # not committed
        before = digest(db)
        got = tracking.experiments(ReadModels(paths), TrackingQuery())
        assert got.store == "present" and got.items is not None
        names = [i.experiment_name for i in got.items]
        assert (
            "fraud_demo" in names and "nlp_demo" not in names
        )  # the committed row, not the open transaction
        assert digest(db) == before
        writer.rollback()
    finally:
        writer.close()
    # a cleanly closed WAL database: SQLite itself may create the sidecars of a reader; the main file is unchanged
    before = digest(db)
    assert tracking.experiments(ReadModels(paths), TrackingQuery()).store == "present"
    assert digest(db) == before
    assert {p.name for p in db.parent.iterdir()} <= {"mlflow.db", "mlflow.db-wal", "mlflow.db-shm"}


# ----------------------------------------------------------------------------- rows at the edges


def test_s1_the_lists_say_what_the_store_holds(client: TestClient) -> None:
    experiments = get(client, "/api/tracking")
    assert experiments["store"] == "present" and experiments["total"]["value"] == 3
    items = by(experiments["items"], "experiment_id")
    assert list(items) == ["3", "2", "1"]  # newest id first
    assert (items["1"]["experiment_name"], items["1"]["kind"], items["1"]["case"]) == (
        "anomaly_demo",
        "case",
        "anomaly_demo",
    )
    assert (items["1"]["run_count"]["value"], items["1"]["deleted_run_count"]["value"]) == (1, 1)
    assert (items["2"]["kind"], items["2"]["quick_run"]) == ("quick", e2e.QUICK_RUN_ID)
    assert items["3"]["kind"] == "other" and items["3"]["experiment_name"].startswith("text-sha256:")
    assert items["3"]["run_count"]["value"] == 0  # a measured 0: the runs were read and there are none
    runs = get(client, "/api/tracking/runs?experiment=1")
    assert runs["total"]["value"] == 2 and runs["experiment"] == "1"
    rows = by(runs["items"], "run_id")
    deleted = rows[e2e.TRACKING_DELETED_RUN_ID]
    assert (deleted["lifecycle"], deleted["run_state"], deleted["ended_at"]) == ("deleted", "failed", None)
    assert deleted["run_name"].startswith("text-sha256:")
    assert (
        rows[RUN]["run_name"] == "anomaly_demo-iforest-0123456789abcdef0123"
        and rows[RUN]["run_state"] == "finished"
    )
    assert rows[RUN]["started_at"].startswith("2026-11-")
    models = by(get(client, "/api/tracking/models")["items"], "model_name")
    assert "anomaly_demo-robust-distance" in models and len(models) == 2
    version = models["anomaly_demo-robust-distance"]["versions"][0]
    assert (version["version"], version["stage"], version["version_state"], version["run_id"]) == (
        1,
        "none",
        "ready",
        RUN,
    )
    assert version["aliases"][0] == "live"  # the factory's own aliases come first
    assert (
        version["aliases"][1] == "text-sha256:" + hashlib.sha256(e2e.HOSTILE["url"].encode()).hexdigest()[:16]
    )
    assert len(version["aliases"]) == 2 and version["aliases_more"] is False
    assert {t["tag_name"]: t["setting"] for t in version["tags"]} == {
        "model_dir": "baseline",
        "factory.candidate_key": "anomaly_demo-iforest-0123456789abcdef0123",
    }
    assert version["hidden_tag_count"] == 1


def test_s1_a_run_shows_listed_names_withholds_values_and_counts_the_rest(client: TestClient) -> None:
    body = get(client, f"/api/tracking/runs/{RUN}")
    params = by(body["params"], "param_name")
    assert set(params) == {"model_id", "seed", "hp.learning_rate", "code_digest", "training_cutoff"}
    assert (params["model_id"]["setting"], params["model_id"]["value_kind"]) == ("iforest", "word")
    assert (params["seed"]["setting"], params["seed"]["value_kind"]) == (42, "number")
    assert params["hp.learning_rate"]["setting"] == 0.0123456
    assert params["code_digest"]["value_kind"] == "digest"
    assert params["training_cutoff"]["value_kind"] == "withheld"
    assert params["training_cutoff"]["setting"].startswith("text-sha256:")
    assert body["hidden_params"]["value"] == 1
    tags = by(body["tags"], "tag_name")
    assert set(tags) == {"factory.case_id", "factory.trial_key", "loss_assumption.status"}
    assert tags["loss_assumption.status"]["value_kind"] == "withheld"
    assert body["hidden_tags"]["value"] == 2
    metrics = by(body["metrics"], "metric_name")
    assert (
        set(metrics) == {"dev.average_precision", "fit.last_batch_loss"}
        and body["hidden_metrics"]["value"] == 1
    )
    dev = metrics["dev.average_precision"]
    assert (
        dev["optimistic"] is True
        and dev["latest"]["value"] == e2e.LONG_DECIMAL_VALUE
        and dev["latest"]["unit"] == "dev_metric"
    )
    assert dev["point_count"]["value"] == 1 and dev["points"] == []  # one point is not a trend
    loss = metrics["fit.last_batch_loss"]
    assert loss["optimistic"] is False and loss["point_count"]["value"] == 3
    assert [(p["step"], p["recorded"], p["reading"]["value"]) for p in loss["points"]] == [
        (0, "finite", 0.7512345),
        (1, "nan", None),
        (2, "finite", 0.2512345),
    ]
    assert loss["points"][1]["reading"]["state"] == "not_measured"
    assert [v["model_name"] for v in body["versions"]] == ["anomaly_demo-robust-distance"]
    text = json.dumps(body)
    for secret in (*e2e.CANARIES.values(), "/Users/", "file:", "<img", "<svg", "<script", e2e.FLOAT_CANARY):
        assert secret not in text, secret


BAD_NUMBERS = [
    (0.0, 1, "nan"),
    (float("inf"), 0, "positive_infinity"),
    (float("-inf"), 0, "negative_infinity"),
    (sys.float_info.max, 0, "positive_infinity"),
    (-sys.float_info.max, 0, "negative_infinity"),
    ("text", 0, "unreadable"),
    (None, 0, "unreadable"),
    (b"\x00", 0, "unreadable"),
    (1.0, 7, "unreadable"),
    (1.0, None, "unreadable"),
]


@pytest.mark.parametrize(("value", "is_nan", "recorded"), BAD_NUMBERS)
def test_s1_a_value_that_is_not_a_finite_number_is_not_measured_and_nothing_fails(
    paths: FactoryPaths, client: TestClient, value: object, is_nan: object, recorded: str
) -> None:
    sql(
        paths,
        "UPDATE latest_metrics SET value = ?, is_nan = ? WHERE key = 'dev.average_precision'",
        (value, is_nan),
    )
    sql(
        paths,
        "UPDATE metrics SET value = ?, is_nan = ? WHERE key = 'fit.last_batch_loss' AND step = 0",
        (value, is_nan),
    )
    metrics = by(get(client, f"/api/tracking/runs/{RUN}")["metrics"], "metric_name")
    latest = metrics["dev.average_precision"]
    assert latest["recorded"] == recorded and latest["latest"]["value"] is None
    assert latest["latest"]["state"] == ("refused" if recorded == "unreadable" else "not_measured")
    assert latest["latest"]["reason"] == ("unreadable" if recorded == "unreadable" else "unknown")
    point = metrics["fit.last_batch_loss"]["points"][0]
    assert point["recorded"] == recorded and point["reading"]["value"] is None
    assert metrics["fit.last_batch_loss"]["points"][2]["reading"]["value"] == 0.2512345


def test_s1_a_finite_zero_is_measured_as_zero(paths: FactoryPaths, client: TestClient) -> None:
    sql(paths, "UPDATE latest_metrics SET value = 0, is_nan = 0 WHERE key = 'dev.average_precision'")
    latest = by(get(client, f"/api/tracking/runs/{RUN}")["metrics"], "metric_name")["dev.average_precision"]
    assert (
        latest["recorded"] == "finite"
        and latest["latest"]["state"] == "measured"
        and latest["latest"]["value"] == 0
    )


@pytest.mark.parametrize("stamp", [0, -1, -(2**62), 2**62, 10**15, None, "yesterday", b"\x01", 1.5])
def test_s1_an_extreme_or_malformed_time_is_not_recorded_and_the_lists_answer(
    paths: FactoryPaths, client: TestClient, stamp: object
) -> None:
    sql(
        paths,
        "UPDATE experiments SET creation_time = ?, last_update_time = ? WHERE experiment_id = 1",
        (stamp, stamp),
    )
    sql(paths, "UPDATE runs SET start_time = ?, end_time = ? WHERE run_uuid = ?", (stamp, stamp, RUN))
    sql(paths, "UPDATE registered_models SET creation_time = ?, last_updated_time = ?", (stamp, stamp))
    sql(paths, "UPDATE model_versions SET creation_time = ?, last_updated_time = ?", (stamp, stamp))
    sql(paths, "UPDATE metrics SET timestamp = ?", (stamp,))
    experiment = by(get(client, "/api/tracking")["items"], "experiment_id")["1"]
    assert (
        experiment["created_at"] is None
        and experiment["updated_at"] is None
        and experiment["integrity"] == "ok"
    )
    run = by(get(client, "/api/tracking/runs")["items"], "run_id")[RUN]
    assert run["started_at"] is None and run["ended_at"] is None
    model = by(get(client, "/api/tracking/models")["items"], "model_name")["anomaly_demo-robust-distance"]
    assert model["created_at"] is None and model["versions"][0]["updated_at"] is None
    detail = get(client, f"/api/tracking/runs/{RUN}")
    assert detail["item"]["started_at"] is None
    assert by(detail["metrics"], "metric_name")["fit.last_batch_loss"]["points"][0]["at"] is None
    get(client, "/api/tracking/experiments/1")


def test_s1_ms_time_keeps_only_plausible_milliseconds() -> None:
    assert tracking.ms_time(1795000000123).isoformat() == "2026-11-18T11:06:40.123000+00:00"  # type: ignore[union-attr]
    for bad in (0, -5, True, 4_102_444_800_000, 10**30, None, "1795000000000", 1.0, math.nan):
        assert tracking.ms_time(bad) is None, bad


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("name", b"\x00\x01binary"),
        ("name", "x" * (tracking.MAX_BYTES + 1)),
        ("name", None),
        ("status", b"\x00"),
        ("lifecycle_stage", b"\x00"),
        ("experiment_id", "not a number"),
    ],
)
def test_s1_one_bad_run_row_refuses_only_that_row(
    paths: FactoryPaths, client: TestClient, column: str, value: object
) -> None:
    sql(paths, f"UPDATE runs SET {column} = ? WHERE run_uuid = ?", (value, RUN))
    body = get(client, "/api/tracking/runs")
    rows = by(body["items"], "run_id")
    bad = rows[RUN]
    if column == "name" and value is None:
        assert bad["integrity"] == "ok" and bad["run_name"] is None
        return
    assert bad["integrity"] == "unreadable" and body["refused"]["value"] == 1
    assert rows[QUICK]["integrity"] == "ok" and rows[QUICK]["run_name"].startswith("quick-")
    get(client, f"/api/tracking/runs/{RUN}")


def test_s1_invalid_utf8_and_a_wrong_run_id_refuse_only_their_rows(
    paths: FactoryPaths, client: TestClient
) -> None:
    sql(paths, "UPDATE experiments SET name = CAST(X'FFFE41' AS TEXT) WHERE experiment_id = 2")
    sql(paths, "UPDATE runs SET run_uuid = '../../etc' WHERE run_uuid = ?", (QUICK,))
    sql(
        paths,
        "UPDATE registered_models SET name = CAST(X'C328' AS TEXT) WHERE name <> 'anomaly_demo-robust-distance'",
    )
    experiments = get(client, "/api/tracking")
    assert by(experiments["items"], "experiment_id")["2"]["integrity"] == "unreadable"
    assert by(experiments["items"], "experiment_id")["1"]["experiment_name"] == "anomaly_demo"
    runs = get(client, "/api/tracking/runs")
    marks = [r for r in runs["items"] if r["run_id"].startswith("text-sha256:")]
    assert len(marks) == 1 and marks[0]["integrity"] == "unreadable" and runs["refused"]["value"] == 1
    models = get(client, "/api/tracking/models")
    assert models["refused"]["value"] == 1 and "anomaly_demo-robust-distance" in by(
        models["items"], "model_name"
    )
    assert "etc" not in json.dumps(runs)


def test_s1_a_bad_parameter_value_refuses_that_value_only(paths: FactoryPaths, client: TestClient) -> None:
    sql(paths, "UPDATE params SET value = X'8004' WHERE key = 'seed'")
    sql(paths, "UPDATE params SET value = ? WHERE key = 'model_id'", ("y" * (tracking.MAX_BYTES + 5),))
    sql(paths, "UPDATE tags SET value = CAST(X'FF' AS TEXT) WHERE key = 'factory.case_id'")
    body = get(client, f"/api/tracking/runs/{RUN}")
    params = by(body["params"], "param_name")
    for name in ("seed", "model_id"):
        assert (params[name]["value_kind"], params[name]["setting"]) == ("unreadable", None)
    assert params["hp.learning_rate"]["setting"] == 0.0123456
    assert by(body["tags"], "tag_name")["factory.case_id"]["value_kind"] == "unreadable"


def test_s1_a_table_that_cannot_be_read_empties_nothing_else(paths: FactoryPaths, client: TestClient) -> None:
    sql(paths, "ALTER TABLE params RENAME TO params_kept")
    sql(paths, "CREATE VIEW params AS SELECT user_id AS key, user_id AS value, run_uuid FROM runs")
    body = get(client, f"/api/tracking/runs/{RUN}")
    assert body["params"] is None and body["hidden_params"]["state"] == "refused"
    assert body["tags"] and body["metrics"]
    assert e2e.CANARIES["secret"] not in json.dumps(body)


# ----------------------------------------------------------------------------- bounds


def test_s1_pages_and_histories_are_bounded(
    paths: FactoryPaths, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = sqlite3.connect(tracking.db_path(paths))
    try:
        conn.executemany(
            "INSERT INTO metrics VALUES ('fit.last_batch_loss', ?, ?, ?, ?, 0)",
            [(i / 7, 1795000000000 + i, RUN, i) for i in range(3, 1003)],
        )
        conn.executemany(
            "INSERT INTO params VALUES (?, '1', ?)", [(f"hp.setting_{i}", RUN) for i in range(1100)]
        )
        conn.commit()
    finally:
        conn.close()
    body = get(client, f"/api/tracking/runs/{RUN}")
    loss = by(body["metrics"], "metric_name")["fit.last_batch_loss"]
    assert (
        loss["point_count"]["value"] == 1003
        and len(loss["points"]) == tracking.MAX_POINTS
        and loss["points_more"] is True
    )
    steps = [p["step"] for p in loss["points"]]
    assert steps == list(range(1003 - tracking.MAX_POINTS, 1003))  # the latest ones, in order
    assert len(body["params"]) == tracking.MAX_SHOWN and body["params_more"] is True
    # the read was cut, so how many names are not listed is not known
    assert body["hidden_params"]["state"] == "not_measured" and body["hidden_params"]["value"] is None
    for route in ("/api/tracking", "/api/tracking/runs", "/api/tracking/models"):
        assert client.get(route, params={"limit": 101}).status_code == 422
        assert client.get(route, params={"offset": -1}).status_code == 422
        assert client.get(route, params={"limit": 1}).json()["items"].__len__() == 1
    assert (
        client.get("/api/tracking/runs", params={"limit": 1, "offset": 1}).json()["items"][0]["run_id"]
        != client.get("/api/tracking/runs", params={"limit": 1}).json()["items"][0]["run_id"]
    )


@pytest.mark.parametrize(
    "query",
    [
        "experiment=abc",
        "experiment=-1",
        "experiment=1%20OR%201",
        "experiment=" + "9" * 20,
        "experiment=1&experiment=2",
        "unknown=1",
    ],
)
def test_s1_a_query_of_another_shape_is_refused(client: TestClient, query: str) -> None:
    assert client.get(f"/api/tracking/runs?{query}").status_code == 422


def test_s1_ids_at_the_edges_are_not_found_or_refused(client: TestClient) -> None:
    huge = "9" * 19  # larger than any stored 64-bit id
    got = get(client, f"/api/tracking/runs?experiment={huge}")
    assert got["items"] == [] and got["total"]["value"] == 0
    assert get(client, f"/api/tracking/experiments/{huge}", 404)["error"] == "not_found"
    assert get(client, "/api/tracking/experiments/77", 404)["error"] == "not_found"
    assert get(client, f"/api/tracking/runs/{'0' * 32}", 404)["error"] == "not_found"
    for route in (
        "/api/tracking/experiments/abc",
        "/api/tracking/runs/abc",
        f"/api/tracking/runs/{'A' * 32}",
    ):
        assert client.get(route).status_code == 422, route
    for route in DETAILS:
        assert client.get(route, params={"project": "anomaly_demo"}).status_code == 422, route
        assert client.post(route).status_code in (403, 405), route
    for route in LISTS:
        body = get(client, f"{route}?project=anomaly_demo")
        assert body["scope"] == {
            "project": "anomaly_demo",
            "model": None,
            "applied": "global",
            "unfiltered_sections": [],
        }
        assert client.post(route).status_code in (403, 405), route


def test_s1_the_routes_add_no_write(client: TestClient) -> None:
    doc = client.app.openapi()  # type: ignore[attr-defined]
    mine = {p: set(ops) for p, ops in doc["paths"].items() if p.startswith("/api/tracking")}
    assert set(mine) == {
        *LISTS,
        "/api/tracking/server",
        "/api/tracking/experiments/{experiment}",
        "/api/tracking/runs/{mlrun}",
    }
    assert all(methods == {"get"} for methods in mine.values())


# ----------------------------------------------------------------------------- the vocabularies are the owners'


def owner_words() -> dict[str, Any]:
    script = """
import importlib, json
out = {"dirs": [], "families": []}
for case in ("anomaly_demo", "fraud_demo", "forecast_demo", "recommendation_demo", "vision_demo", "nlp_demo"):
    pkg = importlib.import_module(f"mlops_factory.cases.{case}")
    out["dirs"] += list(getattr(pkg, "STAGE_MODELS", getattr(pkg, "MODELS", {})))
    out["families"] += list(importlib.import_module(f"mlops_factory.cases.{case}.models").FAMILIES.values())
print(json.dumps(out))
"""
    run = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=240, check=False
    )
    assert run.returncode == 0, run.stderr[-2000:]
    out: dict[str, Any] = json.loads(run.stdout.strip().splitlines()[-1])
    return out


def test_s1_the_vocabularies_are_the_owners_words() -> None:
    from mlops_factory.console.readmodels import quick_models as qm
    from mlops_factory.contracts.manifests import FailureClass

    owners = owner_words()
    assert set(tv.MODEL_DIRS) == set(owners["dirs"])
    assert set(owners["families"]) | set(get_args(qm.QuickFamily)) == set(tv.FAMILY_WORDS)
    assert set(tv.QUICK_FAMILIES) == set(get_args(qm.QuickFamily))
    assert set(tv.QUICK_METRICS) == set(get_args(qm.QuickMetric))
    assert set(tv.QUICK_VERDICTS) == set(get_args(qm.QuickVerdict))
    assert set(tv.QUICK_TASKS) == set(get_args(qm.QuickTask))
    assert set(tv.QUICK_STRATEGIES) == set(get_args(qm.QuickStrategy))
    assert set(tv.FAILURE_WORDS) == set(get_args(FailureClass))


def test_s1_the_names_the_factory_writes_are_listed() -> None:
    """Names observed in a store the factory wrote (parameters, metrics, tags of the six cases and a quick run)."""
    for name in (
        "model_id",
        "artifact.model.ubj",
        "artifact.model.skops",
        "hp.n_estimators",
        "cleaning.d02.cancelled_invoice_lines",
        "encoder.weights_digest",
        "backbone.revision",
        "subset.rows_digest",
        "best_param.C",
        "model_digest.final",
        "quick_run_id",
    ):
        assert tv.param_listed(name), name
    for name in (
        "dev.recall.class_9",
        "dev.slice.cold_start.ndcg_at_10",
        "dev.delta_mae.ci_low",
        "diff_vs_linear_hi",
        "test_average_precision_lo",
        "valid_average_precision",
        "resource.peak_rss_mib",
        "peak_rss_mib_process",
        "label.max_coverage_gap",
        "train.truncation_rate",
        "dev.slice.short.rows",
        "trials_failed",
        "fit.last_batch_loss",
        "dev.outside_catalog_rate",
    ):
        assert tv.metric_unit(name) is not None, name
    for name in (
        "factory.dataset.fraud-label-events.dev",
        "factory.dataset.quick-frame",
        "dev.recall_at_10.ci",
        "dev.slice.long.f1.status",
        "loss_assumption.status",
    ):
        assert tv.tag_listed(name), name
    for case in CASES:
        assert tv.shown_experiment(case)[1] == "case"
    for name, value in (
        ("score_direction", "higher_is_more_likely_spam"),
        ("tie_break", "score_desc,train_popularity_desc,stock_code_asc"),
        ("hp.channels", "16,32"),
        ("preprocess_version", "vision-mobilenet/2"),
    ):
        assert tv.shown_param(name, value)[1] == "word", (name, value)


@pytest.mark.parametrize(
    "name",
    [
        "mlflow.source.name",
        "mlflow.runName",
        "john smith",
        "hp.4111111111111111",
        "hp.card_1234567",
        "hp.api_key",
        "best_param.token",
        "artifact.secret.txt",
        "artifact.../x",
        "user_id",
        "cleaning.train.sk_live_0a1b",
    ],
)
def test_s1_other_names_are_not_listed(name: str) -> None:
    assert not tv.param_listed(name) and not tv.tag_listed(name) and tv.metric_unit(name) is None


@pytest.mark.parametrize(
    "value",
    [
        "/Users/someone/data.csv",
        "file:///tmp/x",
        "https://example.org/x",
        "john smith",
        "4111111111111111",
        "0004111",
        "nan",
        "inf",
        "1e999",
        "",
        "spam",
        "2026-02-05T23:59:29+00:00",
        "sk-live-0a1b2c3d4e5f",
        "anomaly_demo-iforest-zz",
    ],
)
def test_s1_other_values_are_withheld(value: str) -> None:
    for name in ("seed", "training_cutoff", "encoder.source_url", "hp.channels", "quick_run_id"):
        shown, kind = tv.shown_param(name, value)
        assert kind == "withheld" and str(shown).startswith("text-sha256:"), (name, value, shown)
    for name in (
        "factory.trial_key",
        "factory.case_id",
        "loss_assumption.status",
        "factory.signature_digest",
        "task",
    ):
        shown, kind = tv.shown_tag(name, value)
        assert kind == "withheld" and shown.startswith("text-sha256:"), (name, value, shown)


def test_s1_a_request_id_a_person_chose_is_never_shown() -> None:
    for value in ("req-forecast", "Req Forecast", "john-smith", "req-4111111111"):
        shown, kind = tv.shown_tag("factory.request_id", value)
        assert kind == "withheld" and shown.startswith("text-sha256:"), (value, shown)


def test_s1_no_tracking_model_needs_a_reviewed_free_string() -> None:
    from mlops_factory.console.schemas import REVIEWED_CODE_FIELDS, all_response_models

    mine = [m for m in all_response_models() if m.__name__.startswith("Tracking")]
    assert len(mine) >= 12
    assert not [f for f in REVIEWED_CODE_FIELDS if f.startswith("Tracking")]
    for pattern in (
        tv.TAG_VALUE_PATTERN,
        tv.PARAM_VALUE_PATTERN,
        tv.PARAM_NAME_PATTERN,
        tv.METRIC_NAME_PATTERN,
    ):
        rx = re.compile(pattern)
        for probe in (
            "spam",
            "ham",
            "spam-ham",
            "john-smith",
            "hello",
            "090-1234-5678",
            "sk-live-0a1b2c3d4e5f",
            "",
        ):
            assert not rx.fullmatch(probe), (probe, pattern[:60])


# ----------------------------------------------------------------------------- one item never takes the page


def run_page(client: TestClient) -> dict[str, Any]:
    return get(client, f"/api/tracking/runs/{RUN}")


def test_s1_a_list_value_longer_than_the_field_is_withheld_and_the_run_still_answers(
    paths: FactoryPaths, client: TestClient
) -> None:
    long = ",".join(["10000"] * 16)  # 95 characters: the shape of a list, more than the field holds
    short = ",".join(["1000"] * 16)  # 79 characters
    assert len(long) > tv.MAX_PARAM_SETTING >= len(short)
    for name, value in (("hp.channels", long), ("required_lags_hours", short)):
        sql(paths, "INSERT INTO params (key, value, run_uuid) VALUES (?,?,?)", (name, value, RUN))
    params = by(run_page(client)["params"], "param_name")
    assert params["hp.channels"]["value_kind"] == "withheld"
    assert params["hp.channels"]["setting"].startswith("text-sha256:")
    assert (params["required_lags_hours"]["setting"], params["required_lags_hours"]["value_kind"]) == (
        short,
        "word",
    )
    assert params["model_id"]["setting"] == "iforest"


@pytest.mark.parametrize(
    ("section", "function", "name"),
    [("params", "shown_param", "seed"), ("tags", "shown_tag", "factory.case_id")],
)
def test_s1_a_parameter_or_tag_that_cannot_be_built_is_refused_alone(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, section: str, function: str, name: str
) -> None:
    real = getattr(tv, function)

    def broken(key: str, value: str) -> tuple[Any, str]:
        return ("a sentence the model refuses!", "word") if key == name else real(key, value)

    monkeypatch.setattr(tv, function, broken)
    items = by(run_page(client)[section], "param_name" if section == "params" else "tag_name")
    assert (items[name]["value_kind"], items[name]["setting"]) == ("unreadable", None)
    assert [i for i in items.values() if i["value_kind"] not in ("unreadable",)]
    assert len(items) >= 3


def test_s1_a_version_tag_that_cannot_be_built_is_refused_alone(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = tv.shown_tag

    def broken(key: str, value: str) -> tuple[Any, str]:
        return ("a sentence the model refuses!", "word") if key == "model_dir" else real(key, value)

    monkeypatch.setattr(tv, "shown_tag", broken)
    version = run_page(client)["versions"][0]
    tags = by(version["tags"], "tag_name")
    assert tags["model_dir"]["value_kind"] == "unreadable" and version["integrity"] == "ok"
    assert tags["factory.candidate_key"]["value_kind"] == "word"


@pytest.mark.parametrize(
    ("bad", "metric", "step"),
    [("latest", "dev.average_precision", None), ("point", "fit.last_batch_loss", 0)],
)
def test_s1_a_metric_or_point_that_cannot_be_built_is_refused_alone(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, bad: str, metric: str, step: int | None
) -> None:
    real = tracking.metric_reading
    target = e2e.LONG_DECIMAL_VALUE if bad == "latest" else 0.7512345

    def broken(value: object, *args: Any, **kwargs: Any) -> Any:
        if value == target:
            raise ValueError("a value this reader cannot build")
        return real(value, *args, **kwargs)

    monkeypatch.setattr(tracking, "metric_reading", broken)
    metrics = by(run_page(client)["metrics"], "metric_name")
    assert set(metrics) == {"dev.average_precision", "fit.last_batch_loss"}
    if step is None:
        item = metrics[metric]
        assert item["recorded"] == "unreadable" and item["latest"]["state"] == "refused"
        assert item["points_state"] == "unreadable" and item["optimistic"] is True
        assert metrics["fit.last_batch_loss"]["latest"]["value"] == 0.2512345
    else:
        points = metrics[metric]["points"]
        assert [p["recorded"] for p in points] == ["unreadable", "nan", "finite"]
        assert points[0]["reading"]["state"] == "refused" and points[2]["reading"]["value"] == 0.2512345


def test_s1_a_version_that_cannot_be_built_is_refused_alone_in_both_views(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(name: str) -> str:
        raise ValueError("an alias this reader cannot build")

    monkeypatch.setattr(tv, "shown_alias", broken)
    version = run_page(client)["versions"][0]
    assert version["integrity"] == "unreadable" and version["aliases"] is None and version["tags"] is None
    models = by(get(client, "/api/tracking/models")["items"], "model_name")
    assert models["anomaly_demo-robust-distance"]["versions"][0]["integrity"] == "unreadable"
    assert len(models) == 2


@pytest.mark.parametrize(
    "name", ["hp.c4111_1111_1111_1111", "best_param.p_090_1234_5678", "cleaning.train.n123_456_789"]
)
def test_s1_a_family_suffix_with_digits_split_by_underscores_is_not_listed(name: str) -> None:
    assert not tv.param_listed(name)


def test_s1_a_family_suffix_that_holds_a_date_is_listed() -> None:
    for name in ("hp.sales_2023_12_31", "hp.n_estimators", "best_param.window_12_34_56_78"):
        assert tv.param_listed(name), name


# ----------------------------------------------------------------------------- the registry is not cut silently


def add_aliases(paths: FactoryPaths, count: int) -> None:
    for i in range(count):
        sql(
            paths,
            "INSERT INTO registered_model_aliases (alias, version, name, workspace)"
            " VALUES (?, 1, 'anomaly_demo-robust-distance', 'default')",
            (f"a{i:02d}",),
        )


def first_version(client: TestClient) -> dict[str, Any]:
    models = by(get(client, "/api/tracking/models")["items"], "model_name")
    version: dict[str, Any] = models["anomaly_demo-robust-distance"]["versions"][0]
    return version


def test_s1_other_version_tags_never_push_a_listed_one_out_and_are_counted(
    paths: FactoryPaths, client: TestClient
) -> None:
    for i in range(1100):  # all of them sort before the listed names
        sql(
            paths,
            "INSERT INTO model_version_tags (key, value, name, version, workspace)"
            " VALUES (?, 'x', 'anomaly_demo-robust-distance', 1, 'default')",
            (f"a_{i:04d}",),
        )
    version = first_version(client)
    assert {t["tag_name"] for t in version["tags"]} == {"model_dir", "factory.candidate_key"}
    assert version["hidden_tag_count"] == 1101


@pytest.mark.parametrize(("added", "shown", "more"), [(18, 20, False), (19, 20, True), (40, 20, True)])
def test_s1_aliases_beyond_the_cap_are_said_and_the_factorys_own_stay(
    paths: FactoryPaths, client: TestClient, added: int, shown: int, more: bool
) -> None:
    add_aliases(paths, added)  # they sort before `live`; the store holds `live` and a hostile one already
    version = first_version(client)
    assert version["aliases"][0] == "live"
    assert (len(version["aliases"]), version["aliases_more"]) == (shown, more)


def test_s1_an_alias_that_is_not_text_is_shown_as_a_marker_not_dropped(
    paths: FactoryPaths, client: TestClient
) -> None:
    sql(
        paths,
        "INSERT INTO registered_model_aliases (alias, version, name, workspace)"
        " VALUES (X'00FF', 1, 'anomaly_demo-robust-distance', 'default')",
    )
    version = first_version(client)
    assert len(version["aliases"]) == 3
    assert sum(a.startswith("text-sha256:") for a in version["aliases"]) == 2


# ----------------------------------------------------------------------------- a history never disappears


def add_series(paths: FactoryPaths, name: str, points: int) -> None:
    for step in range(points):
        sql(paths, "INSERT INTO metrics VALUES (?, 0.5, ?, ?, ?, 0)", (name, 1795000000000 + step, RUN, step))
    sql(paths, "INSERT INTO latest_metrics VALUES (?, 0.5, 1795000000000, ?, 0, ?)", (name, points - 1, RUN))


def test_s1_each_metric_says_what_became_of_its_points(client: TestClient) -> None:
    metrics = by(run_page(client)["metrics"], "metric_name")
    assert metrics["dev.average_precision"]["points_state"] == "too_few"
    assert metrics["fit.last_batch_loss"]["points_state"] == "listed"


@pytest.mark.parametrize("budget", [3, 4])  # nothing left, or one point left (no series)
def test_s1_a_history_beyond_the_answers_budget_is_over_budget_not_gone(
    paths: FactoryPaths, client: TestClient, monkeypatch: pytest.MonkeyPatch, budget: int
) -> None:
    add_series(paths, "dev.f1", 3)
    monkeypatch.setattr(tracking, "MAX_RUN_POINTS", budget)
    metrics = by(run_page(client)["metrics"], "metric_name")
    assert metrics["dev.f1"]["points_state"] == "listed" and len(metrics["dev.f1"]["points"]) == 3
    left_out = metrics["fit.last_batch_loss"]
    assert (left_out["points_state"], left_out["points"], left_out["points_more"]) == (
        "over_budget",
        [],
        True,
    )
    assert left_out["point_count"]["value"] == 3


def test_s1_a_history_that_cannot_be_read_is_unreadable_not_gone(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(*_args: Any, **_kwargs: Any) -> Any:
        raise tracking._Failed("unreadable", "corrupt_db")

    monkeypatch.setattr(tracking, "_history", failing)
    loss = by(run_page(client)["metrics"], "metric_name")["fit.last_batch_loss"]
    assert (loss["points_state"], loss["points"], loss["points_more"]) == ("unreadable", [], True)
    assert loss["point_count"]["value"] == 3 and loss["latest"]["value"] == 0.2512345


def test_s1_points_that_cannot_be_counted_are_unreadable(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tracking, "_point_counts", lambda *_a: None)
    for item in run_page(client)["metrics"]:
        assert item["points_state"] == "unreadable" and item["point_count"]["state"] == "refused"


# ----------------------------------------------------------------------------- every dev and valid value


def test_s1_every_dev_or_valid_metric_is_optimistic_and_keeps_its_unit(
    paths: FactoryPaths, client: TestClient
) -> None:
    dev = {
        "dev.threshold": "value",
        "dev.coverage": "value",
        "dev.outside_catalog_rate": "value",
        "dev.truncation_rate": "value",
        "dev.rows": "count",
        "dev.slice.short.rows": "count",
        "dev.f1": "dev_metric",
        "valid_roc_auc": "dev_metric",
    }
    other = {"train.truncation_rate": "value", "test_roc_auc": "score", "n_features": "count"}
    for name in (*dev, *other):
        add_series(paths, name, 2)
    metrics = by(run_page(client)["metrics"], "metric_name")
    for name, unit in {**dev, **other}.items():
        item, optimistic = metrics[name], name in dev
        assert item["optimistic"] is optimistic, name
        for reading in (item["latest"], *(p["reading"] for p in item["points"])):
            assert reading["unit"] == unit and reading["value"] == 0.5, name
            assert (reading["note"] == tracking.NOTE_OPTIMISTIC) is optimistic, name


# ----------------------------------------------------------------------------- journal files and bounds


@pytest.mark.parametrize("kind", ["pipe", "directory"])
@pytest.mark.parametrize("suffix", tracking.SIDECARS)
def test_s1_a_journal_file_that_is_not_a_regular_file_is_refused_not_waited_for(
    paths: FactoryPaths, suffix: str, kind: str
) -> None:
    side = tracking.db_path(paths).with_name(tracking.DB_NAME + suffix)
    if kind == "pipe":
        os.mkfifo(side)
    else:
        side.mkdir()
    answers: list[Any] = []
    reader = threading.Thread(
        target=lambda: answers.append(tracking.experiments(ReadModels(paths), TrackingQuery())), daemon=True
    )
    reader.start()
    reader.join(20)
    assert not reader.is_alive(), "the reader is waiting on the file"
    got = answers[0]
    assert (got.store, got.problem, got.items) == ("refused", "not_a_file", None)


@pytest.mark.parametrize(
    "value",
    ["y\x00" + "z" * (tracking.MAX_BYTES + 1), "\u00e9" * (tracking.MAX_BYTES // 2 + 1)],
    ids=["after-a-nul", "multibyte"],
)
def test_s1_the_bound_counts_every_byte_of_a_stored_value(
    paths: FactoryPaths, client: TestClient, value: str
) -> None:
    sql(paths, "UPDATE params SET value = ? WHERE key = 'model_id'", (value,))
    sql(paths, "UPDATE experiments SET name = ? WHERE experiment_id = 2", (value,))
    with tracking.open_store(paths) as store:
        row = tracking._rows(
            store, f"SELECT {tracking._bounded('value')} FROM params WHERE key = 'model_id'"
        )[0]
        assert row["value"] == b"\x00"  # the stored text was not read
    params = by(run_page(client)["params"], "param_name")
    assert params["model_id"]["value_kind"] == "unreadable"
    experiments = by(get(client, "/api/tracking")["items"], "experiment_id")
    assert experiments["2"]["integrity"] == "unreadable" and experiments["1"]["integrity"] == "ok"


def test_s1_points_are_counted_for_the_listed_metrics_only(
    paths: FactoryPaths, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    conn = sqlite3.connect(tracking.db_path(paths))
    try:
        conn.executemany(
            "INSERT INTO metrics VALUES (?, 1.0, 1795000000000, ?, 0, 0)",
            [(f"unlisted metric {i}", RUN) for i in range(3000)],
        )
        conn.commit()
    finally:
        conn.close()
    real = tracking._rows
    grouped: list[int] = []

    def counting(store: Any, statement: str, args: Any = ()) -> Any:
        rows = real(store, statement, args)
        if "GROUP BY metrics.key" in statement:
            grouped.append(len(rows))
        return rows

    monkeypatch.setattr(tracking, "_rows", counting)
    metrics = by(run_page(client)["metrics"], "metric_name")
    assert grouped == [2]  # one row per listed metric, whatever else the run recorded
    assert metrics["fit.last_batch_loss"]["point_count"]["value"] == 3


@pytest.mark.parametrize(
    "stage", ["X'00'", "NULL", "CAST(X'FF' AS TEXT)", f"hex(zeroblob({tracking.MAX_BYTES}))"]
)
def test_s1_a_run_whose_lifecycle_cannot_be_read_makes_its_experiments_counts_unknown(
    paths: FactoryPaths, client: TestClient, stage: str
) -> None:
    sql(paths, f"UPDATE runs SET lifecycle_stage = {stage} WHERE run_uuid = ?", (RUN,))
    experiments = by(get(client, "/api/tracking")["items"], "experiment_id")
    for field in ("run_count", "deleted_run_count"):
        measure = experiments["1"][field]
        assert (measure["state"], measure["value"]) == ("refused", None), field
    assert experiments["2"]["run_count"]["value"] == 1  # another experiment is still counted
    assert experiments["2"]["deleted_run_count"]["value"] == 0
    detail = get(client, "/api/tracking/experiments/1")["item"]
    assert detail["run_count"]["value"] is None
