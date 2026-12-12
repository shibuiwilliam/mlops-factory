"""Y32-S2: the Tracking screens on a REAL MLflow store: only the allowlisted tables and columns are read, names
and URIs are shown only through the allowlist and the marker, no path leaves the console, and a `quick/<run id>`
experiment leads to the run's Quick detail.

The store is NOT written by hand: a CHILD process runs the real quick pipeline once on a small synthetic table
(booster families switched off) and then writes case runs, a metric history with a NaN and an infinity, a
deleted run, a registered model with an alias and tags, hostile names and an artifact through the factory's own
`MlflowTracking` adapter and MLflow's client. The pytest process and the console never import mlflow. Canaries are
then written into every column the console must not read (artifact locations and URIs, source paths, users,
descriptions, status messages).

* the answers are compared with the database as this test reads it with its own SQL, not with the code under test;
* every column the reader reads is recorded through its authorizer and is on the allowlist, and the allowlisted
  columns exist in the real schema;
* no answer holds a canary, a path of this machine, an artifact URI or the artifact's file name; the store is not
  changed by the reads and the console process never loads mlflow;
* the answers are recorded and the screens are rendered from them by Vitest (`console/src/trackingLive.test.tsx`,
  run with `Y32_LIVE_FIXTURES`): from the list, the quick experiment's link opens the Quick detail of that run, and
  the experiment and run screens render. Without Node or `console/node_modules` that part FAILS (never skips).
"""

# ruff: noqa: E501  (the long lines are quoted SQL, the child script and sentences of the description)

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from filelock import FileLock

from mlops_factory.console.app import create_app
from mlops_factory.console.readmodels import tracking
from mlops_factory.console.webcheck import offline_env
from mlops_factory.paths import FactoryPaths

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
PORT = 8333
BASE = f"http://127.0.0.1:{PORT}"
CANARY = "CANARYy32value"
ALIAS_CANARY = "canary-y32-owner"
CASE_KEY = "anomaly_demo-iforest-0123456789abcdef0123"
DELETED_KEY = "anomaly_demo-baseline-abcdef0123456789abcd"

CHILD = r"""
import json, math, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

from mlops_factory.approval.tokens import register_actor
from mlops_factory.contracts.base import Role
from mlops_factory.control.db import connect, migrate
from mlops_factory.paths import FactoryPaths
from mlops_factory.quick import pipeline
from mlops_factory.quick.request import QuickRequest

root, canary, alias_canary, case_key, deleted_key = sys.argv[1], *sys.argv[2:6]
paths = FactoryPaths(Path(root))
conn = connect(paths.control_db); migrate(conn); conn.close()
register_actor(paths, "alice", Role.reviewer)
rng = np.random.default_rng(32)
n = 140
x1, x2 = rng.normal(size=n), rng.normal(size=n)
frame = pd.DataFrame({"x1": x1, "x2": x2, "kind": rng.choice([canary + "_u", canary + "_v"], size=n),
                      "y": (x1 + 0.6 * rng.normal(size=n) > 0).astype(int)})
data = Path(root) / "table.csv"
frame.to_csv(data, index=False)
run = pipeline.run_quick(paths, QuickRequest(data=str(data), target="y", trials=4, minutes=2))

from mlops_factory.tracking.mlflow_adapter import DatasetRef, MlflowTracking, TrialRecord

store = MlflowTracking.local(paths.mlflow)
base = dict(trial_key=case_key, experiment="anomaly_demo", case_id="anomaly_demo",
            params={"model_id": "iforest", "model_dir": "iforest", "seed": 7, "hp.n_estimators": 100,
                    "hp.learning_rate": 0.0000123456, "score_direction": "higher_is_more_anomalous",
                    "training_cutoff": canary + "-2026-02-05", "customer_email": canary + "@example.org"},
            datasets=[DatasetRef(name="anomaly-features.dev", digest="sha256:" + "d" * 64, context="dev",
                                 source="work/anomaly_demo/features/dev.parquet")],
            tags={"loss_assumption.status": "pending", "canary.owner": canary})
live = store.record(TrialRecord(**base, status="RUNNING"))
client = store.client
for step, value in enumerate((0.91, math.nan, 0.45123456, math.inf)):
    client.log_metric(live.run_id, "fit.last_batch_loss", value, step=step)
client.log_metric(live.run_id, "dev.recall_at_alert_rate", math.nan)
client.log_metric(live.run_id, "dev.average_precision", 0.8123456789)
client.log_metric(live.run_id, "label.max_coverage_gap", -math.inf)
client.log_metric(live.run_id, canary + ".metric", 123456.0)
client.set_tag(live.run_id, "mlflow.source.name", "/Users/someone/" + canary + "/train.py")
artifact = Path(root) / (canary + "-artifact.json")
artifact.write_text("{}")
client.log_artifact(live.run_id, str(artifact), artifact_path="model")
store.record(TrialRecord(**base, status="FINISHED"))
info = client.get_run(live.run_id).info
source = info.artifact_uri.rstrip("/") + "/model"
store.ensure_model_version("anomaly_demo-iforest", live.run_id, source, case_key, tags={"model_dir": "iforest", "note": canary})
store.set_alias("anomaly_demo-iforest", "live", 1)
store.set_alias("anomaly_demo-iforest", alias_canary, 1)
client.update_model_version("anomaly_demo-iforest", "1", description=canary + " description")
deleted = store.record(TrialRecord(trial_key=deleted_key, experiment="anomaly_demo", case_id="anomaly_demo", status="FINISHED"))
client.delete_run(deleted.run_id)
hostile = client.create_experiment("john smith " + canary, artifact_location=(Path(root) / "hostile").as_uri())
other = client.create_run(hostile, run_name=canary + " run")
client.set_terminated(other.info.run_id, "KILLED")
client.create_registered_model(canary + "-model", description=canary)
quick_exp = client.get_experiment_by_name("quick/" + run.run_id)
print("Y32CHILD " + json.dumps({"quick_run": run.run_id, "quick_experiment": quick_exp.experiment_id,
                                "case_run": live.run_id, "deleted_run": deleted.run_id,
                                "hostile_experiment": hostile, "hostile_run": other.info.run_id,
                                "mlflow_loaded": "mlflow" in sys.modules}))
"""

FORBIDDEN_COLUMNS = {
    "experiments": ("artifact_location",),
    "runs": ("artifact_uri", "source_name", "user_id", "entry_point_name", "source_version"),
    "registered_models": ("description",),
    "model_versions": ("description", "user_id", "source", "status_message", "run_link", "storage_location"),
}


class World:
    def __init__(self, paths: FactoryPaths, ids: dict[str, Any]) -> None:
        self.paths, self.ids = paths, ids

    def sql(self, statement: str, args: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
        conn = sqlite3.connect(tracking.db_path(self.paths).as_uri() + "?mode=ro", uri=True)
        try:
            return conn.execute(statement, args).fetchall()
        finally:
            conn.close()


def build(root: Path) -> dict[str, Any]:
    root.mkdir(parents=True)
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    env = dict(os.environ)
    env["FACTORY_QUICK_DISABLE_BOOSTERS"] = "1"
    env["FACTORY_NO_NETWORK"] = "1"
    run = subprocess.run(
        [sys.executable, "-c", CHILD, str(root), CANARY, ALIAS_CANARY, CASE_KEY, DELETED_KEY],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
        check=False,
    )
    assert run.returncode == 0, run.stderr[-3000:]
    line = next(x for x in run.stdout.splitlines() if x.startswith("Y32CHILD "))
    ids: dict[str, Any] = json.loads(line.removeprefix("Y32CHILD "))
    assert ids["mlflow_loaded"] is True  # the child really wrote the store with mlflow
    conn = sqlite3.connect(tracking.db_path(FactoryPaths(root)))
    try:
        for table, columns in FORBIDDEN_COLUMNS.items():
            for column in columns:
                conn.execute(
                    f"UPDATE {table} SET {column} = ?", (f"/Users/someone/{CANARY}/{table}.{column}",)
                )
        conn.commit()
    finally:
        conn.close()
    return ids


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> World:
    """The store, built once per pytest session (shared by the xdist workers)."""
    base = tmp_path_factory.getbasetemp()
    shared = base.parent if os.environ.get("PYTEST_XDIST_WORKER") else base
    root, done = shared / "y32-world" / "proj", shared / "y32-world.json"
    with FileLock(str(shared / "y32-world.lock"), timeout=900):
        if not done.is_file():
            done.write_text(json.dumps(build(root)), encoding="utf-8")
    return World(FactoryPaths(root), json.loads(done.read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def client(world: World) -> Iterator[TestClient]:
    app = create_app(world.paths.root, port=PORT, default_static=False)
    with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
        yield c
    app.state.console.close()


def get(client: TestClient, route: str) -> dict[str, Any]:
    answer = client.get(route)
    assert answer.status_code == 200, (route, answer.status_code, answer.text[:300])
    body: dict[str, Any] = answer.json()
    return body


def every_answer(client: TestClient, world: World) -> dict[str, dict[str, Any]]:
    """Every list and every detail the Tracking screens read, keyed by the request the frontend sends."""
    out: dict[str, dict[str, Any]] = {}
    for route in (
        "/api/tracking?limit=50&offset=0",
        "/api/tracking/models?limit=50&offset=0",
        "/api/tracking/runs?limit=50&offset=0",
    ):
        out[route] = get(client, route)
    for (exp,) in world.sql("SELECT experiment_id FROM experiments"):
        out[f"/api/tracking/experiments/{exp}"] = get(client, f"/api/tracking/experiments/{exp}")
        route = f"/api/tracking/runs?limit=50&offset=0&experiment={exp}"
        out[route] = get(client, route)
    for (run,) in world.sql("SELECT run_uuid FROM runs"):
        out[f"/api/tracking/runs/{run}"] = get(client, f"/api/tracking/runs/{run}")
    return out


def marker(text: str) -> str:
    return "text-sha256:" + hashlib.sha256(text.encode()).hexdigest()[:16]


def by(items: list[dict[str, Any]], field: str) -> dict[Any, dict[str, Any]]:
    return {i[field]: i for i in items}


def test_the_real_schema_has_every_allowlisted_column_and_the_forbidden_ones(world: World) -> None:
    for table, columns in tracking.ALLOWED.items():
        have = {r[1] for r in world.sql(f"PRAGMA table_info({table})")}
        assert set(columns) <= have, (table, set(columns) - have)
    for table, columns in FORBIDDEN_COLUMNS.items():
        have = {r[1] for r in world.sql(f"PRAGMA table_info({table})")}
        assert set(columns) <= have and not set(columns) & set(tracking.ALLOWED[table])
    assert world.sql("PRAGMA journal_mode")[0][0] == "delete"  # MLflow's store uses the rollback journal


def test_the_experiments_and_runs_are_the_stores(world: World, client: TestClient) -> None:
    experiments = get(client, "/api/tracking?limit=100")
    assert experiments["store"] == "present" and experiments["refused"]["value"] == 0
    stored = {
        str(i): (n, s)
        for i, n, s in world.sql("SELECT experiment_id, name, lifecycle_stage FROM experiments")
    }
    items = by(experiments["items"], "experiment_id")
    assert set(items) == set(stored) and experiments["total"]["value"] == len(stored)
    for exp, (name, stage) in stored.items():
        item = items[exp]
        assert item["lifecycle"] == stage
        for lifecycle, field in (("active", "run_count"), ("deleted", "deleted_run_count")):
            want = world.sql(
                "SELECT COUNT(*) FROM runs WHERE experiment_id = ? AND lifecycle_stage = ?",
                (int(exp), lifecycle),
            )[0][0]
            assert item[field]["value"] == want, (name, field)
    names = {i["experiment_name"]: i for i in items.values()}
    assert (
        names["anomaly_demo"]["kind"] == "case" and names["anomaly_demo"]["deleted_run_count"]["value"] == 1
    )
    assert names["Default"]["kind"] == "default"
    quick = names[f"quick/{world.ids['quick_run']}"]
    assert (quick["kind"], quick["quick_run"], quick["experiment_id"]) == (
        "quick",
        world.ids["quick_run"],
        world.ids["quick_experiment"],
    )
    hostile = items[world.ids["hostile_experiment"]]
    assert (hostile["kind"], hostile["experiment_name"]) == ("other", marker("john smith " + CANARY))
    runs = get(client, "/api/tracking/runs?limit=100")
    stored_runs = {
        r: (n, s.lower(), e)
        for r, n, s, e in world.sql("SELECT run_uuid, name, status, experiment_id FROM runs")
    }
    rows = by(runs["items"], "run_id")
    assert set(rows) == set(stored_runs) and runs["total"]["value"] == len(stored_runs)
    for run, (name, status, exp) in stored_runs.items():
        assert (rows[run]["run_state"], rows[run]["experiment_id"]) == (status, str(exp))
        if run == world.ids["hostile_run"]:
            assert rows[run]["run_name"] == marker(name)
        else:
            assert rows[run]["run_name"] == name, name  # every run name the factory wrote has a listed shape
    assert rows[world.ids["deleted_run"]]["lifecycle"] == "deleted"
    mine = get(client, f"/api/tracking/runs?experiment={world.ids['quick_experiment']}&limit=100")
    assert (
        mine["total"]["value"]
        == len([1 for v in stored_runs.values() if str(v[2]) == world.ids["quick_experiment"]])
        > 3
    )


def test_the_quick_experiment_leads_to_the_quick_detail(world: World, client: TestClient) -> None:
    item = get(client, f"/api/tracking/experiments/{world.ids['quick_experiment']}")["item"]
    assert item["quick_run"] == world.ids["quick_run"]
    detail = get(client, f"/api/quick/{item['quick_run']}")
    assert detail["experiment"] == item["experiment_name"] and detail["item"]["run_state"] == "succeeded"
    # and back: the Quick detail finds the experiment of its name in the real store (the id this test read)
    assert (detail["tracking_state"], detail["tracking_experiment_id"]) == (
        "found",
        world.ids["quick_experiment"],
    )


def test_every_name_a_real_quick_run_writes_is_listed_and_its_values_shown(
    world: World, client: TestClient
) -> None:
    runs = [
        r
        for (r,) in world.sql(
            "SELECT run_uuid FROM runs WHERE experiment_id = ?", (int(world.ids["quick_experiment"]),)
        )
    ]
    assert len(runs) > 3
    seen_final = False
    for run in runs:
        body = get(client, f"/api/tracking/runs/{run}")
        stored = dict(world.sql("SELECT key, value FROM params WHERE run_uuid = ?", (run,)))
        params = by(body["params"], "param_name")
        assert set(params) == set(stored) and body["hidden_params"]["value"] == 0, set(stored) - set(params)
        assert [p for p in params.values() if p["value_kind"] in ("withheld", "unreadable")] == [], body[
            "params"
        ]
        keys = {k for (k,) in world.sql("SELECT key FROM tags WHERE run_uuid = ?", (run,))}
        hidden = {k for k in keys if k.startswith("mlflow.")}
        assert set(by(body["tags"], "tag_name")) == keys - hidden and body["hidden_tags"]["value"] == len(
            hidden
        )
        assert [t for t in body["tags"] if t["value_kind"] in ("withheld", "unreadable")] == []
        metrics = {
            k: v for k, v in world.sql("SELECT key, value FROM latest_metrics WHERE run_uuid = ?", (run,))
        }
        shown = {m["metric_name"]: m for m in body["metrics"]}
        assert set(shown) == set(metrics) and body["hidden_metrics"]["value"] == 0, set(metrics) - set(shown)
        for name, value in metrics.items():
            assert shown[name]["latest"]["value"] == value, name
            assert shown[name]["optimistic"] == (name.startswith(("dev.", "valid_"))), name
        seen_final = seen_final or (
            params["quick_run_id"]["setting"] == world.ids["quick_run"] and "test_average_precision" in shown
        )
    assert seen_final


def test_a_case_run_shows_listed_names_markers_and_counts_and_its_history(
    world: World, client: TestClient
) -> None:
    run = world.ids["case_run"]
    body = get(client, f"/api/tracking/runs/{run}")
    assert body["item"]["run_name"] == CASE_KEY and body["item"]["run_state"] == "finished"
    assert body["experiment"]["experiment_name"] == "anomaly_demo"
    params = by(body["params"], "param_name")
    assert (
        params["seed"]["setting"],
        params["hp.n_estimators"]["setting"],
        params["model_id"]["setting"],
    ) == (7, 100, "iforest")
    assert params["hp.learning_rate"]["setting"] == 1.23456e-05
    assert params["score_direction"]["value_kind"] == "word"
    assert params["training_cutoff"] == {
        "param_name": "training_cutoff",
        "setting": marker(CANARY + "-2026-02-05"),
        "value_kind": "withheld",
    }
    assert "customer_email" not in params and body["hidden_params"]["value"] == 1
    tags = by(body["tags"], "tag_name")
    assert (
        tags["factory.trial_key"]["setting"] == CASE_KEY
        and tags["factory.case_id"]["setting"] == "anomaly_demo"
    )
    assert tags["factory.dataset.anomaly-features.dev"]["setting"] == "sha256:" + "d" * 64
    stored_tags = {k for (k,) in world.sql("SELECT key FROM tags WHERE run_uuid = ?", (run,))}
    assert body["hidden_tags"]["value"] == len(stored_tags - set(tags)) >= 3
    assert not any(k.startswith("mlflow.") or "canary" in k for k in tags)
    metrics = by(body["metrics"], "metric_name")
    assert body["hidden_metrics"]["value"] == 1 and not any(CANARY in k for k in metrics)
    assert (
        metrics["dev.average_precision"]["latest"]["value"] == 0.8123456789
        and metrics["dev.average_precision"]["optimistic"]
    )
    nan = metrics["dev.recall_at_alert_rate"]
    assert (nan["recorded"], nan["latest"]["state"], nan["latest"]["value"]) == ("nan", "not_measured", None)
    assert metrics["label.max_coverage_gap"]["recorded"] == "negative_infinity"
    assert metrics["label.max_coverage_gap"]["latest"]["value"] is None
    loss = metrics["fit.last_batch_loss"]
    assert loss["point_count"]["value"] == 4
    assert [(p["step"], p["recorded"], p["reading"]["value"]) for p in loss["points"]] == [
        (0, "finite", 0.91),
        (1, "nan", None),
        (2, "finite", 0.45123456),
        (3, "positive_infinity", None),
    ]
    assert all(p["at"] is not None for p in loss["points"])
    assert [(v["model_name"], v["version"], v["run_id"]) for v in body["versions"]] == [
        ("anomaly_demo-iforest", 1, run)
    ]


def test_the_registry_shows_versions_aliases_and_tags_without_where_the_model_is(
    world: World, client: TestClient
) -> None:
    body = get(client, "/api/tracking/models?limit=100")
    assert body["total"]["value"] == 2 and body["refused"]["value"] == 0
    models = by(body["items"], "model_name")
    assert set(models) == {"anomaly_demo-iforest", marker(CANARY + "-model")}
    model = models["anomaly_demo-iforest"]
    assert model["case"] == "anomaly_demo" and model["version_count"]["value"] == 1
    version = model["versions"][0]
    assert (version["version"], version["stage"], version["version_state"]) == (1, "none", "ready")
    assert sorted(version["aliases"]) == sorted(["live", marker(ALIAS_CANARY)])
    assert {t["tag_name"]: t["setting"] for t in version["tags"]} == {
        "factory.candidate_key": CASE_KEY,
        "model_dir": "iforest",
    }
    assert version["hidden_tag_count"] == 1
    assert models[marker(CANARY + "-model")]["versions"] == []


def test_no_answer_holds_a_path_a_uri_or_a_canary(world: World, client: TestClient) -> None:
    answers = every_answer(client, world)
    assert len(answers) > 10
    stored = " ".join(
        str(v) for row in world.sql("SELECT artifact_uri, source_name, user_id FROM runs") for v in row
    )
    assert CANARY in stored  # the canaries really are in the forbidden columns
    for route, body in answers.items():
        text = json.dumps(body)
        for forbidden in (
            CANARY,
            ALIAS_CANARY,
            "john smith",
            "/Users/",
            "file:",
            "mlflow-artifacts",
            str(world.paths.root),
            str(world.paths.root.parent),
            "artifacts/",
            "-artifact.json",
            "table.csv",
            "model/signature",
            "Traceback",
        ):
            assert forbidden not in text, (route, forbidden)
    sources = {s["path"] for body in answers.values() for s in body["sources"]}
    assert sources == {".factory/mlflow/mlflow.db"}


def test_only_allowlisted_columns_are_read_and_the_store_is_not_changed(
    world: World, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    read: set[tuple[str, str]] = set()
    refused: list[tuple[Any, ...]] = []
    real = tracking._authorize

    def recording(action: int, first: str | None, second: str | None, db: str | None, src: str | None) -> int:
        verdict = real(action, first, second, db, src)
        if verdict != sqlite3.SQLITE_OK:
            refused.append((action, first, second))
        elif action == sqlite3.SQLITE_READ and second:
            read.add((str(first), second))
        return verdict

    monkeypatch.setattr(tracking, "_authorize", recording)
    db = tracking.db_path(world.paths)
    before = (
        hashlib.sha256(db.read_bytes()).hexdigest(),
        db.stat().st_mtime_ns,
        sorted(p.name for p in db.parent.iterdir()),
    )
    every_answer(client, world)
    assert refused == []  # the reader never even asks for a column that is not allowed
    allowed = {(t, c) for t, cols in tracking.ALLOWED.items() for c in cols}
    assert read <= allowed, read - allowed
    assert {
        ("experiments", "name"),
        ("runs", "run_uuid"),
        ("params", "value"),
        ("metrics", "step"),
        ("model_versions", "run_id"),
    } <= read
    after = (
        hashlib.sha256(db.read_bytes()).hexdigest(),
        db.stat().st_mtime_ns,
        sorted(p.name for p in db.parent.iterdir()),
    )
    assert after == before


def test_the_console_process_that_serves_the_store_never_loads_mlflow(world: World) -> None:
    script = f"""
import json, pathlib, sys
from fastapi.testclient import TestClient
from mlops_factory.console.app import create_app
app = create_app(pathlib.Path({str(world.paths.root)!r}), port={PORT}, default_static=False)
with TestClient(app, base_url={BASE!r}) as c:
    codes = [c.get(r).status_code for r in ["/api/tracking", "/api/tracking/runs", "/api/tracking/models", "/api/tracking/runs/{world.ids["case_run"]}"]]
app.state.console.close()
print(json.dumps([codes, sorted(m for m in sys.modules if m.split(".")[0] == "mlflow" or m.endswith("mlflow_adapter"))]))
"""
    run = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=240, check=False
    )
    assert run.returncode == 0, run.stderr[-2000:]
    assert json.loads(run.stdout.strip().splitlines()[-1]) == [[200] * 4, []]
    assert CANARY not in run.stdout + run.stderr


def test_the_real_answers_are_rendered_by_the_screens(
    world: World, client: TestClient, tmp_path: Path
) -> None:
    problems = [
        name
        for name, found in (("node", shutil.which("node")), ("npm", shutil.which("npm")))
        if found is None
    ]
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y32 needs the frontend toolchain, not a skip: " + ", ".join(problems) + " (make console-setup)"
    )
    answers = every_answer(client, world)
    quick = world.ids["quick_run"]
    for route in ("/api/me", "/api/kill-switch", "/api/csrf", f"/api/quick/{quick}"):
        answers[route] = get(client, route)
    fixtures = tmp_path / "recorded.json"
    fixtures.write_text(
        json.dumps(
            {"ids": world.ids, "answers": {k: {"status": 200, "body": v} for k, v in answers.items()}}
        ),
        encoding="utf-8",
    )
    report = tmp_path / "report.json"
    env = dict(offline_env(os.environ, sys.executable))
    for name in list(env):
        if name.endswith("_LIVE_FIXTURES"):
            env.pop(name)
    env["Y32_LIVE_FIXTURES"] = str(fixtures)
    run = subprocess.run(
        [
            "npx",
            "--no-install",
            "vitest",
            "run",
            "--reporter=json",
            f"--outputFile={report}",
            "src/trackingLive.test.tsx",
        ],
        cwd=CONSOLE,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert report.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-800:]}"
    results = json.loads(report.read_text(encoding="utf-8"))
    tests = [t for s in results["testResults"] for t in s["assertionResults"]]
    assert len(tests) == 4, [t["fullName"] for t in tests]
    assert [t["status"] for t in tests] == ["passed"] * 4, [
        (t["fullName"], t["status"], t.get("failureMessages")) for t in tests
    ]
    assert run.returncode == 0
