"""Y33-S2: a candidate's dev metrics are shown only when the record holds them, said to be not recorded
otherwise, and marked optimistic; the Evaluations screens show real acceptance reports (ADR-0077, design 17
section 8.3).

The project is the console's browser-check fixture (`e2echeck.build_fixture_project`): candidates frozen by
the real anomaly freeze, whose dev metrics the real training recorded in a real MLflow store, and reports the
real acceptance intake produced on synthetic readings (structure only, never performance evidence). Nothing
here runs an acceptance evaluation of a real case.

* the answers are compared with the tracking database and the candidate documents as this test reads them with
  its own SQL and JSON, not with the code under test;
* every state in which no dev metric can be shown is made on a copy of the project: nothing is a 0;
* the console process never loads mlflow and changes no file;
* the answers are recorded and the screens rendered from them by Vitest (`console/src/evaluationsLive.test.tsx`,
  run with `Y33_LIVE_FIXTURES`). Without Node or `console/node_modules` that part FAILS (never skips).
"""

# ruff: noqa: E501  (the long lines are quoted SQL, the child script and sentences of the description)

from __future__ import annotations

import hashlib
import json
import math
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

from mlops_factory.canonical import canonical_bytes, digest_bytes
from mlops_factory.console import e2echeck as e2e
from mlops_factory.console.app import create_app
from mlops_factory.console.webcheck import offline_env
from mlops_factory.evaluation.report import development_view
from mlops_factory.interfaces.evaluation import load_report
from mlops_factory.paths import FactoryPaths
from mlops_factory.testing.kits.approval import shared_template

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
PORT = 8342
BASE = f"http://127.0.0.1:{PORT}"
OPTIMISTIC = "dev or valid value of the tracking store: optimistic after selection"
ACCEPTANCE = "acceptance evaluation value: computed by the evaluator on the acceptance split"


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Iterator[e2e.FixtureProject]:
    template = shared_template(tmp_path_factory)
    made = e2e.build_fixture_project(tmp_path_factory.mktemp("y33") / "fixture", template=template)
    try:
        yield made
    finally:
        made.close()


def serve(root: Path) -> Iterator[TestClient]:
    app = create_app(root, port=PORT, default_static=False)
    try:
        with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
            yield c
    finally:
        app.state.console.close()


@pytest.fixture(scope="module")
def client(project: e2e.FixtureProject) -> Iterator[TestClient]:
    yield from serve(project.root)


def get(client: TestClient, route: str, status: int = 200) -> dict[str, Any]:
    answer = client.get(route)
    assert answer.status_code == status, (route, answer.status_code, answer.text[:300])
    body: dict[str, Any] = answer.json()
    return body


def candidate_file(paths: FactoryPaths, digest: str) -> Path:
    hexd = digest.removeprefix("sha256:")
    return paths.lineage / "docs" / "candidate-v1" / f"{hexd}.json"


def run_of(paths: FactoryPaths, digest: str) -> str:
    doc = json.loads(candidate_file(paths, digest).read_text(encoding="utf-8"))
    run: str = doc["run"]["mlflow_run_id"]
    return run


def recorded_dev(paths: FactoryPaths, run: str) -> dict[str, tuple[float, int]]:
    conn = sqlite3.connect((paths.mlflow / "mlflow.db").as_uri() + "?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT key, value, is_nan FROM latest_metrics WHERE run_uuid = ? AND key LIKE 'dev.%'", (run,)
        ).fetchall()
    finally:
        conn.close()
    return {k: (v, n) for k, v, n in rows}


# ----------------------------------------------------------------------------- the recorded values


def test_s2_the_dev_metrics_of_a_candidate_are_the_ones_its_run_records(
    project: e2e.FixtureProject, client: TestClient
) -> None:
    assert len(project.candidates) >= 3
    for digest in project.candidates:
        run = run_of(project.paths, digest)
        expected = recorded_dev(project.paths, run)
        assert len(expected) >= 4 and "dev.average_precision" in expected  # the real training recorded them
        body = get(client, f"/api/devmetrics/{digest}")
        assert (body["dev_state"], body["run_id"], body["candidate"]) == ("recorded", run, digest)
        shown = {i["metric_name"]: i for i in body["items"]}
        assert body["hidden_metrics"]["value"] == len(expected) - len(shown) and not body["items_more"]
        assert set(shown) <= set(expected) and "dev.average_precision" in shown
        for name, item in shown.items():
            assert item["optimistic"] is True and item["recorded"] == "finite"
            assert item["reading"]["value"] == expected[name][0]
            assert item["reading"]["note"] == OPTIMISTIC
        # only dev (or valid) values: a metric of the run that is neither is not among them
        assert all(name.startswith("dev.") for name in shown)
        assert body["run_deleted"] is False


def test_s2_the_candidate_answer_itself_holds_no_dev_value(
    project: e2e.FixtureProject, client: TestClient
) -> None:
    """The record of the candidate is unchanged: the dev values come from the tracking store's own route."""
    body = get(client, f"/api/candidates/{project.candidates[0]}")
    assert "dev" not in json.dumps(sorted(body["item"]))
    assert OPTIMISTIC not in json.dumps(body)


# ----------------------------------------------------------------------------- when there is nothing to show


def copy_project(project: e2e.FixtureProject, dest: Path) -> FactoryPaths:
    shutil.copytree(project.root, dest, symlinks=True)
    return FactoryPaths(dest)


def edit_db(paths: FactoryPaths, statement: str, args: tuple[Any, ...] = ()) -> None:
    conn = sqlite3.connect(paths.mlflow / "mlflow.db")
    try:
        conn.execute(statement, args)
        conn.commit()
    finally:
        conn.close()


def rewrite_candidate(paths: FactoryPaths, digest: str, change: Any) -> str:
    """A new candidate document made from an existing one (so its name is the digest of its bytes)."""
    doc = json.loads(candidate_file(paths, digest).read_text(encoding="utf-8"))
    change(doc)
    data = canonical_bytes(doc)
    new = digest_bytes(data)
    candidate_file(paths, new).write_bytes(data)
    return new


def no_value_is_shown(body: dict[str, Any]) -> None:
    for item in body["items"] or []:
        assert item["reading"]["state"] != "measured"
        assert item["reading"]["value"] is None
    hidden = body["hidden_metrics"]
    if body["items"] is None:
        assert hidden["state"] == "not_measured" and hidden["value"] is None


@pytest.mark.parametrize(
    "state",
    [
        "none_recorded",
        "run_not_found",
        "store_missing",
        "store_refused",
        "store_unreadable",
        "no_run_recorded",
        "run_id_unusable",
        "candidate_not_verified",
    ],
)
def test_s2_a_candidate_with_nothing_to_show_says_why_and_shows_no_zero(
    project: e2e.FixtureProject, tmp_path: Path, state: str
) -> None:
    paths = copy_project(project, tmp_path / "copy")
    digest = project.candidates[0]
    run = run_of(paths, digest)
    db = paths.mlflow / "mlflow.db"
    lock: sqlite3.Connection | None = None
    if state == "none_recorded":
        edit_db(paths, "DELETE FROM latest_metrics WHERE run_uuid = ? AND key LIKE 'dev.%'", (run,))
    elif state == "run_not_found":
        edit_db(paths, "UPDATE runs SET run_uuid = ? WHERE run_uuid = ?", ("0" * 32, run))
    elif state == "store_missing":
        db.unlink()
    elif state == "store_refused":
        db.rename(tmp_path / "moved.db")
        db.symlink_to(tmp_path / "moved.db")
    elif state == "store_unreadable":
        lock = sqlite3.connect(db, isolation_level=None)
        lock.execute("BEGIN EXCLUSIVE")
    elif state == "no_run_recorded":
        digest = rewrite_candidate(paths, digest, lambda d: d["run"].pop("mlflow_run_id"))
    elif state == "run_id_unusable":
        digest = rewrite_candidate(paths, digest, lambda d: d["run"].update(mlflow_run_id="../etc/passwd"))
    else:
        target = candidate_file(paths, digest)
        target.chmod(0o644)
        target.write_bytes(target.read_bytes() + b" ")
    try:
        for c in serve(paths.root):
            body = get(c, f"/api/devmetrics/{digest}")
            assert body["dev_state"] == state, body["dev_state"]
            if state == "none_recorded":
                assert body["items"] == [] and body["hidden_metrics"]["value"] == 0
            else:
                assert body["items"] is None
            no_value_is_shown(body)
            if state in ("store_refused", "store_unreadable"):
                assert body["problem"] in ("symlink_in_path", "locked")
            if state == "run_id_unusable":
                assert body["run_id"] is None and "passwd" not in json.dumps(body)
    finally:
        if lock is not None:
            lock.close()


def test_s2_values_that_are_not_numbers_unknown_names_and_a_deleted_run(
    project: e2e.FixtureProject, tmp_path: Path
) -> None:
    paths = copy_project(project, tmp_path / "copy")
    digest = project.candidates[0]
    run = run_of(paths, digest)
    edit_db(
        paths,
        "UPDATE latest_metrics SET is_nan = 1, value = 0 WHERE run_uuid = ? AND key = 'dev.average_precision'",
        (run,),
    )
    edit_db(
        paths,
        "UPDATE latest_metrics SET value = ? WHERE run_uuid = ? AND key = 'dev.rows'",
        (sys.float_info.max, run),
    )
    edit_db(
        paths,
        "UPDATE latest_metrics SET value = ? WHERE run_uuid = ? AND key = 'dev.alert_rate'",
        ("x" * 20000, run),
    )
    secret = "dev.customer_4111111111111111"
    edit_db(
        paths,
        "INSERT INTO latest_metrics (key, value, timestamp, step, is_nan, run_uuid) VALUES (?,?,0,0,0,?)",
        (secret, 0.5, run),
    )
    edit_db(paths, "UPDATE runs SET lifecycle_stage = 'deleted' WHERE run_uuid = ?", (run,))
    for c in serve(paths.root):
        body = get(c, f"/api/devmetrics/{digest}")
        assert body["dev_state"] == "recorded" and body["run_deleted"] is True
        shown = {i["metric_name"]: i for i in body["items"]}
        nan = shown["dev.average_precision"]
        assert nan["recorded"] == "nan" and nan["reading"]["state"] == "not_measured"
        assert nan["reading"]["value"] is None
        assert shown["dev.rows"]["recorded"] == "positive_infinity"
        assert shown["dev.rows"]["reading"]["value"] is None
        bad = shown["dev.alert_rate"]
        assert bad["recorded"] == "unreadable" and bad["reading"]["state"] == "refused"
        assert body["hidden_metrics"]["value"] == 1 and secret not in json.dumps(body)
        assert "4111111111111111" not in json.dumps(body)
        others = [i for i in body["items"] if i["recorded"] == "finite"]
        assert others and all(math.isfinite(i["reading"]["value"]) for i in others)


# ----------------------------------------------------------------------------- the real reports


def test_s2_the_acceptance_reports_of_the_real_intake_are_read_and_are_not_dev_values(
    project: e2e.FixtureProject, client: TestClient
) -> None:
    body = get(client, "/api/evaluations?limit=100")
    items = {i["report"]: i for i in body["items"]}
    assert set(project.reports) <= set(items) and body["refused"]["value"] == 0
    for digest, item in items.items():
        report = load_report(project.paths, digest)  # the owner's own verification
        assert (item["integrity"], item["verdict"], item["candidate"]) == (
            "verified",
            report.verdict,
            report.candidate,
        )
        assert item["ledger_match"] == "matches" and item["case"] == "anomaly_demo"
        assert item["provenance"] == "ledger_backed"  # a real intake's report: its row agrees in every field
        view = development_view(report, report_digest=digest)
        assert item["reason_codes"] == view["reason_codes"]
        recorded = next(m for m in report.metrics if m.name == "average_precision")
        assert item["primary_value"]["estimate"]["value"] == recorded.value
        assert item["primary_value"]["estimate"]["note"] == ACCEPTANCE
        assert OPTIMISTIC not in json.dumps(item)
    intakes = get(client, "/api/evaluations/intakes?limit=100")
    assert {i["report"] for i in intakes["items"]} == set(items)
    detail = get(client, f"/api/evaluations/{project.reports[0]}")
    # the fixture's permits name this project's reports: shown, never changed
    named = [get(client, f"/api/evaluations/{d}")["permits"] for d in items]
    assert any(named) and detail["intakes"]
    for name, secret in project.secrets().items():
        if len(secret) >= 6:
            for body_ in (body, intakes, detail):
                assert secret not in json.dumps(body_), name


def snapshot(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*"))
        if p.is_file() and not p.is_symlink() and not p.name.endswith(("-wal", "-shm"))
    }


CHILD = r"""
import json, sys
from pathlib import Path
from fastapi.testclient import TestClient
from mlops_factory.console.app import create_app

root, routes = Path(sys.argv[1]), sys.argv[2:]
app = create_app(root, port=8342, default_static=False)
with TestClient(app, base_url="http://127.0.0.1:8342") as c:
    codes = [c.get(r).status_code for r in routes]
app.state.console.close()
loaded = [m for m in sys.modules if m.split(".")[0] in ("mlflow", "xgboost", "lightgbm", "optuna")]
print(json.dumps([codes, loaded]))
"""


def test_s2_the_console_process_loads_no_mlflow_and_changes_no_file(
    project: e2e.FixtureProject, tmp_path: Path
) -> None:
    paths = copy_project(project, tmp_path / "copy")
    routes = [
        "/api/evaluations",
        "/api/evaluations/intakes",
        f"/api/evaluations/{project.reports[0]}",
        f"/api/devmetrics/{project.candidates[0]}",
        f"/api/candidates/{project.candidates[0]}",
    ]
    for c in serve(paths.root):  # the ledger is migrated by the first start, before the snapshot
        get(c, "/api/health")
    before = snapshot(paths.root)
    run = subprocess.run(
        [sys.executable, "-c", CHILD, str(paths.root), *routes],
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    assert json.loads(run.stdout.strip().splitlines()[-1]) == [[200] * len(routes), []]
    assert snapshot(paths.root) == before


# ----------------------------------------------------------------------------- the screens, on the real answers


def test_s2_the_real_answers_are_rendered_by_the_screens(
    project: e2e.FixtureProject, client: TestClient, tmp_path: Path
) -> None:
    problems = [
        name
        for name, found in (("node", shutil.which("node")), ("npm", shutil.which("npm")))
        if found is None
    ]
    if not (CONSOLE / "node_modules" / ".package-lock.json").is_file():
        problems.append("console/node_modules is missing")
    assert not problems, (
        "Y33 needs the frontend toolchain, not a skip: " + ", ".join(problems) + " (make console-setup)"
    )
    candidate, report = project.candidates[0], project.reports[0]
    routes = [
        "/api/me",
        "/api/kill-switch",
        "/api/csrf",
        "/api/evaluations?limit=50&offset=0",
        "/api/evaluations/intakes?limit=50&offset=0",
        f"/api/evaluations/{report}",
        f"/api/candidates/{candidate}",
        f"/api/devmetrics/{candidate}",
    ]
    answers = {route: get(client, route) for route in routes}
    # the same candidate on a copy whose run records no dev metric
    paths = copy_project(project, tmp_path / "copy")
    edit_db(
        paths,
        "DELETE FROM latest_metrics WHERE run_uuid = ? AND key LIKE 'dev.%'",
        (run_of(paths, candidate),),
    )
    for c in serve(paths.root):
        without = get(c, f"/api/devmetrics/{candidate}")
    fixtures = tmp_path / "recorded.json"
    fixtures.write_text(
        json.dumps(
            {
                "ids": {"candidate": candidate, "report": report, "run": run_of(project.paths, candidate)},
                "answers": {k: {"status": 200, "body": v} for k, v in answers.items()},
                "without": without,
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "report.json"
    env = dict(offline_env(os.environ, sys.executable))
    for name in list(env):
        if name.endswith("_LIVE_FIXTURES"):
            env.pop(name)
    env["Y33_LIVE_FIXTURES"] = str(fixtures)
    run = subprocess.run(
        [
            "npx",
            "--no-install",
            "vitest",
            "run",
            "--reporter=json",
            f"--outputFile={out}",
            "src/evaluationsLive.test.tsx",
        ],
        cwd=CONSOLE,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert out.is_file(), f"vitest wrote no report (exit {run.returncode}): {run.stderr[-800:]}"
    results = json.loads(out.read_text(encoding="utf-8"))
    tests = [t for s in results["testResults"] for t in s["assertionResults"]]
    assert len(tests) == 4, [t["fullName"] for t in tests]
    assert [t["status"] for t in tests] == ["passed"] * 4, [
        (t["fullName"], t["status"], t.get("failureMessages")) for t in tests
    ]
    assert run.returncode == 0
