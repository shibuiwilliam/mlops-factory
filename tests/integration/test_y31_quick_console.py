"""Y31-S2: a real quick run, rendered through the console: the list and the detail, the display rules and the words.

The fixture is NOT written by hand: the real quick pipeline runs once on a small synthetic table (140 rows, four
trials, the booster families switched off so that the pytest process never imports xgboost or lightgbm) in a temporary
project, with its real manifest, report summary and ledger events. The console serves that project and:

* every value of the list and the detail is compared with the two files read here by this test (`manifest.json`,
  `summary.json`), not with the code under test: the exact test value, the two verdicts, the counts, the digest of the
  final model, the step states, the experiment name, the commands, the ledger events (the kinds in their order, the ten
  `step_done`, the names of their counts);
* the verdict is one of the four words, and no response holds a word of a ruling (`RULING`: pass, fail, deployable
  and causal in Japanese; pass, deployable and causal in English), a category of the data (the table's categories
  are canaries) or the data's path;
* the answers are recorded and the screens are rendered from them by Vitest (`console/src/quickLive.test.tsx`, run with
  `Y31_LIVE_FIXTURES`): the numbers are rounded to three decimals with the exact value in `data-raw`, the datetimes have
  the shape `yyyy-mm-dd hh:mm:ss (zone)`, the screens say dev only, the test split is used once and searched values are
  optimistic, a test part under 200 rows brings the small-sample caution, the commands are text and never a control. The
  integration test fails unless every one of those Vitest tests ran and passed (a skip is a failure);
* a run that is still running and one whose manifest cannot be read are served beside it and change nothing about it.

Without Node or `console/node_modules` the Vitest part FAILS with that message (never skips).
"""

# ruff: noqa: E501  (the long lines are sentences of the description and quoted fixtures)

from __future__ import annotations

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

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from mlops_factory.approval.tokens import register_actor
from mlops_factory.console.app import create_app
from mlops_factory.console.e2echeck import write_quick_run
from mlops_factory.console.webcheck import offline_env
from mlops_factory.contracts.base import Role
from mlops_factory.control.db import connect, migrate
from mlops_factory.paths import FactoryPaths
from mlops_factory.quick import pipeline
from mlops_factory.quick.request import QuickRequest

ROOT = Path(__file__).resolve().parents[2]
CONSOLE = ROOT / "console"
PORT = 8312
BASE = f"http://127.0.0.1:{PORT}"
CANARY = "CANARY_y31_category"
RUNNING = "20261121-0a1b2c3d-4e5f-4a6b-8c7d-9e0f1a2b3c4d"
CORRUPT = "20261122-11111111-2222-4333-8444-555555555555"
RULING = re.compile(r"合格|不合格|配備可|因果|\bpass(?:ed)?\b|\bdeployable\b|\bcausal\b", re.IGNORECASE)
VERDICTS = {"better", "worse", "no_detectable_difference", "inconclusive"}
STEPS = ["intake", "profile", "split", "screen", "features", "baseline", "tune", "final", "record", "report"]


class World:
    def __init__(self, paths: FactoryPaths, run_id: str, data: Path) -> None:
        self.paths, self.run_id, self.data = paths, run_id, data

    def manifest(self, run_id: str | None = None) -> dict[str, Any]:
        doc = json.loads(
            (self.paths.factory / "quick" / (run_id or self.run_id) / "manifest.json").read_text()
        )
        body: dict[str, Any] = doc["body"]
        return body

    def facts(self) -> dict[str, Any]:
        doc = json.loads((self.paths.reports / "quick" / self.run_id / "summary.json").read_text())
        facts: dict[str, Any] = doc["facts"]
        return facts


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> Iterator[World]:
    root = tmp_path_factory.mktemp("y31") / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text("[tool.mlops-factory]\nroot = true\n", encoding="utf-8")
    paths = FactoryPaths(root)
    conn = connect(paths.control_db)
    migrate(conn)
    conn.close()
    register_actor(paths, "alice", Role.reviewer)
    rng = np.random.default_rng(31)
    n = 140
    x1, x2 = rng.normal(size=n), rng.normal(size=n)
    frame = pd.DataFrame(
        {
            "x1": x1,
            "x2": x2,
            "kind": rng.choice([f"{CANARY}_u", f"{CANARY}_v", f"{CANARY}_w"], size=n),
            "y": (x1 + 0.6 * rng.normal(size=n) > 0).astype(int),
        }
    )
    data = root / "table.csv"
    frame.to_csv(data, index=False)
    previous = os.environ.get("FACTORY_QUICK_DISABLE_BOOSTERS")
    os.environ["FACTORY_QUICK_DISABLE_BOOSTERS"] = "1"
    try:
        run = pipeline.run_quick(paths, QuickRequest(data=str(data), target="y", trials=4, minutes=2))
    finally:
        if previous is None:
            os.environ.pop("FACTORY_QUICK_DISABLE_BOOSTERS", None)
        else:
            os.environ["FACTORY_QUICK_DISABLE_BOOSTERS"] = previous
    # a run that is still running, and one whose manifest does not verify, beside the real one
    write_quick_run(paths, RUNNING, state="running", with_summary=False, done=3)
    write_quick_run(paths, CORRUPT)
    (paths.factory / "quick" / CORRUPT / "manifest.json").write_text("{broken", encoding="utf-8")
    yield World(paths, run.run_id, data)


@pytest.fixture(scope="module")
def client(world: World) -> Iterator[TestClient]:
    app = create_app(world.paths.root, port=PORT)
    with TestClient(app, base_url=BASE, raise_server_exceptions=False) as c:
        yield c
    app.state.console.close()


def test_the_real_run_has_the_files_the_console_reads(world: World) -> None:
    manifest = world.manifest()
    assert manifest["state"] == "succeeded" and manifest["run_id"] == world.run_id
    assert world.facts()["run_id"] == world.run_id
    assert (
        world.paths.factory / "quick" / world.run_id / "request.json"
    ).is_file()  # which the console does not open


def test_the_list_shows_the_real_run_as_its_files_say(world: World, client: TestClient) -> None:
    facts = world.facts()
    answer = client.get("/api/quick").json()
    by_id = {i["run_id"]: i for i in answer["items"]}
    assert set(by_id) == {world.run_id, RUNNING, CORRUPT}
    got = by_id[world.run_id]
    assert (got["run_state"], got["integrity"], got["summary_state"]) == ("succeeded", "ok", "present")
    assert (got["task"], got["primary_metric"], got["direction"]) == (
        facts["task"],
        facts["primary_metric"],
        facts["direction"],
    )
    assert got["test_value"]["state"] == "measured" and got["test_value"]["value"] == facts["test_value"]
    assert (got["verdict_vs_dummy"], got["verdict_vs_linear"]) == (
        facts["verdict_vs_dummy"],
        facts["verdict_vs_linear"],
    )
    assert {got["verdict_vs_dummy"], got["verdict_vs_linear"]} <= VERDICTS
    assert got["created_at"] is not None and got["created_at"].startswith(world.manifest()["created_at"][:19])
    # the other two runs do not change it, and are what they are
    assert by_id[RUNNING]["run_state"] == "running" and by_id[RUNNING]["test_value"]["value"] is None
    assert by_id[CORRUPT]["run_state"] == "unreadable" and by_id[CORRUPT]["test_value"]["state"] == "refused"
    assert answer["total"]["value"] == 3 and answer["refused"]["value"] == 1


def test_the_detail_shows_the_real_run_as_its_files_say(world: World, client: TestClient) -> None:
    facts, manifest = world.facts(), world.manifest()
    detail = client.get(f"/api/quick/{world.run_id}").json()
    assert [s["step"] for s in detail["steps"]] == STEPS
    assert [s["step_state"] for s in detail["steps"]] == ["done"] * 10
    assert [s["step_state"] for s in detail["steps"]] == [manifest["steps"][n]["state"] for n in STEPS]
    counts = facts["split"]["counts"]
    assert (
        detail["train_count"]["value"],
        detail["valid_count"]["value"],
        detail["test_count"]["value"],
    ) == (
        counts["n_train"],
        counts["n_valid"],
        counts["n_test"],
    )
    assert (
        detail["feature_count"]["value"] == facts["n_features"]
        and detail["split_strategy"] == facts["split"]["strategy"]
    )
    assert detail["trials_requested"]["value"] == 4
    assert detail["trials_completed"]["value"] == facts["search"]["trials_completed"]
    assert [f["family"] for f in detail["families"]] == [f["family"] for f in facts["search"]["families"]]
    assert detail["valid_value"]["value"] == facts["valid_value"]
    assert (
        detail["dummy_value"]["value"] == facts["dummy_value"]
        and detail["linear_value"]["value"] == facts["linear_value"]
    )
    assert detail["interval"]["method"] == facts["interval"]["method"]
    assert detail["interval"]["low"]["value"] == facts["interval"]["lo"]
    assert [(c["baseline"], c["verdict"]) for c in detail["comparisons"]] == [
        (d["baseline"], d["verdict"]) for d in facts["differences"]
    ]
    assert {c["verdict"] for c in detail["comparisons"]} <= VERDICTS
    assert [w["code"] for w in detail["warnings"]] == [w["code"] for w in facts["warnings"]]
    assert detail["importance_model"] == facts["importance_model"] == "search_stage_train_only"
    assert [i["column_name"] for i in detail["importances"]] == [i["name"] for i in facts["importances"]]
    assert [c["class_name"] for c in detail["classes"]] == [c["label"] for c in facts["class_report"]]
    assert detail["model_family"] == facts["best_family"]
    assert (
        detail["model_digest"]
        == manifest["test_claim"]["model_digests"]["final"]
        == facts["model_digests"]["final"]
    )
    assert detail["experiment"] == f"quick/{world.run_id}"
    assert (
        detail["report_path"] == f".factory/reports/quick/{world.run_id}" and detail["report_present"] is True
    )
    assert detail["test_split_used_once"] is True and manifest["test_evaluations"] == 1
    assert (
        detail["small_sample_caution"] is True
        and detail["test_count"]["value"] < detail["small_sample_threshold"]
    )
    assert [c["command"] for c in detail["commands"]] == [
        "uv run factory quick run --data <path-to-csv-or-parquet> --target <column>",
        f"uv run factory quick report {world.run_id}",
    ]
    assert detail["best_search_value"]["note"] and "optimistic" in detail["best_search_value"]["note"]


def test_the_ledger_events_are_the_runs_own_and_every_count_name_is_one_the_screen_knows(
    world: World, client: TestClient
) -> None:

    from mlops_factory.console.readmodels.quick_models import QuickCountName

    events = client.get(f"/api/quick/{world.run_id}").json()["events"]
    kinds = [e["kind"] for e in events]
    assert kinds[0] == "started" and kinds[-1] == "finished"
    assert [e["step"] for e in events if e["kind"] == "step_done"] == STEPS
    assert all(e["attempt"] == 1 for e in events)
    # the names of the counts the real run wrote are in the list the console keeps (a name it lacks is dropped)
    conn = sqlite3.connect(world.paths.control_db)
    try:
        written = {
            name
            for (detail,) in conn.execute(
                "SELECT detail_json FROM events WHERE entity = 'quick_run' AND entity_id = ?", (world.run_id,)
            )
            for name in json.loads(detail).get("counts", {})
        }
    finally:
        conn.close()
    assert written and written <= set(get_args(QuickCountName)), sorted(
        written - set(get_args(QuickCountName))
    )
    shown = {c["name"] for e in events for c in e["counts"]}
    assert shown == written
    finished = events[-1]
    assert finished["test_value"]["value"] == world.facts()["test_value"]
    assert (finished["verdict_vs_dummy"], finished["verdict_vs_linear"]) == (
        world.facts()["verdict_vs_dummy"],
        world.facts()["verdict_vs_linear"],
    )


def test_no_answer_holds_a_word_of_a_ruling_a_category_of_the_data_or_its_path(
    world: World, client: TestClient
) -> None:
    texts = [
        client.get("/api/quick").text,
        client.get(f"/api/quick/{world.run_id}").text,
        client.get(f"/api/quick/{RUNNING}").text,
        client.get(f"/api/quick/{CORRUPT}").text,
    ]
    for text in texts:
        assert not RULING.search(text), RULING.search(text)
        assert CANARY not in text
        assert str(world.data) not in text and str(world.paths.root) not in text and "table.csv" not in text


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
        "Y31 needs the frontend toolchain, not a skip: " + ", ".join(problems) + " (make console-setup)"
    )
    answers = {
        "/api/quick": {"status": 200, "body": client.get("/api/quick").json()},
        f"/api/quick/{world.run_id}": {
            "status": 200,
            "body": client.get(f"/api/quick/{world.run_id}").json(),
        },
    }
    fixtures = tmp_path / "recorded.json"
    fixtures.write_text(json.dumps({"run_id": world.run_id, "answers": answers}), encoding="utf-8")
    report = tmp_path / "report.json"
    env = dict(offline_env(os.environ, sys.executable))
    for name in list(env):
        if name.endswith("_LIVE_FIXTURES"):
            env.pop(name)
    env["Y31_LIVE_FIXTURES"] = str(fixtures)
    run = subprocess.run(
        [
            "npx",
            "--no-install",
            "vitest",
            "run",
            "--reporter=json",
            f"--outputFile={report}",
            "src/quickLive.test.tsx",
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
    assert len(tests) == 3, [t["fullName"] for t in tests]
    assert [t["status"] for t in tests] == ["passed"] * 3, [
        (t["fullName"], t["status"], t.get("failureMessages")) for t in tests
    ]
    assert run.returncode == 0
